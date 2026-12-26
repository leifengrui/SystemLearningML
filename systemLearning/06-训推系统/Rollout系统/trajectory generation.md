# trajectory generation

> **所属章节**: [[整体目录#21. Rollout系统|Rollout系统]]
> **所属模块**: [[整体目录#六、训推系统（Training System）|06-训推系统]]
> **难度**: 中（需懂 RL 数据格式 + LLM 采样）

## 1. 一句话定义

轨迹记录策略在一段交互中看到什么、做了什么、得到什么反馈。生成式模型里，提示和已生成的前缀构成状态，下一个 token 是动作。**服务返回文本后，还要把每个动作与正确的前缀、概率和训练信号对齐。**

> [!note] trajectory vs inference output
> 两条回答即使最终文本相同，也可能来自不同的模型版本、采样配置或组内槽位。仅按文本去重会丢掉合法采样，按回包数计数又可能重复训练一次重试。

> [!note] 解答：为什么把这个东西叫"轨迹（trajectory）"？
> ### 一、源头：MDP 里的 trajectory
> 从 $s_0$ 选 $a_0$，环境返回 $r_1,s_1$，接着从 $s_1$ 再决策。按时间排成 $(s_0,a_0,r_1,s_1,\ldots,s_T)$，就是一条经过状态空间的路径。
>
> ### 二、为什么不直接叫"sample / output / 数据"
> sample 可以是一行、一个动作或一组偏好对。轨迹强调先后关系，能定位哪一步做了哪个动作，之后的奖励应如何往前分配。训练额外要存哪些列取决于算法。
>
> ### 三、LLM/RLHF 里"轨迹"对应什么
> 单轮生成时，初始状态为 prompt。回答有三个 token 就有三次动作。若只有末尾奖励，前面两次动作也能通过回报或优势得到训练信号。
>
> ### 四、易混澄清
> episode 指一个回合。rollout 指按策略收集交互的过程，也常代指采到的数据。轨迹可以覆盖一整个回合，也可以只覆盖其中一段。多轮任务里，工具返回可进入下一步上下文，但通常不当作模型动作训练。
>
> ### 五、一句话记忆
> 拿到输出看结果，沿轨迹才能追到每一步决策。

## 2. 为什么需要它（动机与背景）

A、B 两题各要四答，B 先到而 A 超时。只过滤空回答、继续用第一题的索引，B 的正确答案可能被送给 A 的判题器。若拿失败提示当普通文本打零分，模型还会收到本来属于传输错误的惩罚。要能区分**哪次请求回来、哪条回答有效、哪个题组可用**。

## 3. 核心概念详解

### 3.1 轨迹的格式

| 信息 | 最小记录 | 校验 |
|---|---|---|
| 身份 | 题目 UID、组内槽位、请求尝试 ID、原始位置 | 一次逻辑回答只采纳一次，允许两个槽位碰巧生成相同文本 |
| 输入 | 未补齐的 prompt token 或可见性掩码、模板及多模态输入映射 | 左补齐不能按有效长度截前缀。图片顺序看 [[VLM RL与多模态reward]] |
| 生成 | 回答 token、原始长度、结束原因、有效动作掩码 | 区分 EOS、达到长度上限、被取消和服务失败 |
| 行为 | 生成版本、温度、截断规则、各动作对应的采样 logprob | 记录概率在哪一步提取。跨版本续跑时细化到片段 |
| 训练 | 评分状态、奖励、优势及算法所需的旧概率、参考概率或价值 | 尚未计算的占位零值不能当作评分已完成 |

### 3.2 采样方式（探索-利用）

贪心选择最高分 token，便于确定性对照。按温度分布采样、top-k 或 top-p 可以调节候选范围和多样性。若每次都贪心，同题可能反复得到同分回答，组内相对优势就缺乏信号。要在训练目标里明确实际行为策略。

### 3.3 生成的流程

```mermaid
sequenceDiagram
    participant T as 训练调用方
    participant Q as 请求队列
    participant S as 推理服务
    participant R as 结果表
    T->>Q: 提交题目 UID、尝试 ID 与采样数
    Q->>S: 选择服务并发送请求
    S-->>R: 返回候选、结束原因或错误
    T->>R: 查询本批尝试直到收齐或超时
    R-->>T: 已返回的结果与缺失项
    T->>T: 还原槽位，验证字段，按题组装
```

调度方读取的在途数可能滞后。把分派、结束、取消和清理都记成事件。服务可并发处理多题，但调用方仍可能阻塞到整批结束。要证明和训练重叠，需看到等待期间训练在处理另一批，见 [[sampling throughput]]。

### 3.4 RLHF 的轨迹细节

PPO 用动作前的 $V(s_t)$ 作基线。若外部时限截断且任务仍会继续，最后一次自举需要重置前的末观测，不能把下一回合的奖励接进来。用 [[GAE]] 区分这两种边界。GRPO 用同题回答的相对表现构造优势，可以省掉单独的价值网络。

### 3.5 多样本并行

一次请求可以返回多个候选，也可以拆成多次请求。对原始批内第 $i$ 题和第 $j$ 个候选，固定每题 $G$ 答时用 $iG+j$ 还原位置。这个编号仅在本批内有效。跨批追踪还需 UID，排队系统的行号也另有映射。超时后先决定整题重试还是按缺失槽位补采，再决定哪一次尝试有效。

## 4. 数学原理 / 公式

### 4.1 采样概率

给定动作前的前缀 $s_t$ 和 logits $z$，温度 $T>0$。将每个候选的权重取为 $\exp(z_i/T)$，除以权重之和得到 $p_i$。沿前缀用条件概率连乘，得到整条回答的概率。取对数后乘积变成各步实际采样 logprob 之和。

### 4.2 top-p 截断

按 $p_i$ 降序，选累计概率首次达到阈值的最短前缀 $S$。集合外的候选不再被采样。集合内概率要除以保留的质量 $\sum_{j\in S}p_j$，使总和重新等于 1。若原概率为 0.6、0.3、0.1，阈值为 0.8，实际采样概率变成 $2/3,1/3,0$。见 [核采样论文](https://arxiv.org/abs/1904.09751)。

### 4.3 logp 的记录

若未补齐 prompt 长度为 $P$，回答第一个 token 在拼接序列的位置 $P$（从 0 开始），预测它的 logits 在 $P-1$。取出目标 token 对应的那一项，保留形状为每个动作一个数。左补齐或多轮拼接要按实际位置对齐。区分行为分布、冻结的旧策略、当前策略和参考策略，见 [[rollout train reference logprob一致性]]。

### 4.4 reward 的组成

先判断回包是否有效，再用 [[verifier与function reward]] 或 [[Reward Model]] 评分。若把参考策略约束放在奖励里，一种做法是每个动作加上 $-\beta(\log\pi(a_t|s_t)-\log\pi_{\rm ref}(a_t|s_t))$，末步再加任务分。对来自 $\pi$ 的动作取期望，括号才对应正向 KL。核对是否已在损失中单独加入约束，避免重复扣减。

## 5. 代码示例

**超时、乱序和迟到重试**。以下 Python 3 标准库实验规定每题只接受指定尝试的整组回包。候选显式携带槽位，按原位置恢复。实际服务还需核对版本和各列内容。

```python
def collect(expected, results, n):
    accepted, missing = [], []
    for pos, (uid, attempt) in enumerate(expected):
        choices = results.get((uid, attempt))
        if (not isinstance(choices, list) or len(choices) != n
                or any(not isinstance(c, dict)
                       or type(c.get("slot")) is not int
                       or not isinstance(c.get("text"), str) for c in choices)
                or {c["slot"] for c in choices} != set(range(n))):
            missing.append(uid)
            continue
        for c in sorted(choices, key=lambda c: c["slot"]):
            accepted.append((uid, pos * n + c["slot"], c["text"]))
    return accepted, missing

b = [{"slot": j, "text": f"b{j}"} for j in (2, 0, 3, 1)]
results = {("B", 1): b, ("A", 1): b}  # A 的旧尝试迟到
rows, missing = collect([("A", 2), ("B", 1)], results, 4)
assert rows == [("B", i + 4, f"b{i}") for i in range(4)]
assert missing == ["A"]
for bad in (None, "错误", b[:3], b[:3] + [b[0]]):
    assert collect([("A", 2)], {("A", 2): bad}, 4) == ([], ["A"])

# PAD=0 时按 mask 取输入，左右补齐都能还原
for ids, mask in [([0, 8, 9], [0, 1, 1]), ([8, 9, 0], [1, 1, 0])]:
    assert [t for t, keep in zip(ids, mask) if keep] == [8, 9]
# PAD 与 EOS 同为 2，按补齐前保存的真实长度保留 EOS
tokens, logp, length = [17, 2, 2], [-0.3, -0.6, 0.0], 2
assert list(zip(tokens[:length], logp[:length])) == [(17, -0.3), (2, -0.6)]
```

**采样概率对照**。PyTorch CPU，固定单步分布，用保留集合重新归一化。代码中 `[B,1]` 是每行选中 token 的索引，取值后压成 `[B]`，避免与另一列相减时广播成 `[B,B]`。

```python
import torch

torch.manual_seed(7)
logits = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]]).log()
probs, order = logits.softmax(-1).sort(descending=True, dim=-1)
keep = probs.cumsum(-1) - probs < 0.8  # 该项之前累计未达阈值
kept = probs * keep
behavior = torch.zeros_like(probs).scatter(1, order, kept / kept.sum(-1, keepdim=True))
assert torch.allclose(behavior[0], torch.tensor([2/3, 1/3, 0.0]))
chosen = torch.multinomial(behavior, 1)
sample_logp = behavior.gather(1, chosen).squeeze(1).log()
raw_logp = logits.log_softmax(-1).gather(1, chosen).squeeze(1)
assert sample_logp.shape == raw_logp.shape == (2,)
assert torch.allclose(raw_logp - sample_logp, torch.tensor(0.9).log().expand(2))
```

## 6. 与其他知识点的关系

在 [[请求生命周期]] 中确认请求为何结束，再用 [[GRPO组采样与梯度实验]] 将有效回答转为组内优势，最后在 [[AsyncFlow一题多答与训练排障]] 核对哪一个消费者能领取哪些行。

## 7. 常见误区与易错点

- 若 A 缺失，展平含 `None` 的索引列表可能再次报错，掩盖原先的超时。有效结果和索引应一起筛选。严格等批训练中，各 rank 要协调补采或跳过，防止集合通信次数不同。
- 允许 `pad_token_id=0`，判断缺省时用 `is None`。若 EOS 与 PAD 同号，不能靠删除尾部相同 ID 还原真实长度。
- 服务若省略终止符，不能凭空补一项 logprob。训练是否计入真实 EOS 另由目标掩码决定。

## 8. 延伸细节

### 8.1 vLLM 生成 + logp 提取

对照实际版本与配置，逐个候选核验生成 ID、每步记录的选中 ID 及其 logprob。不要取概率表第一项冒充采中项。用上面的固定分布区分温度和截断处理前后的数值。

### 8.2 多样本并行的吞吐

同题多答有机会共享前缀计算，但每条回答仍有自己的解码路径。若必须整组打分，组完成时间至少取决于最晚一条必需回答的到达时间。

### 8.3 off-policy 修正

对固定前缀，若目标策略在行为概率非零的集合外仍有质量，只用保留集合里的样本做概率比加权无法恢复完整期望。重要性修正还须检查支持集、方差和截断偏差。版本号差不能代替概率比。

### 8.4 探索-利用的调参

固定题集和评分器，每次只改温度、截断阈值或每题采样数中的一项。对照奖励、重复率、全同分组比例、截断率和每个有效组的成本。

### 8.5 trajectory 的存储与回传

按尝试记录提交、在途、已结束、超时后迟到和已消费计数。再看结果表条数与最老未清理记录年龄。若消费正常但年龄持续增长，检查超时请求和批量读取是否遗漏释放。

### 8.6 生成与训练的稳定性

抽一题打印有效位置、采中 token、行为和旧策略概率、奖励状态、优势与版本。先还原同一条回答，确认没有串题、错位或重复，再分析损失和梯度。

---

相关: [[整体目录#21. Rollout系统|Rollout系统]]、[[rollout worker]]、[[sampling throughput]]、[[batching strategy]]、[[policy training (PT)]]、[[asynchronous training]]、[[stale policy problem]]、[[weight sync mechanism]]、[[PPO clipped objective]]、[[GAE]]、[[Reward Model]]、[[KL penalty与KL control]]、[[continuous batching]]、[[请求生命周期|vLLM基础]]、replay buffer、[[policy collapse]]、[[整体目录#十二、训练稳定性工程|训练稳定性工程]]
