# batching strategy

> **所属章节**: [[整体目录#21. Rollout系统|Rollout系统]]
> **所属模块**: [[整体目录#六、训推系统（Training System）|06-训推系统]]
> **难度**: 中（需懂 PPO minibatch + 显存管理）

## 1. 一句话定义

批处理策略决定**哪些样本一起生成、一起计算统计量、一起更新参数**。看到 `batch_size=32`，先写单位，再看代码第一次在哪里乘回答数或除并行度。

> [!note] batch 层级
> 一题四答是一个统计组，四行回答可以来自四道题。推理引擎一次调度的序列集合也不必等于训练小批。

## 2. 为什么需要它（动机与背景）

同样是 16 张训练卡，为什么每张卡所在的副本有时拿 16 条回答，有时只能拿 2 条？先画拓扑。若 DP、TP、PP、CP 四个独立轴各为 2，总计 $2^4=16$ 个 rank。只有 DP 的两个副本分摊不同样本。TP 协作算同一层，PP 依次处理不同层，CP 切同一序列的上下文。全局 32 条回答，每个副本拿 16 条。若实际是 16 个纯 DP 副本，每份才是 2 条。参见 [[3D parallelism]] 和 [[Context Parallel]]。

## 3. 核心概念详解

### 3.1 batch 层级（自顶向下）

约定一个采样窗口收齐 $B$ 道题，每题恰好 $G$ 个回答。遍历一次，固定切分，无补行、过滤、尾批或额外重用。

| 量 | 单位 | 本例 |
|---|---|---:|
| $B$ | prompt / 采样窗口 | 32 |
| $M$ | prompt / 全局训练小批 | 8 |
| $G$ | 回答 / prompt | 4 |
| $D$ | 训练端数据并行副本数 | 2 |
| $m$ | 回答 / 副本 / microbatch | 4 |

先从题数换成行数。采样窗口有 $BG=128$ 行，每个小批有 $MG=32$ 行，因此共有 $BG/(MG)=4$ 个小批。每个小批均分给两个副本，各得 $MG/D=16$ 行，按每次前反向 4 行拆成 $MG/(Dm)=4$ 个 microbatch。优化器步数、权重发布次数还取决于 epoch、跳步和同步频率。

### 3.2 长度分桶（length bucketing）

> [!note] 解答：为什么要 padding 到桶长（而不是别的长度）
> 把长度 90、100 分到上界 128 的桶，同批补到 100 只需 200 个位置，补到 128 需要 256 个位置。固定上界多用了 56 个位置，换来可预期的张量形状，便于复用编译结果和缓冲区。
>
> **把相近长度放在一起**与**选择补齐到哪里**是两个决定。也可以先分桶，再按当批最长动态补齐。分页管理 KV 解决缓存的分配与复用，能否省下 padding 计算还要看输入布局和算子。

### 3.3 rollout-learner batch 对齐

- **按行均分**需要 $MG$ 可被 $D$ 整除。**每个副本拿完整题组**还要求 $M$ 可被 $D$ 整除，且真的按 UID 分组。行数是 $G$ 的倍数也可能混题。
- 若 $M=1,G=8,D=4$，每份 2 行。已算完组优势时可以设计按行训练。若本地还要算整组统计量，就需要调整分组或跨副本收集。流控若按题归还额度，还要单独验算。见 [[AsyncFlow一题多答与训练排障]]。
- 对序列并行或流水线，查谁独立读队列、谁在组内广播。同一行在多个 rank 可见时，统计唯一领取量要按样本身份去重。

### 3.4 PPO minibatch 的作用

固定一批旧数据后，按小批反复优化可重用昂贵的采样结果。同一小批内部的梯度累积通常保持参数不变。跨小批更新会改变当前策略，后续要继续用原先冻结的旧概率计算比值。参见 [PPO 论文](https://arxiv.org/abs/1707.06347) 和 [[PPO clipped objective]]。

### 3.5 batch size 调优

训练端先量激活峰值、最长序列、最慢 rank 和累积次数。减小 $m$ 常能降低激活峰值，若模型状态本身放不下就需要另查分片。推理端先量在途请求和已缓存长度，见 [[KV cache]]。固定全局目标和输入分布再比较 [[sampling throughput]]。

### 3.6 框架的 batch 配置（verl 为例）

把配置展开到最终生效值。依次查 `data.train_batch_size`、`rollout.n`、actor 的 `ppo_mini_batch_size`、`ppo_micro_batch_size_per_gpu` 和动态 token 预算。脚本覆盖、过滤和补行会改变实际数量。不要把 reference 重算的批量当成生成次数。

## 4. 数学原理 / 公式

### 4.1 padding 浪费

若 $n$ 行长度为 $L_i$，都补到 $H\ge\max_i L_i$，分配 $nH$ 个位置，实际只用 $\sum_i L_i$ 个。空位比例为 $1-\sum_i L_i/(nH)$。

忽略 prompt，甲的回答长度是 100、100、100、100，乙是 10、10、10、370。各有 400 个有效 token，补到各自最长后分别占 400 和 1,480 个位置。乙只有约 27% 的位置有效。实际耗时还取决于注意力实现和是否去填充。

### 4.2 PPO minibatch 的梯度噪声

若每行梯度独立、同分布，某个坐标方差为 $\sigma^2$，对 $n$ 行取平均时，和的方差是 $n\sigma^2$，再除以 $n^2$ 得 $\sigma^2/n$。同题多答共享上下文与组统计量，方差还包含协方差项。扩大每题采样数和增加独立题目数可能得到不同结果。

### 4.3 batch 吞吐

同一时间窗中，用实际消费的有效 token 数除以墙钟秒数。另列生成 token、执行位置和优化器步数。若一条样本训练多轮，区分唯一 token 数与反复处理的 token 次数。

### 4.4 gradient accumulation

设两个副本的有效 token 数为 10 和 90，各自平均损失为 1 和 3。副本等权得 2，全局 token 等权应为 $(10\times1+90\times3)/100=2.8$。后一目标需要先累计有效位置的损失和，再统一按全局分母归一化，并补偿框架自带的梯度平均。见 [[梯度累积与有效batch]] 和 [[token-level与sequence-level objective]]。

## 5. 代码示例

Python 3 标准库。对照整组和按行两种要求，再验证分桶和固定上界各自改变了多少位置。

```python
def plan(B, M, G, D, m, whole_groups=True):
    if any(type(v) is not int or v < 1 for v in (B, M, G, D, m)) or B % M:
        raise ValueError("本例只接受正整数和完整小批")
    if M * G % D:
        raise ValueError("无法均分行")
    if whole_groups and M % D:
        raise ValueError("无法均分完整题组")
    local = M * G // D
    if local % m:
        raise ValueError("本例不允许尾批")
    return B // M, local, local // m

assert plan(32, 8, 4, 2, 4) == (4, 16, 4)
assert plan(32, 16, 8, 1, 4) == (2, 128, 32)
assert plan(16, 1, 8, 4, 2, whole_groups=False) == (16, 2, 1)
try:
    plan(16, 1, 8, 4, 2)
except ValueError as exc:
    assert "完整题组" in str(exc)
else:
    raise AssertionError("漏掉了整组约束")

def slots(rows, width):
    return sum(len(part) * max(part) for i in range(0, len(rows), width)
               for part in [rows[i:i + width]])

lengths = [90, 360, 100, 370]
assert slots(lengths, 2) == 1460
assert slots(sorted(lengths), 2) == 940
assert 2 * 128 + 2 * 384 == 1024  # 两个桶各自补到固定上界
assert slots([10, 10, 10, 370], 4) == 1480
```

## 6. 与其他知识点的关系

用 [[强化学习CPU实验]] 先检查一次更新的边界，再到 [[GRPO组采样与梯度实验]] 改变回答长度与掩码。保持总目标不变时，切分前后的损失与梯度应该在数值容差内一致。

## 7. 常见误区与易错点

$B=32,M=8,G=4,D=4,m=2$ 时，每个副本每批 8 行，分 4 次前反向。若改成 $D=16$，每份只剩 2 行。要求每份整组时，改小 $m$ 也无法让这两行变成四行。先确认需要整组的是优势计算、训练取数还是额度结算。

## 8. 延伸细节

### 8.1 verl 的 batch 配置详解

[[扩展阅读  verl中的batch]] 对照发布版和 `8fcf000b` 的路径。后者可按轨迹行数或 UID 数建窗口。若各题返回数为 1、3、5，固定每 4 行切得到 4、4、1，按每 2 题切得到 4、5。这里还没计入执行补行。

### 8.2 PPO minibatch 与 clip 的关系

固定采样窗口、epoch 数且每小批更新一次时，减小小批会增加更新次数。用同一批冻结的旧概率观察比值分布、裁剪比例和 KL，不能仅从小批大小断言裁剪一定增多。

### 8.3 长度分桶的实现

先建立 UID 和原始行号，分桶时保留恢复顺序的映射。如果优势尚未计算，应按组调度或支持按 UID 重组。还可用 [[sequence packing与动态采样]] 合并短序列，但要隔离注意力和损失边界。

### 8.4 动态 shape 与编译优化

对相同输入比较动态最长和有限桶上界两组策略，分别记录首次编译、稳态执行、形状数量与显存峰值。把首次编译混入单步耗时会干扰比较。

### 8.5 batch 与训练稳定性的连锁

调整切分后先核对有效 token 总数、梯度归约、裁剪时机和实际更新次数。执行补行应屏蔽损失。全局分母为零时各 rank 应一致决定跳步，避免一部分进程进入集合通信。

### 8.6 异步训练的 batch 策略

把到达时刻、组齐时刻、可训练时刻和实际消费时刻分开记录。增大小批可以摊薄固定开销，也可能让先到的样本等得更久。同步比较等待时间、版本差和有效吞吐。

---

相关: [[整体目录#21. Rollout系统|Rollout系统]]、[[trajectory generation]]、[[sampling throughput]]、[[rollout worker]]、[[policy training (PT)]]、[[PPO clipped objective]]、[[KL penalty与KL control]]、[[Data Parallel]]、[[asynchronous training]]、[[stale policy problem]]、[[continuous batching]]、[[KV cache management]]、[[KL explosion]]、[[policy collapse]]、[[整体目录#十二、训练稳定性工程|训练稳定性工程]]
