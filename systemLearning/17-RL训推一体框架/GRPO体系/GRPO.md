# GRPO

> **所属章节**: [[整体目录#79. GRPO 体系|GRPO体系]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名**: Group Relative Policy Optimization / 组内相对策略优化 / 组相对优势 / 去 critic 的 PPO
> **难度**: 高（需懂 [[REINFORCE]]、[[PPO clipped objective]]、[[advantage function]]、[[baseline]]、[[variance reduction]]、[[value network]]）

> **论文全文翻译**: [[论文全文翻译/DeepSeekMath_GRPO论文全文中文翻译]]
> **GSPO 论文全文翻译**: [[论文全文翻译/GSPO论文全文中文翻译]]


## 1. 一句话定义

**GRPO（Group Relative Policy Optimization，组内相对策略优化）** 对同一题采样多份回答，利用同组得分估计优势，再以 [[PPO clipped objective]] 更新一个策略。结果监督版本将每份回答的相对优势广播给有效 token，省去训练独立 critic。原始目标还包含参考策略 KL 惩罚。

> [!example] 一题四答
> 题目要求计算 $2+3$，只返回字段 `answer` 为整数的 JSON 对象。四次采样分别得到 `{"answer":4}`、`5`、`{"answer":5}` 和 `{ "answer": 5 }`。前者算错，第二条违反格式，后两条正确，奖励为 `[0,0,1,1]`。均值与总体标准差都为 0.5，组内优势为 `[-1,-1,1,1]`。[[GRPO组采样与梯度实验]] 可直接复算乱序回包、归约和梯度。

## 2. 为什么需要它（动机与背景）

### 2.1 PPO 的 critic 在 LLM 场景很贵也很难训

[[RLHF (PPO)]] 常用价值模型 $V_\phi(s_t)$ 预测从前缀 $s_t$ 继续生成的期望回报，结合 [[GAE]] 把延迟奖励分配到各步。若单独训练与 actor 同规模的 critic，需要额外权重、梯度、优化器状态和前反向计算。如果只在回答结束时获得反馈，中间前缀的价值估计还会受到后续采样噪声影响。

### 2.2 数学/代码任务的 reward 可 rule-based 验证 → 多采样可比较

数学题可核对最终答案，代码题可记录测试结果。对同一题采样多次，得分差直接提供比较信号。偏好 [[Reward Model]] 的标量分数也能参加同题比较。反过来，[[verifier与function reward|规则奖励]] 也能交给 PPO。选择估计方法时要看生成预算、组内分数差异和价值模型质量。

### 2.3 思路：用"组内均值"代替 learned value 当 baseline

[[REINFORCE]] 可以用与当前动作无关的基线降低方差。给定 prompt $q$，独立采样 $G$ 份回答，组均值 $\bar r$ 估计该题的期望奖励。它包含当前回答自身，因此不满足上述独立条件，§4.3 推导了仅做中心化时的偏差。[[RLOO]] 则用其他回答的奖励均值作基线。

## 3. 核心概念详解

### 3.1 group 采样

对一个 prompt $q$，在标准同步推导中用固定的旧策略 $\pi_{\theta_{old}}$ 采 $G$ 条 response $\{o_1,\dots,o_G\}$（如 $G=8/16/64$）。每条算一个 outcome reward $r_i=R(q,o_i)$（数学题：答对=1 否则=0；也可加格式/过程 reward）。这 $G$ 条组成一个 **group**。GRPO 一次训练 batch 含 $N$ 个 prompt，故总 rollout = $N\times G$ 条 response。

> [!note] 补充：group size 的工程意义
> 独立同分布采样时，奖励均值的方差为 $\sigma^2/G$，单个中心化奖励的方差为 $\sigma^2(1-1/G)$。增加 $G$ 可提高均值估计精度，也增加采样成本。

### 3.2 组内相对 advantage

$$
\hat A_i=\frac{r_i-\bar r}{\sigma_r},\quad \bar r=\frac{1}{G}\sum_{j=1}^G r_j,\quad \sigma_r=\sqrt{\frac{1}{G}\sum_j(r_j-\bar r)^2}
$$

- $\bar r$：组内均值，是 $V(q)$ 的 MC 估计 → **baseline**。
- $r_i-\bar r$：组内相对差 → 比"绝对 reward"更能反映"这条比同 prompt 其他条好/差多少"。
- 除 $\sigma_r$（z-score 归一化）：调整各题的奖励尺度。若四答中只有一答正确，它的优势为 $\sqrt{3}>1$，所以标准化没有把数值截断在区间内。全组同分时需显式处理零分母，见 §5.1。尺度和难度的关系见 [[DrGRPO]]。
- advantage **对一条 response 的所有 token 共享同一个值**（outcome reward 是 sequence-level），即 $\hat A_{i,t}=\hat A_i$ 对 $t=1..|o_i|$。

### 3.3 套 PPO clip + KL to reference

每个 token 都在自身前缀下比较新旧策略。正优势时，继续增大比值超过上界不再增加该项收益。负优势时，降低到下界以下也不再有额外收益。固定参考策略另用于约束分布漂移。两者的分母和作用不同。

> [!warning] 误区：GRPO = REINFORCE
> 组内基线沿用蒙特卡洛回报的思路，但原式还使用新旧概率比、逐 token 裁剪、长度归约和参考 KL。即使同一批样本只更新一次，也要核对优势和归约方式。

### 3.4 去 critic 带来的省

| 项目 | PPO（RLHF） | GRPO |
|---|---|---|
| 典型逻辑角色 | actor + **critic** + ref + rm | actor + ref + rm（按需换用规则） |
| critic 前向/反向 | 每条 response 全序列跑一遍算 token value | 无 |
| critic 显存 | ~actor 量级（同 size，optim states 同样大） | 0 |
| value 训练 step | 有（critic loss + GAE） | 无 |
| advantage 估计 | GAE（bootstrapped，需 $V_\phi$） | group-mean baseline（MC，无 bootstrap） |

若 actor 和独立 critic 各占 $M$ 字节，其他驻留开销为 $C$，仅移除 critic 的理论节省比例是 $M/(2M+C)$。实际结果还受并发、分片、共享骨干和新增的多样本 KV cache 影响。比较时固定评测集与设备预算，分别测峰值显存、生成开销、组等待和有效吞吐。

### 3.5 DeepSeekMath / V3 / R1 用 GRPO 的实证

- [DeepSeekMath 表 5、§4](https://arxiv.org/pdf/2402.03300#page=12) 在 7B 模型上比较指令微调与强化学习，讨论了结果监督和过程监督。
- [DeepSeek-V3 技术报告](https://arxiv.org/pdf/2412.19437#page=30) 描述规则和模型奖励以及 GRPO 更新。
- [DeepSeek-R1 图 2](https://arxiv.org/pdf/2501.12948#page=6) 中，R1-Zero 从基础模型直接做强化学习，R1 引入冷启动示范、推理 RL、筛选后再做监督训练和综合 RL。

## 4. 数学原理 / 公式

### 4.1 GRPO 完整目标函数

对 prompt 集 $\mathcal{Q}$，每个 $q$ 采 $G$ 条 $\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}(\cdot|q)$，reward $r_i=R(q,o_i)$，advantage $\hat A_i=(r_i-\bar r)/\sigma_r$（对 token $t$ 共享）。目标（DeepSeekMath 原式，token-level mean 归一化 $1/|o_i|$，见 [[token-level与sequence-level objective]]）：

$$
\mathcal{J}_{GRPO}(\theta)=\mathbb{E}_{q\sim\mathcal{Q},\,\{o_i\}\sim\pi_{\theta_{old}}}
\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\Bigg(
\min\!\Big(\rho_{i,t}(\theta)\,\hat A_i,\;
\text{clip}\big(\rho_{i,t}(\theta),\,1-\varepsilon,\,1+\varepsilon\big)\,\hat A_i\Big)
-\beta\,\mathbb{D}_{KL}^{(t)}\!\big[\pi_\theta\,\|\,\pi_{ref}\big]
\Bigg)\Bigg]
$$

- $\rho_{i,t}(\theta)=\dfrac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})}$：importance sampling 比（[[importance sampling与off-policy correction]]）。rollout 用 $\theta_{old}$，训练用 $\theta$，裁剪限制代理目标中的额外收益。若行为策略与近端分母不同，先查 [[rollout train reference logprob一致性]]。
- $\varepsilon$：clip ratio（典型 0.2，DAPO 解耦成 $\varepsilon_{low}/\varepsilon_{high}$，见 [[DAPO]]）。
- $\beta\,\mathbb{D}_{KL}$ 为参考惩罚。原文采用逐 token 的样本估计，§8.2 给出公式与采样条件。关闭此项不改变 PPO 分母。
- $1/(G|o_i|)$ 表示先在每个回答内取有效 token 均值，再按回答等权平均。若四份回答长度是 5、2、5、8，第二份每个 token 权重为 $1/8$，第四份为 $1/32$。改为全组有效 token 平均时，权重都是 $1/20$。跨设备时还要检查分母取本地还是全局数量。

> [!note] 补充：advantage 是 sequence-level 的
> 结果监督给整段一个分数，可以把整条回答作为 contextual bandit 的动作。但逐 token 裁剪与整段比值裁剪不能互换。[DeepSeekMath §4.1.3](https://arxiv.org/pdf/2402.03300#page=14) 还讨论过程监督，此时各位置可以得到不同优势。

### 4.2 推导一：baseline 不改变期望（无偏性的基础）

设 action $a$（这里是一条 response $o$）从 $\pi_\theta(\cdot|q)$ 采样，return $R$。REINFORCE 梯度：

$$
\nabla J(\theta)=\mathbb{E}_{a\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a|q)\cdot R\big]
$$

减一个**与 action $a$ 无关**的 baseline $b$（可以是 $q$ 的函数）：

$$
\mathbb{E}\big[\nabla\log\pi(a)\,(R-b)\big]
=\underbrace{\mathbb{E}[\nabla\log\pi(a)\,R]}_{\nabla J}
-\;b\,\underbrace{\mathbb{E}[\nabla\log\pi(a)]}_{=\,0}
=\nabla J
$$

其中 $\mathbb{E}[\nabla\log\pi(a)]=\int\pi(a)\nabla\log\pi(a)da=\int\nabla\pi(a)da=\nabla\int\pi(a)da=\nabla 1=0$。**故只要 $b$ 不依赖 $a$，梯度期望不变（无偏）。** 这是"baseline 可降方差但不引入 bias"的根源。

### 4.3 推导二：GRPO 的 group-mean baseline 的（近似）无偏性 + 精确偏差因子 $(1-1/G)$

GRPO 的 baseline $\bar r=\frac1G\sum_j r_j$ **包含了 $r_i$ 自己**，故严格说**不独立于 $o_i$**。下面精确推导它带来的偏差。

梯度估计量（忽略 clip，on-policy $\rho=1$，单步）：

$$
\hat g=\frac1G\sum_{i=1}^G \nabla\log\pi(o_i|q)\,(r_i-\bar r),\qquad \bar r=\frac1G\sum_j r_j
$$

各 $o_i$ i.i.d. $\sim\pi_\theta$。由对称性只看 $i=1$：

$$
\mathbb{E}[\hat g]=\mathbb{E}\big[\nabla\log\pi(o_1)\,(r_1-\bar r)\big]
=\underbrace{\mathbb{E}[\nabla\log\pi(o_1)\,r_1]}_{=\nabla J}
-\;\mathbb{E}\big[\nabla\log\pi(o_1)\,\bar r\big]
$$

把 $\bar r=\frac1G r_1+\frac1G\sum_{j\ne1}r_j$ 拆开：

$$
\mathbb{E}[\nabla\log\pi(o_1)\,\bar r]
=\frac1G\underbrace{\mathbb{E}[\nabla\log\pi(o_1)\,r_1]}_{\nabla J}
+\frac1G\sum_{j\ne1}\underbrace{\mathbb{E}[\nabla\log\pi(o_1)\,r_j]}_{o_1\perp o_j\;\Rightarrow\;\mathbb E[\nabla\log\pi(o_1)]\cdot\mathbb E[r_j]=0}
=\frac1G\nabla J
$$

代回：

$$
\boxed{\;\mathbb{E}[\hat g]=\Big(1-\frac1G\Big)\nabla J\;}
$$

**结论**：GRPO 的 group-mean baseline 使梯度估计**偏小一个常数因子 $(1-1/G)$**（$G{=}8$ 时为 $0.875$，$G{=}64$ 时为 $0.984$）。

- 仅考虑固定 $G$、条件独立同分布的 on-policy 采样和未标准化的中心化奖励时，$G=8$ 的相对缩小量为 12.5%。裁剪、筛选、除以组标准差或序列长度后不能直接套用该因子。
- $G=1$：因子 $=0$，退化（baseline=reward，梯度消失）——故 GRPO 要求 $G\ge2$。
- 这是 [[RLOO]] 用 **leave-one-out**（不含自身的均值）实现**精确无偏**的动机——见 [[RLOO]] §4.2。

### 4.4 推导三：为什么 $E[\hat A_i]=0$（advantage 零均值）

注意"$\hat A$ 零均值"和"梯度无偏"是两件事。$\hat A_i=(r_i-\bar r)/\sigma_r$：

$$
\frac1G\sum_i\hat A_i=\frac{\sum_i r_i-G\bar r}{G(\sigma_r+\epsilon)}=0\quad(\epsilon>0)
$$

即组内 advantage 均值恒为 0（正负抵消）。这是"组内相对"的直观：好的为正、差的为负、平均归零。但它不保证梯度无偏（无偏性取决于 baseline 是否独立于 action，见 §4.3）。

### 4.5 baseline 能降低哪部分方差

令 $g$ 为梯度的一个分量，$q$ 为题目。全方差公式给出

$$
\mathrm{Var}(g)=\mathrm{Var}_q(\mathbb E[g\mid q])+\mathbb E_q[\mathrm{Var}(g\mid q)].
$$

对与当前动作独立的 baseline，§4.2 说明给定题目时梯度期望不变，所以第一项不变。合适的 baseline 可以降低第二项。组内优势和为零也不能推出梯度和为零，各回答乘的是不同的 score。含自身的均值还会带来 §4.3 的缩放。

若记 score 分量为 $s$，在给定题目时最小化 $\mathbb E[s^2(R-b)^2\mid q]$，对 $b$ 求导并令其为零，得到 $b^*=\mathbb E[s^2R\mid q]/\mathbb E[s^2\mid q]$（分母非零）。简单奖励均值不保证最优。

### 4.6 与 GAE 的关系

[[GAE]] 的 advantage：$\hat A_t^{GAE}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$，$\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$（TD 误差，bootstrapped）。

结果监督 GRPO 和 GAE 估计优势的依据不同。

| 维度 | GAE（PPO） | GRPO |
|---|---|---|
| $\lambda$（bootstrapping 程度） | $\lambda\in[0,1]$ 可调 | 直接使用结果奖励，不设置 $\lambda$ |
| baseline $V$ | learned $V_\phi(s_t)$（token 级） | 组内均值 $\bar r$（prompt 级 MC 估计） |
| token-level advantage | $\hat A_t$ 逐 token 不同 | $\hat A_{i,t}=\hat A_i$ 全序列共享 |
| 需 critic | 是 | 否 |

完整终止轨迹上，GAE 在 $\lambda=1$ 时把 TD 残差望远镜求和，得到折扣回报减去逐步价值基线。即使再设 $\gamma=1$ 且只在末尾给奖，基线仍随前缀而变。结果监督 GRPO 改用组均值并按组缩放，不能单靠调节 $\lambda$ 得到。

## 5. 代码示例（可选）

### 5.1 手写 GRPO group advantage（最小可跑）

```python
import numpy as np

def grpo_advantage(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    rewards: shape (G,) 一组 G 条 response 的 outcome reward
    return : shape (G,) 组内相对 advantage (z-score)
    """
    mean = rewards.mean()
    std  = rewards.std()                       # 注: std 归一化会被 Dr.GRPO 去掉
    adv  = (rewards - mean) / (std + eps)      # \hat A_i = (r_i - \bar r) / \sigma_r
    return adv

# demo: 同一数学题采 8 条, 3 条答对=1, 5 条答错=0
r = np.array([1, 0, 0, 1, 0, 0, 0, 1], dtype=float)
print("rewards   :", r)
print("advantage :", np.round(grpo_advantage(r), 3))
# 全对/全错组: std=0 -> advantage 全 0 (结果奖励的梯度为零)，可选动态重采

print("\n全对组 (std=0):")
print("advantage :", grpo_advantage(np.array([1,1,1,1])))   # -> [0,0,0,0] 零优势
print("\n全错组 (std=0):")
print("advantage :", grpo_advantage(np.array([0,0,0,0])))   # -> [0,0,0,0] 零优势
```

输出（实际运行验证，numpy，ddof=0）：
```
rewards   : [1. 0. 0. 1. 0. 0. 0. 1.]
advantage : [ 1.291 -0.775 -0.775  1.291 -0.775 -0.775 -0.775  1.291]
全对组 (std=0):
advantage : [0. 0. 0. 0.]
全错组 (std=0):
advantage : [0. 0. 0. 0.]
```
（验算：mean=0.375，std=0.4841；对错两类 advantage 之比 $1.291:0.775=0.625:0.375$，即严格正比于 $r_i-\bar r$。）

> [!warning] 误区：全对/全错组零梯度
> 全对或全错使二元结果奖励的中心化项全为零。去掉标准差归一化仍然如此。若启用了参考 KL、熵或独立辅助损失，总梯度仍可能非零。[[DAPO]] 的动态采样可过滤同分组，代价是额外生成和样本分布变化。
>
> 即使组内优势均值为零，梯度也未必为零。设二分类动作概率为 $p=\operatorname{sigmoid}(z)$ 与 $1-p$，两条样本的优势分别为 $+1,-1$。当新旧概率相同且分母冻结时，策略目标均值为 0。两条对数概率对 $z$ 的导数是 $1-p,-p$，目标梯度为 $[(1-p)+p]/2=1/2$。

### 5.2 GRPO loss（带 clip + token-level mean，概念版）

下例按 §4.1 的逐回答归约实现单批损失，假定每题组完整、有效位置概率有限。形状为 `[题数, 每题回答数, 位置数]`，优势为 `[题数, 每题回答数]`。代码使用 PyTorch 2.8.0 CPU，与 [[GRPO组采样与梯度实验]] 的合成数据交叉验证。

```python
import torch

def grpo_loss(logprob_new, logprob_old, ref_logprob, adv, mask,
              eps=0.2, beta=0.001):
    valid = mask.bool()
    length = valid.sum(-1)
    if (length == 0).any():
        raise ValueError("需先处理空回答并重新检查题组")
    new = logprob_new.float().masked_fill(~valid, 0.0)
    old = logprob_old.detach().float().masked_fill(~valid, 0.0)
    ratio = (new - old).exp()
    a = adv.detach().unsqueeze(-1)
    loss = -torch.minimum(ratio * a, ratio.clamp(1-eps, 1+eps) * a)
    if beta:
        d = new - ref_logprob.detach().float().masked_fill(~valid, 0.0)
        loss = loss + beta * ((-d).expm1() + d)
    return (loss.masked_fill(~valid, 0.0).sum(-1) / length).mean()
```

## 6. 与其他知识点的关系

- [[REINFORCE]]、[[baseline]] 和 [[variance reduction]] 解释为何中心化。[[RLOO]] 剔除自己，只在 §4.3 的条件下可直接比较偏差因子。
- [[PPO optimization]] 解释价值估计和训练角色。[[DPO]] 的经典离线训练使用固定偏好对，GRPO 则需要同题采样与评分。[[RLHF (PPO)]] 的反馈来源可以与更新算法分开选择。
- [[DrGRPO]] 调整组标准化与长度分母，[[DAPO]] 改变采样、裁剪、归约及长度奖励。读不同实现时把这些开关分开比较。

## 7. 常见误区与易错点

> [!warning] 三个常见判断
> 1. **参考模型**取决于是否需要参考惩罚及其他参考信号，评分规则不能决定 $\beta$。
> 2. **显存收益**取决于 critic 的真实占用、生成并发和部署方式，计算方法见 §3.4。
> 3. **标准差归一化**会放大低方差题目的微小分差，需要同时看原始奖励、组内差异和有效样本数。

## 8. 延伸细节

### 8.1 group size $G$ 的影响

对比不同组大小时，同时记录每题采样数、不同题目数、有效组比例和生成 token 总量。

### 8.2 DeepSeekMath 的无偏 KL estimator

固定前缀，令 $p=\pi_\theta$、$q=\pi_{\rm ref}$ 在同一支持集上为正。取 $d=\log p(a)-\log q(a)$。[DeepSeekMath 式 (4)](https://arxiv.org/pdf/2402.03300#page=14) 的逐 token 惩罚为

$$
k_3=e^{-d}+d-1=\frac{q(a)}{p(a)}-\log\frac{q(a)}{p(a)}-1.
$$

由 $e^{-d}\ge 1-d$ 得 $k_3\ge0$。当 $a\sim p$ 时，$\mathbb E_p[e^{-d}]=\sum_a q(a)=1$，所以 $\mathbb E_p[k_3]=D_{\rm KL}(p\Vert q)$。若采样策略是已经偏离当前策略的旧快照，直接平均通常不再具有这一保证。估计数值无偏也不能直接证明固定样本上的梯度无偏。

### 8.3 GRPO 的 off-policy 程度

采样来自旧快照，同批复用会改变新旧差异。裁剪宽度 $\varepsilon$ 不限制样本版本年龄。先核对 [[rollout train reference logprob一致性]] 的行为、近端和当前策略，再区分采样修正与 PPO 裁剪。若同版本 MoE 路由仍有差异，可对照 [[R3 rollout routing replay]]。

### 8.4 与 long-CoT / R1 的关系

长回答增加生成等待和截断概率。比较不同配方时同时记录每题采样数、长度分桶的正确率、超长惩罚、组内分差和归约分母。只看训练奖励无法区分格式改进、推理改进与奖励漏洞。

### 8.5 内容来源

DeepSeekMath GRPO：arXiv:2402.03300（Shao et al. 2024）。DeepSeek-V3 / R1 / R1-Zero 技术报告。verl / DAPO recipe。Schulman KL estimator blog。$(1-1/G)$ 偏差推导见 [[RLOO]] arXiv:2402.14740 附录与 baseline 理论。与 [[DrGRPO]] / [[RLOO]] / [[DAPO]] 的差异见各自笔记。

---
相关: [[整体目录#79. GRPO 体系|GRPO体系]] | [[REINFORCE]] | [[PPO clipped objective]] | [[advantage function]] | [[baseline]] | [[variance reduction]] | [[value network]] | [[GAE]] | [[RLHF (PPO)]] | [[DAPO]] | [[DrGRPO]] | [[RLOO]] | [[token-level与sequence-level objective]] | [[importance sampling与off-policy correction]] | [[KL penalty与KL control]] | [[rollout train reference logprob一致性]] | [[Actor-Critic]]
