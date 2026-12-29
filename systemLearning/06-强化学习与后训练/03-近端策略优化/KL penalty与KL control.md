# KL penalty与KL control

> **所属章节**: [[整体目录#6.3 近端策略优化|近端策略优化]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

## 1. 一句话定义

**KL penalty** 用惩罚项限制策略分布偏离，**KL control** 根据观测到的偏离调整惩罚系数或提前结束本轮更新。读代码时先找两个分布，再找采样来自谁、沿哪个维度求和。

> [!note] 名字辨析
> 最大化奖励时减去 $\beta\,\mathrm{KL}$，最小化损失时加上 $\beta\,\mathrm{KL}$，其中 $\beta\ge0$。早停只改变还会执行多少次更新。

## 2. 为什么需要它

[[PPO clipped objective]] 限制单个采样动作在某个方向上继续改善代理目标的收益。其他样本仍可改变共享参数，未采到的动作也可能发生很大变化。多轮复用时，可监测当前策略相对采样快照的漂移。

RLHF 还可能希望整个训练过程中保留参考模型的行为。若每轮只比较上一轮，许多次小变化也能累积成很大的总偏移。这是第二个需要单独监测的问题。两种约束都不能单独保证性能单调提升，或完全避免 [[policy collapse]]、[[KL explosion]] 与 [[reward hacking]]。

## 3. 核心概念详解

### 3.1 三种 KL 约束形态对比

| 形态 | 加在哪 | 约束到谁 | 系数 | 何时用 |
|---|---|---|---|---|
| **reward KL penalty** | per-token reward $r_t$ | $\pi_{\text{ref}}$（SFT） | $\beta$（fixed/adaptive） | RLHF 标配（OpenAI/InstructGPT） |
| **loss KL penalty** | PPO loss $L$ | $\pi_{\theta_{old}}$ | $\beta$（adaptive） | 原始 PPO paper 的备选目标，实际少用 |
| **target_kl early stop** | 训练循环 | $\pi_{\theta_{old}}$（本批漂移） | KL 阈值 | 限制后续更新次数 |

> [!note] 两种"参考"的区别
> - $\pi_{\text{ref}}$：**冻结的 SFT/reference 模型**，整个 RLHF 全程不变，是"语言能力锚点"；
> - $\pi_{\theta_{old}}$：**当前 rollout 周期的采样快照**，每个 PPO 迭代重置，是"防本批漂移"。
>
> 固定参考模型时，跨训练轮次比较参考 KL。每轮 PPO 快照刷新后，本轮新旧策略的 KL 可以重新接近零。

### 3.2 reward KL penalty（RLHF 主力）

设在状态 $s_t$ 从采样策略 $\pi_{\rm old}$ 得到 token $a_t$。用冻结的 $\pi_{\rm ref}$ 对同一动作评分，把该步奖励改为

$$
r'_{t+1}=r_{t+1}-\beta\left[\log\pi_{\rm old}(a_t\mid s_t)-\log\pi_{\rm ref}(a_t\mid s_t)\right].
$$

这份奖励进入 [[GAE]]，进而影响 [[advantage function]] 的估计。单个 token 的 log-ratio 可以为负。按采样分布求期望才是非负的 KL。后续多轮更新中固定这批奖励，不能把旧样本的均值直接视作当前策略对参考策略的 KL。

### 3.3 loss KL penalty（Adaptive KL Penalty 版）

原始 PPO paper 的备选目标（与 clipped surrogate 二选一）：

$$
L^{KPEN}=L^{IS}-\beta\,\mathbb{E}_t[\text{KL}(\pi_{\theta_{old}}\|\pi_\theta)]
$$

这里的 $L^{IS}$ 是概率比加权的优势，$L^{KPEN}$ 按最大化写。若实现采用梯度下降，最小化 $-L^{KPEN}$，KL 项取正。见 [PPO 原论文 §4](https://arxiv.org/abs/1707.06347)。

### 3.4 KL 方向：forward vs reverse

对离散分布，$D_{\rm KL}(P\Vert Q)=\sum_{a:P(a)>0}P(a)\log(P(a)/Q(a))$。若 $P=(1,0)$、$Q=(0.5,0.5)$，正向为 $\log 2$，反向却是无穷大，因为后者有一项把正概率除以零。

以参考分布为基准，常把 $D_{\rm KL}(\pi_{\rm ref}\Vert\pi_\theta)$ 称为 forward KL，它对遗漏参考模型的高概率区域敏感。reverse KL 即 $D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})$，它对当前策略把概率放到参考模型极低概率区域敏感。术语可能随基准变化，记录两边的分布顺序更清楚。

### 3.5 Adaptive KL controller

若观测到当前批的参考 KL 高于目标，可让下一批的 $\beta$ 变大，反之变小。一个示意规则是超过目标的 1.5 倍时把 $\beta$ 乘 1.5，低于目标的 $1/1.5$ 时除以 1.5。这里的倍率仅用于演示，要保证测量值和目标的单位一致。

### 3.6 target_kl early stopping（最常用）

每轮更新后，用**更新后的当前策略**重新计算同一组有效动作的 logprob，与固定的采样快照比较。若估计 KL 已超阈值，可停止该批剩余更新。已经执行的更新不会自动回滚，改变监测频率也会改变可检测的漂移范围。

### 3.7 估计 KL 的几种方式

固定状态，记 $p=\pi_{\rm old}$、$q=\pi_\theta$，$\rho=q(a)/p(a)$。假设两个分布都有完整支持，以下三种写法都对 $a\sim p$ 取期望。

| 样本统计量 | 期望 | 理由 |
|---|---|---|
| $-\log\rho$ | $D_{\rm KL}(p\Vert q)$ | 展开定义，单样本可为负 |
| $(\rho-1)-\log\rho$ | $D_{\rm KL}(p\Vert q)$ | $\mathbb E_p[\rho]=\sum_a q(a)=1$，且单样本非负 |
| $\rho\log\rho$ | $D_{\rm KL}(q\Vert p)$ | $p(a)\rho=q(a)$，分布顺序反转 |

若用温度或 top-k 改变了采样分布，先核实分母和支持集。截掉某些动作后，$\mathbb E_p[\rho]=1$ 未必还成立。

## 4. 关键推导

### 4.1 KL-constrained PO 的拉格朗日

$$
\max_\theta\,\mathbb{E}_{\pi_\theta}[r]\quad\text{s.t.}\quad\text{KL}(\pi_{ref}\|\pi_\theta)\le\delta
$$

记 $K=D_{\rm KL}(\pi_{\rm ref}\Vert\pi_\theta)$。对约束 $K-\delta\le0$ 引入 $\beta\ge0$，最大化 $\mathbb E[r]-\beta(K-\delta)$。固定 $\beta$ 时可去掉常数 $\beta\delta$。这里展示一种 KL 约束，§4.2 的 RLHF 目标采用相反的分布顺序。

### 4.2 reward KL penalty 的等价目标

令 $R_{\rm RM}$ 包含任务奖励及其折扣。按当前策略采样并对每步的 log-ratio 取条件期望，得到

$$
J(\theta)=\mathbb{E}_{\pi_\theta}[R_{\text{RM}}]-\beta\,\mathbb{E}_{\pi_\theta}\left[\sum_t\gamma^t\,\text{KL}(\pi_\theta\|\pi_{ref})\right]
$$

这正是 RLHF 标准目标 **max reward - β·KL**，与 [[DPO]] 推导的出发点一致。

### 4.3 per-token log-ratio 是 reverse KL 的无偏估计

$$
\mathbb{E}_{a\sim\pi_\theta}\left[\log\frac{\pi_\theta(a|s)}{\pi_{ref}(a|s)}\right]=\text{KL}(\pi_\theta(\cdot|s)\|\pi_{ref}(\cdot|s))
$$

这一步只用了 KL 的定义。若使用旧样本，就将式中采样策略和分子都替换为 $\pi_{\rm old}$，得到的是旧策略相对参考模型的 KL。

### 4.4 与 ratio clipping 的层次互补

- **clip** 只改变代理目标的有利越界分支，实际 $\rho_t$ 仍能越界。
- **KL penalty** 改变奖励或损失，先确认约束的是哪一对分布。
- **target_kl early stop** 依据批次统计决定是否继续。可以与前两者组合，需避免重复计入同一惩罚。

## 5. 代码示例

Python 3 标准库，已用 CPU 枚举两个动作验证 KL 的两个方向。用精确概率加权代替随机抽样，不更新模型。

```python
from math import log, isclose

old, current, ref = (0.8, 0.2), (0.5, 0.5), (0.6, 0.4)
def kl(p, q):
    return sum(x * log(x / y) for x, y in zip(p, q))  # 本例概率均为正

beta, target = 0.1, 0.02
reward_delta = [-beta * log(x / y) for x, y in zip(old, ref)]
assert isclose(sum(p * r for p, r in zip(old, reward_delta)), -beta * kl(old, ref))

ratios = [y / x for x, y in zip(old, current)]
drift = sum(p * (r - 1 - log(r)) for p, r in zip(old, ratios))
reverse = sum(p * r * log(r) for p, r in zip(old, ratios))
assert isclose(drift, kl(old, current))
assert isclose(reverse, kl(current, old))
assert drift > target and not isclose(drift, reverse)
```

> [!tip] 实现要点
> 参考模型固定时关闭其参数梯度，采样时的 logprob 和奖励也从计算图分离。优化当前策略的概率比时保留当前 logprob 的梯度。统计漂移时排除 padding 和不参与目标的 prompt 位置。

## 6. 与其他知识点的关系

- **上游**: [[PPO clipped objective]]（clip 外的第二道闸）、信息论（KL 散度）、TRPO（KL 约束的来源）、[[policy与value function]]。
- **下游**。RLHF 可选择 [[SFT]] 模型作参考。[[DPO]] 从带参考 KL 的偏好优化目标出发推导损失。
- **对比**。[[entropy bonus]] 鼓励探索，参考 KL 鼓励接近特定分布，二者既可能同向也可能相互制约。

## 7. 常见误区

1. 把当前策略对参考策略的差异用于 PPO 新旧策略早停。参考模型即使不更新，两项也可能差别很大。
2. 只看样本均值正负。单条 log-ratio 可为负，非负性针对 KL 的期望。
3. 对同一项 KL 既扣奖励又加损失。先列出各自的方向、目标分布和权重，再判断是否重复。
4. 直接对所有位置取均值。先排除无效位置，再决定按 token 等权还是按回答等权。

## 8. LLM-RL 的 KL 系数典型值

$\beta$ 与奖励尺度、序列长度及归约方式有关。假设每条回答有 100 个有效 token，每个 token 平均 KL 为 0.02 nat，则每条回答累计 2 nat。若 $\beta=0.1$，累计期望扣分为 0.2。换成 token 均值后，沿用同一系数得到 0.002。以上是换算示例，不代表通用默认值。

监测参考 KL 持续升高时，检查惩罚符号、$\beta$ 是否过小、奖励尺度和学习率。若只有新旧策略 KL 升高，先查本批复用轮数、采样版本和有效位置掩码。


---
相关: [[整体目录#6.3 近端策略优化|PPO]]、[[PPO clipped objective]]、[[entropy bonus]]、[[policy collapse]]、[[KL explosion]]、[[reward hacking]]、[[SFT]]、[[DPO]]、[[policy与value function]]
