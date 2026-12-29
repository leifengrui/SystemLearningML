# GAE

> **所属章节**: [[整体目录#6.2 策略梯度与方差控制|策略梯度与方差控制]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

## 1. 一句话定义

**GAE（Generalized Advantage Estimation）** 是 [[advantage estimation]] 的主力方法，用参数 $\lambda\in[0,1]$ 在 **MC advantage**（$\hat A=G_t-V$，完整回报通常方差较高）与 **TD(0) advantage**（$\hat A=\delta_t$，依赖自举估值）之间做**指数加权插值**：

$$
\hat A_t^{GAE(\lambda)}=\sum_{k=0}^{\infty}(\gamma\lambda)^k\delta_{t+k},\qquad \delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
$$

- $\lambda=0$ → $\hat A_t=\delta_t$（TD(0)，低方差高偏差）；
- $\lambda=1$ → $\hat A_t=G_t-V_\phi$（MC，完整回报通常方差较高）；
- $0<\lambda<1$ → n-step advantage 的 $\lambda$ 加权平均（偏差-方差可调）。

[[PPO clipped objective]] 常用 GAE 估计优势。[GAE 原论文](https://arxiv.org/abs/1506.02438) 于 2015 年提交预印本。

> [!note] 一句话直觉
> 近处 reward 信得过（实际发生的），远处信 critic（$V_\phi$ 已含期望）。衰减率 $\gamma\lambda$ 控制"信 critic 的距离"：$\lambda$ 小只信一步实际、剩下靠 critic；$\lambda$ 大信很多步实际。**$\gamma$ 是折扣，$\lambda$ 是估计器参数，实际衰减率是乘积 $\gamma\lambda$**。

## 2. 为什么需要它

[[advantage function]] 说策略梯度用 $A^\pi=Q^\pi-V^\pi$ 作权重，但 $A^\pi$ 未知要估。两种朴素估法各有硬伤：

| 估法 | 形式 | 偏差 | 方差 | 问题 |
|---|---|---|---|---|
| MC | $G_t-V_\phi$ | 若 $V_\phi=V^\pi$ 则对真实优势无偏 | 常较高 | 需完整回合，估计容易受后续动作影响 |
| TD(0) | $\delta_t$ | 有偏（依赖 $V_\phi$） | 低 | critic 不准时方向错、只看一步太短视 |

想要的是"用几步实际 reward + critic 收尾"的 n-step，且能连续调节 n。GAE 的洞见：**对所有 n-step advantage 做 $\lambda$ 加权平均**，得到从 TD 到 MC 的连续谱，一个参数 $\lambda$ 即可调。

只有末端奖励时，整条回答可能共享同一回报。GAE 可以结合每个前缀的价值预测分配优势。[[GRPO]] 也能使用组内相对奖励，不要求逐步估值。

## 3. 核心概念详解

### 3.1 TD 误差 $\delta_t$（构造块）

$$
\delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
$$

- TD(0) 的 advantage 估计；
- $\mathbb{E}[\delta_t|s_t,a_t]=A^\pi$（$V_\phi=V^\pi$ 时无偏，§4.1）；
- 实际 $V_\phi\ne V^\pi$ 引入偏差，但单步方差小；
- "这步实际 reward + critic 对下一步的预测 - critic 对这步的预测" = 单步惊喜。

### 3.2 GAE 定义与两端点

$$
\hat A_t^{GAE(\lambda)}=\sum_{k=0}^{\infty}(\gamma\lambda)^k\delta_{t+k}=\delta_t+\gamma\lambda\,\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots
$$

无限轨迹且 TD 误差有界时，$\gamma\lambda<1$ 可保证绝对收敛。有限段直接在末尾停止，允许 $\gamma=\lambda=1$。

| $\lambda$ | GAE 等价于 |
|---|---|
| $0$ | $\delta_t$（TD(0) advantage） |
| $1$ | $\sum_k\gamma^k\delta_{t+k}=G_t-V_\phi$（MC advantage，望远镜和证明见 §4.2） |

GAE 严格包含 MC 与 TD 为特例。

### 3.3 从后往前递推（工程实现 $O(n)$）

$$
\hat A_t=\delta_t+\gamma\lambda\,\hat A_{t+1}
$$

连续片段末端设 $\hat A_T=0$，表示没有更多 TD 误差可用。末端的**状态价值**是否清零是另一个问题。令 $b_t$ 表示允许自举，$c_t$ 表示下一条误差仍属于同一轨迹且在当前片段内。实际倒推写成

$$
\delta_t=r_{t+1}+\gamma b_t V_\phi(s_{t+1})-V_\phi(s_t),\quad
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
$$

| 当前转移 | $b_t$ | $c_t$ |
|---|---:|---:|
| 普通步骤，批内还有同轨迹下一步 | 1 | 1 |
| 任务真正终止 | 0 | 0 |
| 外部时限截断并重置 | 1 | 0 |
| 本批到尾，任务未结束 | 1 | 0 |

截断时用**重置前最后一个观测**估值。若时间上限本就是任务规则，耗尽时属于真正终止，状态应包含剩余时间。并行采样时按环境分别递推。见 [Gymnasium 时间边界说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

**手算两步**。取 $\gamma=0.9,\lambda=0.8$，奖励依次为 1、2，两个决策点估值依次为 2、1。第一步误差为 $1+0.9\times1-2=-0.1$。

- 第二步真正终止，$\delta_1=2-1=1$，故 $\hat A_0=-0.1+0.72\times1=0.62$。
- 第二步外部截断，最后观测估值为 3，$\delta_1=2+0.9\times3-1=3.7$，故 $\hat A_0=-0.1+0.72\times3.7=2.564$。

### 3.4 GAE return target（critic 回归目标）

$$
\hat G_t=V_\phi(s_t)+\hat A_t^{GAE(\lambda)}
$$

用更新前的价值加**未标准化的优势**，得到冻结的价值回归目标。若随后给 actor 标准化优势，不要再拿它和价值相加。

### 3.5 $\gamma$ 与 $\lambda$ 的分工（易混点）

| 参数 | 角色 | 调大 | 典型值 |
|---|---|---|---|
| $\gamma$ | **折扣**（定义 return，时间偏好/收敛） | 远视、视野 $1/(1-\gamma)$ 增 | 0.99 |
| $\lambda$ | **GAE 偏差-方差**（信 critic 的距离） | 偏 MC、方差↑偏差↓ | 0.95 |

两者独立：$\gamma$ 是 MDP 的属性（定义 return），$\lambda$ 是估计器的属性（不改变 RL 目标）。GAE 的实际衰减率是乘积 $\gamma\lambda$，但 $\gamma$ 改 return 本身、$\lambda$ 只改估计法。混用会让 advantage 尺度与 target 错配。

### 3.6 LLM-RL 的 GAE 倒推（核心应用）

考虑只有末端奖励且无逐 token KL 奖励的一种设置。每条回答可以有不同长度，令 $T$ 为本条回答的有效长度，$r_T=r_\phi$。中间奖励为零，GAE 简化为

$$
\delta_{T-1}=r_\phi+\gamma V(s_T)-V(s_{T-1}),\quad \delta_{t<T-1}=\gamma V(s_{t+1})-V(s_t)
$$

任务结束时 $V(s_T)=0$。若 $\gamma=1$，直接来自末端奖励的贡献按 $\lambda^k$ 衰减，此外还有中间状态的价值项。$\lambda=1$ 时各步回报相同，但 $\hat A_t=r_\phi-V(s_t)$ 仍可不同。

## 4. 关键推导

### 4.1 $\delta_t$ 是 $A^\pi$ 的无偏估计（$V_\phi=V^\pi$ 时）

$$
\mathbb{E}_{s_{t+1}\sim P}[\delta_t]=R+\gamma\mathbb{E}[V^\pi(s_{t+1})]-V^\pi(s_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)
$$

用 $Q^\pi=R+\gamma\mathbb{E}[V^\pi]$。故 TD 误差理论无偏，偏差全来自 $V_\phi\ne V^\pi$。GAE 偏差也全来自此。

### 4.2 $\lambda=1$ 退化为 MC（望远镜和）

$$
\sum_{k=0}^{T-t-1}\gamma^k\delta_{t+k}=\sum_{k=0}^{T-t-1}\gamma^k\bigl(r_{t+k+1}+\gamma V(s_{t+k+1})-V(s_{t+k})\bigr)
$$

相邻两项的 $V(s_{t+k+1})$ 抵消（$\gamma^k\cdot\gamma V(s_{t+k+1})$ 与 $-\gamma^{k+1}V(s_{t+k+1})$），最终只剩首尾：

$$
=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}+\gamma^{T-t}V(s_T)-V(s_t)=G_t-V(s_t)\quad(V(s_T)=0)
$$

### 4.3 后向递推

$\hat A_t=\delta_t+\gamma\lambda(\delta_{t+1}+\gamma\lambda\,\delta_{t+2}+\cdots)=\delta_t+\gamma\lambda\,\hat A_{t+1}$。

### 4.4 GAE = n-step 的 $\lambda$ 加权平均

展开前 $n$ 个 TD 误差，中间的价值项抵消，得到 $\hat A_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k+1}+\gamma^n V(s_{t+n})-V(s_t)$。若还剩 $N$ 个转移，

$$
\hat A_t=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat A_t^{(n)}+\lambda^{N-1}\hat A_t^{(N)}.
$$

第 $k$ 个误差出现在所有 $n>k$ 的项中（$k$ 从 0 起），这些权重相加为 $\lambda^k$，再乘折扣 $\gamma^k$ 就回到前面的定义。末步若截断，$\hat A_t^{(N)}$ 仍带自举项。

### 4.5 偏差-方差随 $\lambda$

较大的 $\lambda$ 通常减少对中间估值的依赖，同时引入更多采样噪声。偏差和方差受奖励相关性、估值精度、片段长度影响，不保证随 $\lambda$ 严格单调变化。

## 5. 代码示例

Python 3 标准库，CPU 已核对终止、截断和跨回合隔离。每条记录依次为奖励、本步估值、真实后继估值、终止标记、外部截断标记。

```python
def gae(steps, gamma=0.9, lam=0.8):
    out = [0.0] * len(steps)
    tail = 0.0
    for t in reversed(range(len(steps))):
        r, v, next_v, terminated, truncated = steps[t]
        delta = r + (0.0 if terminated else gamma * next_v) - v
        if terminated or truncated:
            tail = 0.0
        tail = delta + gamma * lam * tail
        out[t] = tail
    return out

first = (1, 2, 1, False, False)
end = (2, 1, 0, True, False)
timeout = (2, 1, 3, False, True)
new_episode = (100, 0, 0, True, False)
assert abs(gae([first, end])[0] - 0.62) < 1e-9
assert abs(gae([first, timeout, new_episode])[0] - 2.564) < 1e-9
assert gae([first, end], gamma=1, lam=1) == [1., 1.]
```

PyTorch 的张量实现与固定批次更新见 [[强化学习CPU实验]]。

> [!tip] 关键接口
> - 递推必须**从后往前**（`reversed`），正推会漏项；
> - 衰减率是 $\gamma\lambda$，写成 `lam*A[t+1]` 漏 $\gamma$ 会算错尺度；
> - $\delta$ 计算时 critic 用 `torch.no_grad()` 或 detach，避免策略损失沿价值估计反传。

## 6. 与其他知识点的关系

- **上游**: [[advantage function]]（要估的量）、[[advantage estimation]]（方法族总览）、[[return与reward]]（$G_t$、$\gamma$）、[[Actor-Critic]]（critic $V_\phi$）、TD 学习（$\delta_t$）。
- **下游**: [[PPO clipped objective]]（GAE 是 PPO 标配 advantage）、A3C/A2C、IMPALA（V-trace 是 off-policy 版 GAE）、RLHF 的 token 级信用分配。
- **对比**:
  - **GAE vs n-step**：n-step 固定一个 n；GAE 是所有 n 的 $\lambda$ 加权平均，自适应。
  - **GAE vs V-trace**：V-trace 是 off-policy 版（带截断 importance ratio），IMPALA 用；GAE 是 on-policy。
  - **$\gamma$ vs $\lambda$**：见 §3.5，前者折扣后者估计器参数。
  - **GAE return $V+A$ vs 裸 $G_t$**：前者稳（critic 先验+修正），后者高方差。

## 7. 常见误区

1. **递推方向错（正推）**：必须从后往前（$A_t$ 依赖 $A_{t+1}$），`for t in reversed(range(...))`。
2. **衰减率用 $\lambda$ 而非 $\gamma\lambda$**：写成 `A[t]=deltas[t]+lam*A[t+1]` 漏 $\gamma$ 会算错尺度。
3. **优势没停止梯度**。给策略损失的权重应固定，否则会出现经过 critic 的额外梯度路径。
4. **critic target 用裸 advantage `A` 不加 `V`**：丢 baseline，critic 学偏；用 `target = V + A`。
5. **终止步 $V$ 不置 0**：$s_T$ 终止态 $V(s_T)=0$；不置 0 则 $\delta_{T-1}$ 含虚假 $V$，advantage 全错。
6. **不区分任务类型**。有限回合可取 $\gamma=1$，持续任务需另查回报的收敛条件。
7. **LLM-RL 中间步 $r=0$ 时 $\delta$ 写错**：$\delta_{t<T-1}=\gamma V(s_{t+1})-V(s_t)$（无 reward），$\delta_{T-1}=r_\phi+\gamma V(s_T)-V(s_{T-1})$。
8. **只按经验填 $\lambda$**。长序列可比较 $(\gamma\lambda)^k$ 和不同位置的估值误差，再判断对远端奖励的敏感性。
9. **忽略标准化范围**。若选择标准化，只统计有效位置，并检查样本数、零方差与并行副本间的统计范围。
10. **off-policy 用旧 GAE**：策略变了 advantage 变，需重算或 importance reweight（V-trace）；GAE 是 on-policy 估计。

## 8. PPO 多 epoch 中的不变性

本文的 PPO 示例在同一批数据的多个 epoch 中固定旧概率、原始优势和价值目标。每轮重新计算当前概率与当前价值。若改成随 critic 更新而重算优势，训练目标也随之改变，比较时应标明这一差异。见 [[PPO clipped objective]]。

---
相关: [[整体目录#6.2 策略梯度与方差控制|PPO]]、[[advantage function]]、[[advantage estimation]]、[[PPO clipped objective]]、[[return与reward]]、[[Actor-Critic]]
