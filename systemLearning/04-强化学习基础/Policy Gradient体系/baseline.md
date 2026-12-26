# baseline

> **所属章节**: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**baseline（基线）** 是策略梯度里**与动作 $a$ 无关、只依赖状态 $s_t$（或常量）的项 $b(s_t)$**，从 return $G_t$ 中减去后作为权重：$\nabla_\theta J=\mathbb{E}[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)(G_t-b(s_t))]$。它**不改变梯度的期望**（无偏），但若取 $b\approx V^\pi(s_t)$ 能**大幅降低梯度方差**——从 [[REINFORCE]] 演进到 [[Actor-Critic]]/[[advantage function]] 的关键一步。
**baseline（基线）** 是策略梯度中从回报 $G_t$ 减去的参考值。给定状态时，若基线与当前动作独立，并在策略损失中停止对基线求导，就能保留 on-policy score 估计的期望。选得合适可以降方差，见 [[REINFORCE]]、[[Actor-Critic]]。
## 2. 为什么需要它

[[REINFORCE]] 用 $G_t$ 作权重，问题：

- 同一状态 $s$ 下不同轨迹 $G_t$ 量级差异巨大（一条赢 +100，一条输 -10），梯度方差爆炸；
- 学习率被迫极小 → 收敛慢；
- "状态本身就好"的固定奖励淹没了"动作选择"的信号。

常用 $V^\pi(s_t)$ 估计同一状态的平均回报，$G_t-V^\pi(s_t)$ 是 [[advantage function]] 的采样估计。最小化回报残差与最小化梯度方差有不同的权重。

## 3. 核心概念

### 3.1 合法条件

$b$ 必须**不依赖 $a_t$**（可依赖 $s_t$、$\theta$、可是常量）。若依赖 $a_t$，$\mathbb{E}[\nabla\log\pi\cdot b]\ne0$，引入偏差。

合法形式：$b(s_t)$、$b(s_t;\phi)$（参数化）、常数 $b$、$b(\tau_{<t})$（历史但不含 $a_t$ 之后）。

### 3.2 最优 baseline

固定状态，记 $u=\nabla_\theta\log\pi_\theta(a_t|s_t)$。梯度期望与基线无关，最小化各分量方差之和等价于最小化二阶矩 $\mathbb E[(G_t-b)^2\|u\|^2\mid s_t]$。令对 $b$ 的导数为零，得 $b^*=\mathbb E[G_t\|u\|^2\mid s_t]/\mathbb E[\|u\|^2\mid s_t]$（分母为正）。若回报与 score 范数平方条件不相关，则 $b^*=V^\pi(s_t)$。

### 3.3 参数化 baseline（value network）

$V^\pi$ 未知，用神经网络 $V_\phi(s)$ 逼近（见 [[value network]]）。此时策略梯度变成：

$$\nabla_\theta J=\mathbb{E}\left[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)(G_t-V_\phi(s_t))\right]$$

这就是 **Actor-Critic** 的雏形（actor 学 $\pi_\theta$、critic 学 $V_\phi$）。$G_t-V_\phi$ 是 advantage 的 MC 估计。

### 3.4 baseline 变体

| 形式 | 来源 | 效果 |
|---|---|---|
| 常数 $b$ | batch 内 returns 均值 | 简单，减部分方差 |
| $V_\phi(s_t)$ | critic 网络 | 最常用，接近最优 |
| batch mean | 每 minibatch 归一化 returns | 工程小技巧 |
| 同状态其他动作 return | 留一法 | 更优但贵 |

## 4. 数学原理

### 4.1 无偏性证明

对任何 $b(s_t)$（不含 $a_t$）：

$$\begin{aligned}
\mathbb{E}_{a\sim\pi_\theta}[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)]
&= b(s_t)\sum_a\pi_\theta(a\mid s_t)\frac{\nabla_\theta\pi_\theta(a\mid s_t)}{\pi_\theta(a\mid s_t)}\\
&= b(s_t)\sum_a\nabla_\theta\pi_\theta(a\mid s_t)=b(s_t)\nabla_\theta 1=0
\end{aligned}$$

故 $\mathbb{E}[\nabla\log\pi\,(G_t-b)]=\mathbb{E}[\nabla\log\pi\,G_t]$，期望不变。

### 4.2 方差下降（降的是什么）

> [!note] 解答：这里的方差指什么？
> 看单个参数的梯度样本 $X=u_j(G_t-b)$。若 $N$ 个样本独立同分布，均值的方差为 $\mathrm{Var}(X)/N$。共享同组基线时要额外计入协方差。
>
> $\mathrm{Var}(X)=\mathbb E[X^2]-\mathbb E[X]^2$。基线不改变期望，因此只需比较二阶矩。例如固定状态下，若 $G_t=1$ 恒定，取 $b=1$ 可使梯度样本恒为零，而取 $b=3$ 会让原来的方差变成四倍。

### 4.3 与 advantage 的关系

$$A^{\pi_\theta}(s_t,a_t)=Q^{\pi_\theta}(s_t,a_t)-V^{\pi_\theta}(s_t)$$

用 $G_t$ 作 $Q^\pi$ 的 MC 估计，则 $G_t-V^\pi(s_t)\approx A^\pi$。**减 baseline = 用 advantage**。

## 5. 代码示例

以下为伪代码，假设完整回合已采集，值网络和 logprob 每步各返回一个标量。

```python
# Actor-Critic 骨架：critic 即 baseline
# 采集后 trans = [(s,a,r,logp,sn,done), ...]，算 returns 与 values
G = 0; returns = [0]*len(trans)
for t in reversed(range(len(trans))):
    G = trans[t][2] + gamma*G*(not trans[t][5]); returns[t]=G
returns = torch.tensor(returns)
values = torch.stack([ac.v(t[0]) for t in trans])
logps = torch.stack([t[3] for t in trans])

# advantage = G - V（baseline 减掉，detach 防 critic 梯度混进 actor）
adv = (returns - values.detach())
actor_loss  = -(logps * adv).mean()
critic_loss = ((values - returns)**2).mean()
loss = actor_loss + 0.5*critic_loss
```

## 6. 与其他知识点的关系

- **上游**: [[REINFORCE]]（baseline 是它的改进）、[[return与reward]]、[[policy与value function]]。
- **下游**: [[advantage function]]（$G-V=A$）、[[Actor-Critic]]（critic=baseline）、[[value network]]、[[variance reduction]]、[[PPO clipped objective]]、[[GAE]]。
- **对比**：
  - **baseline vs bias**：合法 baseline 无偏；只有依赖 $a_t$ 的"baseline"才引入偏差。
  - **baseline vs reward shaping**：shaping 改 reward（可能改最优策略），baseline 改梯度权重（不改期望、不改最优）。
  - **$V$ 作 baseline vs $V$ 作 target**：前者 $V$ 从 $G$ 里减（actor 用），后者 $V$ 被 $r+\gamma V'$ 回归（critic 用）。同一网络两种用法。
  - **baseline vs importance ratio**：baseline 减方差（同策略），ratio 处理 off-policy，正交机制。

## 7. 常见误区与易错点

1. **baseline 依赖 $a_t$** → 引入偏差，梯度期望改变。必须不含 $a_t$。
2. **把 $V$ 当 baseline 却没 detach**：critic 梯度混进 actor loss。`adv = (G - V).detach()` 或分开优化器。
3. **以为 baseline 改变最优策略**：合法 baseline 不改期望，最优策略不变；只改方差。
4. **baseline 学得不好还硬用**：$V_\phi$ 估偏差大时减方差效果打折，需 critic 收敛后再信 advantage。
5. **常数 baseline 当万能**：常数只减全局均值偏移，不减状态相关方差；状态相关 baseline（$V_\phi$）才强。
6. **off-policy 直接套 baseline 公式**：需先 importance reweight，否则梯度期望错。

## 8. 延伸细节

**control variate 视角**：baseline 是 **control variate**（控制变量）方法的特例——用与 $a$ 无关的已知量减方差，是蒙特卡洛方差缩减的经典工具，RL 里专门化成 $V^\pi$。

**LLM-RL 的角色**：RLHF 的 PPO 里 critic（value model）就是 baseline，advantage = return - critic。KL 惩罚项也可视作"把参考策略当 baseline"的连续版（见 [[KL penalty与KL control]]）。

**没有 critic 时**：用 batch 内 returns 均值 $\bar G$ 当常数 baseline 也行：`adv = G - G.mean()`。简单但不状态自适应，仅比裸 REINFORCE 略好。

---
相关: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]、[[REINFORCE]]、[[advantage function]]、[[Actor-Critic]]、[[value network]]、[[variance reduction]]、[[GAE]]、[[PPO clipped objective]]
