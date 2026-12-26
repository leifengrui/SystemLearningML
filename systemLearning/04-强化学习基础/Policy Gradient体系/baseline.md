# baseline

> **所属章节**: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**baseline（基线）** 是策略梯度中从回报 $G_t$ 减去的参考值。给定状态时，若基线与当前动作独立，并在策略损失中停止对基线求导，就能保留 on-policy 策略梯度估计的期望。选得合适可以降方差，见 [[REINFORCE]]、[[Actor-Critic]]。

## 2. 为什么需要它

[[REINFORCE]] 用 $G_t$ 作权重，问题：

- 同一状态 $s$ 下不同轨迹 $G_t$ 量级差异巨大（一条赢 +100，一条输 -10），梯度方差爆炸；
- 学习率被迫极小 → 收敛慢；
- "状态本身就好"的固定奖励淹没了"动作选择"的信号。

常用 $V^\pi(s_t)$ 估计同一状态的平均回报，$G_t-V^\pi(s_t)$ 是 [[advantage function]] 的采样估计。最小化回报残差与最小化梯度方差有不同的权重。

## 3. 核心概念

### 3.1 合法条件

使 $\mathbb{E}[\nabla\log\pi\cdot b\mid s_t]=0$ 的一个充分条件是，给定状态时 $b$ 与当前动作独立。若直接使用依赖动作的值，通常会引入偏差。

合法形式：$b(s_t)$、$b(s_t;\phi)$（参数化）、常数 $b$、$b(\tau_{<t})$（历史但不含 $a_t$ 之后）。

### 3.2 最优 baseline

固定状态，记 $u=\nabla_\theta\log\pi_\theta(a_t|s_t)$。梯度期望与基线无关，最小化各分量方差之和等价于最小化二阶矩 $\mathbb E[(G_t-b)^2\|u\|^2\mid s_t]$。令对 $b$ 的导数为零，得 $b^*=\mathbb E[G_t\|u\|^2\mid s_t]/\mathbb E[\|u\|^2\mid s_t]$（分母为正）。若回报与 score 范数平方条件不相关，则 $b^*=V^\pi(s_t)$。

### 3.3 参数化 baseline（value network）

$V^\pi$ 未知，用神经网络 $V_\phi(s)$ 逼近（见 [[value network]]）。对从起点折扣的目标 $J=\mathbb E[G_0]$，$G_t$ 从第 $t$ 步重新折扣，故补上 $\gamma^t$ 后得：

$$
\nabla_\theta J=\mathbb{E}\left[\sum_t\gamma^t\nabla\log\pi_\theta(a_t\mid s_t)(G_t-V_\phi(s_t))\right]
$$

这就是 **Actor-Critic** 的雏形（actor 学 $\pi_\theta$、critic 学 $V_\phi$）。$G_t-V_\phi$ 是 advantage 的 MC 估计。

### 3.4 baseline 变体

| 形式 | 来源 | 效果 |
|---|---|---|
| 常数 $b$ | 采样前确定的历史均值 | 简单，无法适应不同状态 |
| $V_\phi(s_t)$ | 采样前固定的 critic 网络 | 估计状态下的平均回报 |
| batch mean | 同批样本的回报均值 | 含自身回报，需检查偏差 |
| 同状态其他采样的 return | 留一法 | 其他样本条件独立时可消除自包含项 |

## 4. 数学原理

### 4.1 无偏性证明

对任何 $b(s_t)$（不含 $a_t$）：

$$
\begin{aligned}
\mathbb{E}_{a\sim\pi_\theta}[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)]
&= b(s_t)\sum_a\pi_\theta(a\mid s_t)\frac{\nabla_\theta\pi_\theta(a\mid s_t)}{\pi_\theta(a\mid s_t)}\\
&= b(s_t)\sum_a\nabla_\theta\pi_\theta(a\mid s_t)=b(s_t)\nabla_\theta 1=0
\end{aligned}
$$

故 $\mathbb{E}[\nabla\log\pi\,(G_t-b)]=\mathbb{E}[\nabla\log\pi\,G_t]$，期望不变。

### 4.2 方差下降（降的是什么）

> [!note] 解答：这里的方差指什么？
> 看单个参数的梯度样本 $X=u_j(G_t-b)$。若 $N$ 个样本独立同分布，均值的方差为 $\mathrm{Var}(X)/N$。共享同组基线时要额外计入协方差。
>
> $\mathrm{Var}(X)=\mathbb E[X^2]-\mathbb E[X]^2$。基线不改变期望，因此只需比较二阶矩。例如固定状态下，若 $G_t=1$ 恒定，取 $b=1$ 可使梯度样本恒为零，而取 $b=3$ 会让原来的方差变成四倍。

### 4.3 与 advantage 的关系

$$
A^{\pi_\theta}(s_t,a_t)=Q^{\pi_\theta}(s_t,a_t)-V^{\pi_\theta}(s_t)
$$

用完整回报估 $Q^\pi$，减去真实状态价值时 $\mathbb E[G_t-V^\pi(s_t)\mid s_t,a_t]=A^\pi(s_t,a_t)$。改用一般基线仍可保留策略梯度的期望，但不一定得到真实优势的无偏估计。

## 5. 代码示例

以下为伪代码，按采样步等权演示，假设完整回合已采集，值网络和 logprob 每步各返回一个标量。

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
- **下游**: [[advantage function]]（用 $G-V$ 估计优势）、[[Actor-Critic]]（critic=baseline）、[[value network]]、[[variance reduction]]、[[PPO clipped objective]]、[[GAE]]。
- **对比**：
  - **baseline vs bias**：合法 baseline 无偏；只有依赖 $a_t$ 的"baseline"才引入偏差。
  - **baseline vs reward shaping**：shaping 改 reward（可能改最优策略），baseline 改梯度权重（不改期望、不改最优）。
  - **$V$ 作 baseline vs $V$ 作 target**：前者 $V$ 从 $G$ 里减（actor 用），后者 $V$ 被 $r+\gamma V'$ 回归（critic 用）。同一网络两种用法。
  - **baseline vs importance ratio**：baseline 减方差（同策略），ratio 处理 off-policy，正交机制。

## 7. 常见误区与易错点

1. **直接减去动作相关项**。若没有额外修正，可能改变梯度期望。
2. **让策略损失沿估值反传**。用 `adv = (G - V).detach()`，分开优化器本身不会切断这条计算路径。
3. **以为 baseline 改变最优策略**：合法 baseline 不改期望，最优策略不变；只改方差。
4. **baseline 学得不好还硬用**：$V_\phi$ 估偏差大时减方差效果打折，需 critic 收敛后再信 advantage。
5. **常数 baseline 当万能**：常数只减全局均值偏移，不减状态相关方差；状态相关 baseline（$V_\phi$）才强。
6. **off-policy 直接套 baseline 公式**：需先 importance reweight，否则梯度期望错。

## 8. 延伸细节

**control variate 视角**：baseline 是 **control variate**（控制变量）方法的特例——用与 $a$ 无关的已知量减方差，是蒙特卡洛方差缩减的经典工具，RL 里专门化成 $V^\pi$。

**LLM-RL 的角色**。PPO 中 critic 可作状态基线。[[KL penalty与KL control]] 中的采样 log-ratio 随动作而变，将其加入奖励会改变优化目标。

**没有 critic 时**。同一状态独立采样 $n>1$ 次，令 $\bar G_{-i}$ 为其余 $n-1$ 条的平均回报。把 $\bar G=(G_i+(n-1)\bar G_{-i})/n$ 代入得 $G_i-\bar G=(1-1/n)(G_i-\bar G_{-i})$。同批均值会把留一法的信号缩小，$n=1$ 时减自身直接归零。`detach()` 只切断计算图，不能消除统计依赖。

---
相关: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]、[[REINFORCE]]、[[advantage function]]、[[Actor-Critic]]、[[value network]]、[[variance reduction]]、[[GAE]]、[[PPO clipped objective]]
