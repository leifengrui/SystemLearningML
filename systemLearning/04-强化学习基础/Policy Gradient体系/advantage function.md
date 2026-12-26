# advantage function

> **所属章节**: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**优势函数** $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ 衡量在状态 $s$ 选择动作 $a$，比按策略 $\pi$ 的平均水平好多少。两项的单位都和 [[return与reward]] 中的回报一致。

## 2. 为什么需要它

在一个好状态里，拿到正回报的动作也可能低于平均水平。[[REINFORCE]] 用实际回报加权，减去合适的状态 [[baseline]] 能保留梯度期望并可能降低方差。[[Actor-Critic]] 还可利用后继状态估值，提前得到动作反馈。

## 3. 核心概念

### 3.1 定义与性质

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

- $V^\pi(s)=\mathbb{E}_{a\sim\pi}[Q^\pi(s,a)]$ → $\mathbb{E}_{a\sim\pi}[A^\pi(s,a)]=0$（advantage 对策略动作的期望为 0）。
- $Q^\pi=V^\pi+A^\pi$（dueling 网络据此分头估 $V$ 与 $A$）。

例如在 [[贝尔曼方程与网格世界]] 一类任务里，设有两个合法动作，动作价值分别为 4 和 0，策略概率分别为 0.75 和 0.25。状态价值 $0.75\times4+0.25\times0=3$，优势分别为 1 和 $-3$。按策略加权的平均是 0，两个动作等权平均却是 $-1$。有限批次的样本均值也不一定为零。

### 3.2 在策略梯度里的角色

对起点折扣目标 $J=\mathbb E[G_0]$，有

$$
\nabla_\theta J(\theta)=\mathbb{E}\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,A^{\pi_\theta}(s_t,a_t)\right]
$$

单条样本对策略的作用方向由优势符号决定，其他样本、共享参数和裁剪也会影响实际更新。

### 3.3 估计方法对比

| 方法 | 公式 | 偏差/方差 |
|---|---|---|
| **MC** | $\hat A_t=G_t-V_\phi(s_t)$ | 完整回报，优势误差还取决于基线 |
| **TD(0)** | $\hat A_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)=\delta_t$ | 一步自举，依赖后继估值 |
| **GAE** | $\hat A_t^{GAE(\lambda)}=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$ | 偏差/方差可调（λ 插值） |

$\delta_t$ 是 TD 误差。真正终止时令后继价值为 0。比较三种估计的边界条件见 [[advantage estimation]]。

### 3.4 归一化

同一批有效样本可用 `(A-A.mean())/(A.std(unbiased=False)+1e-8)` 控制尺度。中心化保留相对排序，却可能改变某个样本的符号。只剩一个样本时该值为零。见 [[variance reduction]]。

## 4. 数学原理

### 4.1 advantage 形式的策略梯度

从 [[REINFORCE]] $\nabla J=\mathbb{E}[\sum_t\gamma^t\nabla\log\pi\,G_t]$，[[baseline]] 证明减 $V^\pi(s_t)$ 无偏：

$$
\nabla J=\mathbb{E}\left[\sum_t\gamma^t\nabla\log\pi_\theta(a_t\mid s_t)(G_t-V^\pi(s_t))\right]
$$

而 $\mathbb{E}[G_t\mid s_t,a_t]=Q^\pi(s_t,a_t)$，故 $G_t-V^\pi(s_t)$ 是 $A^\pi=Q^\pi-V^\pi$ 的无偏 MC 估计。

### 4.2 TD 误差是 advantage 的无偏估计

$$
\delta_t=r_{t+1}+\gamma V^\pi(s_{t+1})-V^\pi(s_t)
$$

$$
\mathbb{E}[\delta_t\mid s_t,a_t]=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)
$$

（$V^\pi$ 精确时）。这是用 $\delta_t$ 替代 $G_t-V$ 的依据，也是 [[GAE]] 的构造块。

### 4.3 GAE 偏差-方差插值

$$
\hat A_t^{GAE(\lambda)}=\sum_{k=0}^{\infty}(\gamma\lambda)^k\delta_{t+k}
$$

$\lambda=0$ 取一步 TD，$\lambda=1$ 使用片段内全部奖励，若在真正终点前截断仍需自举。详见 [[GAE]]。

## 5. 代码示例

以下为伪代码，仅对完整回合比较 MC 和 TD，`trans` 各项依次为状态、动作、奖励、后继状态、真正终止标记。示例按采样步等权，未运行训练。

```python
# 1) MC advantage: A = G - V
G = 0; Gs = [0]*len(trans)
for t in reversed(range(len(trans))):
    G = trans[t][2] + gamma*G*(not trans[t][4]); Gs[t]=G
Gs = torch.tensor(Gs, dtype=torch.float32)
Vs = torch.stack([ac.v(t[0]) for t in trans])
adv_mc = (Gs - Vs.detach())          # detach 防 critic 梯度混进 actor

# 2) TD(0) advantage: A = delta = r + gamma V(s') - V(s)
deltas = torch.tensor([t[2] + gamma*(0.0 if t[4] else ac.v(t[3]).item()) - ac.v(t[0]).item() for t in trans])

# 3) advantage 归一化（工程标配）
adv = (adv_mc - adv_mc.mean())/(adv_mc.std(unbiased=False)+1e-8)
logps = torch.stack([ac.pi(t[0]).log_prob(t[1]) for t in trans])
actor_loss = -(logps * adv).mean()
critic_loss = ((Vs - Gs)**2).mean()
```

## 6. 与其他知识点的关系

- **上游**: [[policy与value function]]（$Q,V$ 定义）、[[return与reward]]（$G$）、[[baseline]]（$G-V=A$ 的来源）、[[REINFORCE]]。
- **下游**: [[Actor-Critic]]、[[GAE]]、[[advantage estimation]]、[[PPO clipped objective]]（ratio×advantage clipping）、[[value network]]、dueling DQN（$Q=V+A$）。
- **对比**：
  - **advantage vs $Q$/$V$**：$A=Q-V$；策略梯度用 $A$ 或 $Q$ 等价（差 baseline），用 $A$ 数值更稳。
  - **MC/TD/GAE advantage**：见 §3.3 偏差-方差权衡。

## 7. 常见误区与易错点

1. **优势参与额外求导**。按策略梯度更新时，用 `adv = (G - V).detach()` 避免损失通过估值多出一条梯度路径。
2. **混淆 advantage 与 return**：advantage 期望为 0（对策略动作），return 不为 0；用错会让梯度有偏/方差大。
3. **TD advantage 当 MC 用**：$\delta_t$ 依赖 $V_\phi$ 估准，未收敛时偏差大；早期用 MC，稳定后用 TD/GAE。
4. **把 $\lambda$ 当成统一常数**。应比较同一批数据上的短步自举与整段回报，并检查 critic 误差及采样边界。
5. **把标准化当成固定步骤**。先确定在整个批次、单个 prompt 组还是各副本内统计，以及全组同分时如何处理。
6. **off-policy 用旧 advantage**：策略变了 advantage 也变，需重算或 importance reweight。

## 8. 延伸细节

**LLM-RL 里的 advantage**。若只有末尾得分且 $\gamma=1$，每个有效 token 对应的完整回报可相同。不同前缀的 $V_\phi$ 仍能不同，因而 $G_t-V_\phi(s_t)$ 会随位置变化。

**advantage 与 regret 同构**：bandit 里 advantage ≈ regret（选某臂比最优少多少）；MDP 里 advantage 是"比策略平均好多少"。两者都是"相对量"。

---
相关: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]、[[baseline]]、[[REINFORCE]]、[[Actor-Critic]]、[[GAE]]、[[variance reduction]]、[[PPO clipped objective]]
