# Actor-Critic

> **所属章节**: [[整体目录#14. Actor-Critic|Actor-Critic]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**Actor-Critic（A-C）** 把决策和评估分给两个角色。actor 用策略 $\pi_\theta(a\mid s)$ 选动作，critic 估计按该策略行动的回报。下文先用状态价值 $V_\phi(s)$（[[value network]]）构造优势 $\hat A_t$（[[advantage estimation]]），再在 §8.3 讨论直接学习动作价值 $Q_\phi(s,a)$ 的连续控制算法。

> [!note] reward → return → value → advantage
> 从 $s_t$ 做动作 $a_t$ 后得到 $r_{t+1}$，从这一步起的折扣和是 $G_t$。固定状态，$\mathbb E[G_t\mid s_t]=V^\pi(s_t)$。再固定动作，得到 $Q^\pi(s_t,a_t)$。两者之差 $A^\pi=Q^\pi-V^\pi$ 表示这个动作比按策略平均选择好多少。

## 2. 为什么需要它

[[REINFORCE]] 要等完整回合才能得到 $G_t$。从回报里减去与当前动作条件独立的 [[baseline]] 能保留策略梯度的期望，合适的基线还可降低方差。单纯减去基线仍要等到回合结束。若用 critic 对未来的估计补齐尚未观察到的回报，就能提前更新，代价是自举可能带来偏差。

## 3. 怎么工作

### 3.1 两半：actor 与 critic

| 角色 | 网络 | 学什么 | 损失 |
|---|---|---|---|
| actor | $\pi_\theta(a\mid s)$ | 策略（决策） | $-\hat A_t\log\pi_\theta(a_t\mid s_t)$ |
| critic | $V_\phi(s)$ | 状态价值（评估） | $(V_\phi(s_t)-y_t)^2$ |

上表按单个采样步写损失。critic 的估计影响 actor 的更新方向，actor 改变策略又会改变 critic 所学的价值。

### 3.2 advantage 是耦合点

$$
\hat A_t =
\begin{cases}
G_t - V_\phi(s_t) & \text{MC，需完整回合}\\
\delta_t = r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t) & \text{TD(0)，一步自举}\\
\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k} & \text{GAE，组合多步误差}
\end{cases}
$$

式中 $\gamma$ 为折扣，$\lambda$ 控制远处 TD 误差的权重。真正终止时把后继价值置零，外部截断可用重置前最后状态的价值自举。两种情况均在该步结束 GAE 累加。各估计量的适用条件见 [[advantage estimation]]。

### 3.3 critic 的训练目标

用采样时的固定估值计算目标 $y_t$。MC 取 $G_t$，TD(0) 取即时奖励加允许自举的后继价值，GAE 可取 $V_{\rm old}(s_t)+\hat A_t$。回归目标使用归一化前的优势，按半梯度更新时对目标停止求导。

### 3.4 共享骨干 vs 独立网络

| 方案 | 优 | 劣 | 用 |
|---|---|---|---|
| 共享 encoder 分头 | 省算力、特征复用 | actor/critic loss 冲突 | CV/Atari/A2C |
| 独立两网络 | 可以分别调整结构和优化器 | 需要额外显存和计算 | 部分 RLHF-PPO 实现 |

共享骨干时，把两个损失相加后统一反向传播。若需梯度范数裁剪，在反向后、优化器更新前执行，避免多个优化器重复更新同一组参数。独立网络可分别设置学习率。

### 3.5 on-policy 属性

Actor-Critic 描述角色分工。数据关系另看行为策略和目标策略（[[policy与value function]]）。A2C 通常用当前策略采样，PPO 在一批采样快照附近做有限次更新，SAC 和 TD3 可以从经验回放中抽取旧数据。仅乘一个动作概率比，不能自动消除任意旧轨迹的状态分布偏差。

### 3.6 承接脉络

```
REINFORCE (G_t, 无 critic, 无偏高方差)
   └─ + baseline b(s_t)  → 保留期望，可降低方差
        └─ b = V_φ(s_t) 参数化  → Actor-Critic
             └─ + GAE(λ) 估 A  → PPO 的一种常用实现
                  └─ + ratio clipping + 多 epoch  → PPO
```

## 4. 数学原理

### 4.1 策略梯度定理

$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[G_0]$，由 [[REINFORCE]]：

$$
\nabla_\theta J(\theta)=\mathbb E\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\right]
$$

环境转移 $P$ 与初始状态分布不含 $\theta$ 时，只需对动作概率求导。$G_t$ 从第 $t$ 步重新计折扣，乘 $\gamma^t$ 才对应从起点定义的 $G_0$。

### 4.2 引入 critic：advantage 形式

由 [[baseline]]，减 $V^\pi(s_t)$ 无偏：

$$
\nabla_\theta J(\theta)=\mathbb E\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,(G_t-V^\pi(s_t))\right]=\mathbb E\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta\,A^\pi\right]
$$

（$\mathbb E[G_t\mid s,a]=Q^\pi$，故 $G_t-V^\pi$ 是 $A^\pi$ 的无偏 MC 估计。）把 $V^\pi$ 换成在线学的 $V_\phi$、$G_t-V_\phi$ 换成更稳的 $\hat A_t$：

$$
\boxed{\nabla_\theta J(\theta)\approx \mathbb E\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta\,\hat A_t\right]}
$$

### 4.3 双时间尺度收敛

在双时间尺度的分析中，critic 快速跟踪当前策略的价值，actor 缓慢改变策略。例如让 actor 步长与 critic 步长的比值趋向零。实际增加 critic 更新频率或调整学习率时，要观察价值误差和策略漂移。固定学习率的深度网络不能仅靠这条比例保证收敛。

### 4.4 完整更新步骤

对长度为 $T$ 的 rollout，以下按采样步等权写常用的局部更新。若直接估计 §4.1 从起点折扣的梯度，actor 各项另乘 $\gamma^t$。

1. 用 critic 算 $\hat A_t$（GAE 倒推）；
2. actor loss：$\mathcal L_{\text{actor}}=-\frac1T\sum_t \log\pi_\theta(a_t\mid s_t)\,\hat A_t$（负号：梯度下降实现梯度上升）；
3. critic loss：$\mathcal L_{\text{critic}}=\frac1T\sum_t(V_\phi(s_t)-y_t)^2$，$y_t$ detach；
4. 总 loss：$\mathcal L=\mathcal L_{\text{actor}}+c_v\mathcal L_{\text{critic}}-c_e H(\pi_\theta)$（最后一项 [[entropy bonus]] 鼓励探索）；
5. 反向 + 优化器一步。

actor 使用停止梯度的 $\hat A_t$，否则对 $\log\pi_\theta\,\hat A_t$ 求导时还会多出 $\log\pi_\theta\,\nabla\hat A_t$。共享骨干时尤其要检查这条路径。

## 5. 代码示例（关键片段）

先算一步。奖励 1，当前估值 2，后继估值 3，$\gamma=0.9$。允许自举时目标是 $1+0.9\times3=3.7$，优势为 $1.7$。若真正终止，目标是 1，优势变成 $-1$。正奖励也可能低于预期。

以下用 PyTorch 在 CPU 上验证两步 A2C 的损失与梯度，不训练模型。取 $\lambda=1$，第二步后外部截断。`next_v` 使用重置前的最后观测，对照真正终止的情形。

```python
import torch
from torch.distributions import Categorical

v = torch.tensor([1., 1.5], requires_grad=True)
next_v = torch.tensor([1.5, 2.])
r = torch.tensor([1., 1.])
gamma, lam = 0.9, 1.0

@torch.no_grad()
def estimate(term, trunc):
    delta = r + gamma * (~term) * next_v - v
    adv = torch.zeros_like(r)
    carry = 0.
    for t in reversed(range(len(r))):
        # 真终止、外部截断均不跨回合，片段末尾的 carry 初始为零
        carry = delta[t] + gamma * lam * (~(term[t] | trunc[t])) * carry
        adv[t] = carry
    return adv, v + adv

none = torch.tensor([False, False])
end = torch.tensor([False, True])
adv, target = estimate(none, end)
torch.testing.assert_close(adv[0], torch.tensor(2.52))
torch.testing.assert_close(estimate(end, none)[0][0], torch.tensor(0.9))

logits = torch.tensor([(0., 0.), (0., 1.)], requires_grad=True)
dist = Categorical(logits=logits)
actions = torch.tensor([0, 1])  # 记录的采样动作
actor_loss = -(dist.log_prob(actions) * adv).mean()
critic_loss = (v - target).square().mean()
loss = actor_loss + 0.5 * critic_loss - 0.01 * dist.entropy().mean()
loss.backward()
assert not target.requires_grad and not adv.requires_grad
assert logits.grad[0, 0] < 0 and v.grad[0] < 0
```

> [!tip] 切换到 PPO
> 保留采样时的 logprob，以当前策略对相同动作重新计算 logprob，再构造概率比和 [[PPO clipped objective]]。KL 早停可另行启用。

## 6. 与其他知识点的关系

- **上游**: [[REINFORCE]]（A-C 是它的减方差升级）、[[baseline]]（critic=参数化 baseline）、[[advantage function]]（$A=Q-V$ 是 actor 权重）、[[policy与value function]]、[[return与reward]]。
- **下游**: [[value network]]（critic 实现）、[[advantage estimation]]/[[GAE]]（如何估 $\hat A$）、[[PPO clipped objective]]、[[entropy bonus]]、RLHF-PPO。
- **对比**:
  - **A-C vs REINFORCE**：自举可以提前更新，完整回报则避免未来估值误差。
  - **A-C vs DQN**：前者显式学 $\pi_\theta$；后者学 $Q$ 隐式派生 $\pi=\arg\max_a Q$（无 actor）。
  - **critic $V_\phi$ vs reward model**：前者估未来累积 $V^\pi$（在线学、作 baseline）；后者给即时 reward $r$（预训练后冻结）。RLHF 里常是两个独立网络。

## 7. 常见误区与易错点

1. **掩码合并**。真正终止不自举，外部截断保留最后观测的估值，两者都切断跨回合递推。若环境自动重置，要先取到上一回合最后的观测。
2. **把标准化的优势加回基线**。这会改变 critic 目标的单位。先算价值目标，再选择是否只为 actor 标准化有效样本。
3. **把梯度裁剪和 PPO clip 混用**。前者在反向后限制梯度范数，后者改变代理目标的特定分支。
4. **误用旧数据**。检查采样版本、动作概率和处理分布偏移的方法。多轮更新不能重复使用脱离计算图的旧 logprob 充当当前策略的输出。
5. **符号相反**。最小化损失时策略项取负，价值误差项取正，鼓励探索的熵项取负。

## 8. 延伸细节

### 8.1 A2C / A3C / PPO 演进

- **A2C** 让多个环境副本各采一段，在同一轮汇合后更新。它们是独立采样器。§5 两步奖励各为 1，初值为 1，末端估值为 2。外部截断时优势 $1+0.9+0.9^2\times2-1=2.52$，真正终止时 $1+0.9-1=0.9$。中间估值在 $\lambda=1$ 时抵消。
- **[A3C](https://arxiv.org/abs/1602.01783)** 允许各采样进程异步提交更新。其他进程可能在这段时间改变全局策略，要区分同步方式与样本新旧。
- **PPO** 关注同一批样本如何重复使用。采样时存下动作概率，更新时对照旧快照，按优势符号判断裁剪是否生效。

### 8.2 LLM-RL（RLHF）的 Actor-Critic 映射

| A-C 概念 | LLM-RL 对应 |
|---|---|
| actor $\pi_\theta(a\mid s)$ | 待微调 LLM $\pi_\theta(\text{token}\mid\text{prompt+已生成})$ |
| critic $V_\phi(s)$ | 预测从当前前缀继续生成的回报，可用独立模型或共享骨干上的价值头 |
| reward $r$ | 例子是末尾一次任务分，另可有逐 token 的 KL 代价 |
| $\hat A_t$ | 在有效回答位置上倒推 [[GAE]]，遇到任务终点停止自举 |
| KL 约束 | 限制 $\pi_\theta$ 不偏离参考 $\pi_{\text{ref}}$（[[KL penalty与KL control]]） |

独立价值模型增加显存和计算，可评估参数共享、[[offloading (CPU-NVMe)]] 或用组内相对回报构造无独立 critic 的策略更新。

### 8.3 连续动作与 off-policy 变体

连续动作的最优选择通常无法靠枚举得到。DDPG 用确定性 actor $\mu(s)$ 直接给出动作，critic 学 $Q(s,a)$，actor 沿能提高 $Q(s,\mu(s))$ 的方向更新。TD3 和 SAC 都能从经验回放中抽取转移，适用于希望复用昂贵交互数据的场景。

**[TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html)** 为降低确定性策略利用估值误差的风险，采用三个配合使用的办法。

1. **目标动作平滑**。先给目标 actor 的输出加截断的小噪声，再投影回动作合法范围，得到 $a'$。这能减少对局部尖峰的依赖。
2. **双 Q 取小**。两个独立 critic 都回归 $y=r+\gamma(1-d)\min_{i=1,2}Q'_i(s',a')$，$d$ 表示真正终止，撇号表示目标网络。若两个估计分别是 5 和 8，取 5 作自举，仍可能低估。
3. **延迟策略更新**。critic 更新若干次再更新一次 actor 和目标网络，给估值留出调整时间。通常用第一个 critic 计算 actor 的目标。

目标网络先完整复制在线网络。随后按 $\phi'\leftarrow(1-\tau)\phi'+\tau\phi$ 软更新，$0<\tau\le1$ 控制跟随速度。例如旧参数 2、在线参数 4、$\tau=0.05$，更新后为 2.1。目标 actor 也可同样更新。

**[SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)** 学随机策略，最大化

$$
J(\pi)=\mathbb E_\pi\!\left[\sum_t\gamma^t(r_{t+1}+\alpha H(\pi(\cdot\mid s_t)))\right].
$$

$H$ 是熵，温度 $\alpha$ 越大越重视探索。因为 $H=\mathbb E[-\log\pi]$，常用双 Q 版本从当前策略抽 $a'$，把 TD3 自举项里的最小 Q 换成 $\min_i Q'_i(s',a')-\alpha\log\pi(a'\mid s')$。回放提供环境转移，下一动作由当前策略重新抽取。SAC 也可软更新目标 critic。

**怎么选**。交互预算紧且想保留随机探索，可先评估 SAC。希望直接输出确定性控制量，可评估 TD3。若能并行采集新轨迹，也可用 PPO。先核实动作边界，若用 `tanh` 压缩连续动作，算 logprob 要计入变量变换。分布式采样时，IMPALA 的 V-trace 和 ACER 等另有处理行为策略差异的办法。

### 8.4 advantage 准度自检

固定同一条轨迹，比较 $\lambda=0$ 的一步误差与 $\lambda=1$ 的整段优势。若两者符号相反，先查终止标记、奖励时间索引、价值预测及采样版本。再结合 [[KL explosion]]、[[policy collapse]] 等现象检查更新幅度，单靠调 $\lambda$ 无法保证收敛。

---
相关: [[REINFORCE]]、[[baseline]]、[[advantage estimation]]、[[value network]]、[[GAE]]、[[PPO clipped objective]]、[[entropy bonus]]、[[KL penalty与KL control]]
