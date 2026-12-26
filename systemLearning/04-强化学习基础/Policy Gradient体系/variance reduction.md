# variance reduction

> **所属章节**: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**方差缩减**关注重复采样时梯度估计会波动多少。增加独立样本、减去合适的 [[baseline]] 和使用 [[GAE]] 都可能改善估计，但作用机制不同。

## 2. 为什么需要它

即使固定策略，同一状态也可能采到不同动作和后续轨迹，最终回报可能相差很大。[[REINFORCE]] 用整段实际回报加权，长回合中晚发生的随机事件会一起影响早期动作的梯度。先明确估计量的期望，再比较波动大小，避免把信号整体缩小误当成精度提高。

## 3. 核心概念

### 3.1 方差来源拆解

$\hat g=\frac1N\sum_\tau\sum_t\nabla\log\pi\,c_t$ 的方差来自：

1. **轨迹间方差**：不同轨迹 return 差异大（环境随机 + 策略随机）。
2. **时间间方差**：一条轨迹内不同 $t$ 的 $c_t$ 量级差。
3. **状态相关方差**：状态本身好坏（baseline 可减）。
4. **动作采样方差**：$\pi$ 采样的 $a_t$ 不同。
5. **小批量方差**：batch 太小估不准。

每种方差有对应缩减手段。

### 3.2 方差缩减技术清单

| 技术 | 原理 | 效果 | 代价 |
|---|---|---|---|
| **[[baseline]] $V^\pi(s)$** | 减状态平均回报 | 保留梯度期望，可降方差 | 需估计价值 |
| **[[advantage function]] $A=Q-V$** | 用相对量代绝对 | 同上 | 同上 |
| **[[GAE]] ($\lambda$)** | 组合多步回报 | 调节偏差和方差 | 依赖估值质量 |
| **advantage 归一化** | batch 内标准化 | 控制样本尺度 | 可能改变符号或引入偏差 |
| **reward 归一化/clipping** | 控 reward 尺度 | 防梯度爆炸 | 改 reward 语义（需谨慎） |
| **多环境并行** | 增大独立样本数 $N$ | 均值方差按 $1/N$ 缩小 | 额外采样 |
| **entropy 正则** | 鼓励探索 | 减少过早确定的风险 | 改变优化目标 |
| **ratio clipping（PPO）** | 截平有利越界分支 | 减少继续越界的激励 | 改变代理目标 |
| **状态表征标准化** | 输入归一化 | 降输入方差 | - |
| **梯度裁剪** | 限梯度范数 | 防爆炸 | 截断真梯度 |

### 3.3 偏差-方差权衡

完整的同策略回报可无偏估计动作价值，通常需要等待更久。TD 用后继估值替代未来随机回报，能提前更新，也可能引入偏差。两种方法谁更准确取决于环境噪声和价值估计误差。

### 3.4 baseline 与归一化的叠加

减当前状态的估值是在做控制变量，除以标准差是在改尺度。把奖励统一乘固定正数可保留纯回报目标的最优策略。动态缩放、裁剪或同时保留原权重的熵正则时，需要重新检查目标。

### 3.5 GAE 的核心地位

$$
\hat A_t^{GAE(\lambda)}=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}
$$

$\lambda=0$ 取一步 TD，$\lambda=1$ 取整段回报减估值。外部截断仍需自举。详见 [[GAE]]。

### 3.6 ratio clipping 的方差控制

[[PPO clipped objective]] 对有利方向上越过阈值的单样本停止增加收益，反向偏离仍可产生梯度。实际比率不受硬约束，仍需监控分布漂移。

## 4. 数学原理

### 4.1 蒙特卡洛估计的方差

$\hat g=\frac1N\sum_i X_i$，$X_i$ 独立同分布。$\text{Var}[\hat g]=\text{Var}[X]/N$。降方差三条路：降 $\text{Var}[X]$（baseline/advantage/GAE）、增大 $N$（并行/多采）、减小 $X$ 尺度（归一化）。

### 4.2 baseline 降方差的机制（降的是二阶矩）

$$
\text{Var}[\nabla\log\pi\,(G-b)]=\underbrace{\mathbb{E}[(\nabla\log\pi)^2(G-b)^2]}_{\text{二阶矩}}-\underbrace{\mathbb{E}[\nabla\log\pi(G-b)]^2}_{\text{期望项，baseline 不改}}
$$

固定状态看一个梯度分量，记 $u=\partial_{\theta_j}\log\pi$。期望项不变，对二阶矩求导得到 $2\mathbb E[u^2(b-G)]$。分母为正时最优基线为 $\mathbb E[u^2G]/\mathbb E[u^2]$。只有权重与回报条件不相关等条件满足时，才退化为 $V^\pi$。

### 4.3 GAE 的偏差-方差

增大 $\lambda$ 通常减少对中间估值的依赖，同时纳入更多随机奖励。偏差和方差不保证随 $\lambda$ 单调变化。

### 4.4 归一化的无偏性

若均值与正标准差来自采样前固定的统计量，对优势做仿射变换只会把期望梯度按标准差缩放。同批统计量包含当前样本时，这个前提失效。`detach()` 只影响求导过程，不能消除样本间依赖，留一法推导见 [[baseline]]。

## 5. 代码示例

以下为伪代码，未运行训练。每条记录含状态、动作、奖励、重置前后继状态、终止、外部截断六项。假设价值与缩放后奖励单位一致，单轨迹按时间排序且无 padding。

```python
with torch.no_grad():
    Vs = torch.stack([ac.v(t[0]) for t in buf]); Vn = torch.stack([ac.v(t[3]) for t in buf])
    rs = torch.tensor([t[2] for t in buf], dtype=torch.float32)
    term = torch.tensor([t[4] for t in buf], dtype=torch.bool)
    stop = term | torch.tensor([t[5] for t in buf], dtype=torch.bool)
    rs = rs / (running_std + 1e-8)            # reward 归一化
    deltas = rs + gamma*Vn*(~term) - Vs
    A = torch.zeros_like(deltas); Gt = torch.zeros_like(deltas)
    A[-1] = deltas[-1]; Gt[-1] = deltas[-1] + Vs[-1]
    for t in reversed(range(len(buf)-1)):
        A[t] = deltas[t] + gamma*lam*A[t+1]*(~stop[t])   # GAE
        Gt[t] = A[t] + Vs[t]                                # critic target
A_norm = (A - A.mean())/(A.std(unbiased=False)+1e-8)         # advantage 归一化
states = torch.stack([t[0] for t in buf]); logps = torch.stack([ac.pi(t[0]).log_prob(t[1]) for t in buf])
actor_loss = -(logps * A_norm).mean()
critic_loss = ((ac.v(states) - Gt)**2).mean()
entropy = ac.pi(states).entropy().mean()
loss = actor_loss + 0.5*critic_loss - 0.01*entropy
opt.zero_grad(); loss.backward()
torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)   # 梯度裁剪
opt.step()
```

## 6. 与其他知识点的关系

- **上游**: [[REINFORCE]]（待减方差的原型）、[[baseline]]、[[advantage function]]、[[return与reward]]、概率论（蒙特卡洛方差、bias-variance）。
- **下游**: [[Actor-Critic]]、[[GAE]]、[[advantage estimation]]、[[PPO clipped objective]]、[[reward normalization]]、[[梯度裁剪]]、[[entropy regularization]]。
- **对比**：
  - **方差缩减与偏差**。独立于当前动作的基线可保留梯度期望，自举或同批归一化则要额外检查偏差。
  - **reward 归一化 vs advantage 归一化**：前者控 reward 尺度，后者控梯度权重尺度，互补。
  - **方差缩减与探索**。策略熵描述动作分布，梯度方差描述估计噪声。策略仍可在降低估计噪声时保留探索。
  - **baseline（无偏降方差）vs ratio clipping（用偏差换稳定性）**：两种不同思路。

## 7. 常见误区与易错点

1. **忽略样本相关性**。同一回合的相邻 token、共享均值的一组回答可能相关，要把协方差计入均值的方差。
2. **用一个开关处理所有终点**。外部截断仍可用最后状态自举，但不能把下一个回合的 TD 误差接进来。
3. **忽略奖励的单位**。裁剪或动态缩放可能改变动作排序和策略目标。改动后重新检查 [[reward hacking]] 风险。
4. **混淆梯度与探索**。梯度裁剪控制更新范数，熵正则鼓励探索，二者都不能保证梯度估计的方差下降。

## 8. 延伸细节

**并行采样**。$N$ 条独立同分布轨迹的均值方差按 $1/N$ 缩小，标准差才按 $1/\sqrt N$ 缩小。若样本数从 4 变为 16，在独立假设下，方差变成原先的四分之一，标准差减半。

**LLM-RL**。可用独立 critic 做状态基线，也可以在同一 prompt 的多个回答之间构造相对权重。后者需检查整组同分、组大小与归一化口径。[[KL penalty与KL control]] 管理策略漂移，和降低采样噪声是两个问题。


---
相关: [[整体目录#13. Policy Gradient体系|Policy Gradient体系]]、[[REINFORCE]]、[[baseline]]、[[advantage function]]、[[GAE]]、[[Actor-Critic]]、[[PPO clipped objective]]、[[reward normalization]]、[[梯度裁剪]]、[[entropy regularization]]
