# advantage estimation

> **所属章节**: [[整体目录#14. Actor-Critic|Actor-Critic]]
> **所属模块**: [[整体目录#四、强化学习基础|04-强化学习基础]]

## 1. 一句话定义

**advantage estimation（优势估计）** 用采样数据估计 [[advantage function]] 给出的动作相对价值 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$，作为 [[Actor-Critic]] 的策略更新权重。

## 2. 为什么需要它

完整回合能给出一个实际回报 $G_t$，但后续环境和动作的随机性都会改变这个数。越早用 critic $V_\phi$ 补全未来，越快得到估计，也可能引入越多估值误差。要根据数据边界、价值预测质量和采样成本选估计方法。

## 3. 核心估计法对比
> [!note] 解答：这些都是什么的缩写？什么意思
> **MC（Monte Carlo，蒙特卡洛）** 用完整回合的实际回报 $G_t$ 估动作价值。可再减去 critic 的当前估值。
> **TD（Temporal Difference，时序差分）** 中 TD(0) 的 0 对应 TD($\lambda$) 的 $\lambda=0$。它用一步实际奖励，加上未终止时的折扣后继估值，再减当前估值。
> **n-step（多步）** 用前 $n$ 步真实奖励，之后若还未终止则用估值收尾。只走一步得到 TD(0)，一直走到真实终点则得到 MC。
> **GAE（Generalized Advantage Estimation，广义优势估计，[Schulman 等](https://arxiv.org/abs/1506.02438)）** 以不同权重组合多步优势，$\lambda$ 控制远处 TD 误差的贡献。
> 另注：表中 $\hat A$ 是"advantage 的**估计量**"（hat 表示 estimate）；$\delta_t$ 是 TD 误差；$G_t$ 是从 $t$ 起的实际累积 return；$V_\phi$ 是参数为 $\phi$ 的 critic 网络。

| 方法 | 公式 | 偏差 | 方差 | 用途 |
|---|---|---|---|---|
| MC | $\hat A_t=G_t-V_\phi(s_t)$ | 受当前基线误差影响 | 常较高 | REINFORCE+baseline |
| TD(0) | $\hat A_t=\delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$ | 依赖当前与后继估值 | 常较低 | 一步更新 |
| n-step | $\sum_{k=0}^{n-1}\gamma^k r_{t+k+1}+\gamma^n V_\phi(s_{t+n})-V_\phi(s_t)$ | 依赖自举估值 | 随任务变化 | 多步 A2C |
| **GAE(λ)** | $\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$ | 可调 | 可调 | PPO 常用 |

表中假设按策略采样，真实终点的后继价值取零，$n$ 不超过片段剩余步数。$\mathbb E[G_t\mid s,a]=Q^\pi(s,a)$，所以减去固定估值 $V_\phi(s)$ 后，均值与真实优势还相差 $V^\pi(s)-V_\phi(s)$。该差只依赖状态，未必使策略梯度有偏，见 [[baseline]]。TD 自举的后继误差则可能跟动作有关。

### critic target 与 advantage 的关系

- critic target：$V_\phi$ 回归的 $y_t$，常取 $G_t$（MC）/ $r+\gamma V_\phi(s')$（TD）/ GAE-based return $V_\phi(s_t)+\hat A_t$。
- advantage：给 actor 的权重 $\hat A_t$。
- 先用固定的采样期价值加上原始优势得到回归目标，再选择是否为 actor 归一化优势。

### advantage 归一化

只统计有效样本，排除 padding。例如用 `(A-A.mean())/(A.std(unbiased=False)+1e-8)` 控制尺度。单样本或全组等值时中心化会抹掉更新信号。见 [[variance reduction]]。

### LLM-RL 的特殊处理

若只有序列末尾给任务分 $r_T$，真正结束时最后误差为 $r_T-V(s_{T-1})$。若还有逐 token 的 KL 代价，中间奖励也要计入。因长度上限而提前停止时，先判断该上限是否属于任务终点，再决定是否自举。

## 4. 数学原理

### 4.1 $\delta_t$ 是 $A^\pi$ 的无偏估计（$V_\phi=V^\pi$ 时）

$$
\mathbb E[\delta_t\mid s_t,a_t]=R(s_t,a_t)+\gamma\mathbb E[V^\pi(s_{t+1})]-V^\pi(s_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)
$$

（用 [[policy与value function]] 的 $Q^\pi=R+\gamma\mathbb E[V^\pi]$）。故 TD 误差理论无偏，偏差全来自 $V_\phi\ne V^\pi$。

### 4.2 GAE 的等价形式

$$
\hat A_t^{GAE(\lambda)}=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\hat A_t^{(n)}
$$

右侧无穷加权式适用于 $0\le\lambda<1$ 且级数收敛。有限片段剩余 $n$ 步时，前 $n-1$ 项沿用对应权重，最后一项取剩余权重 $\lambda^{n-1}$。这是把所有更长的回报归到边界得到的结果，见 [[GAE]]。

### 4.3 偏差-方差的 λ 调节

$\lambda=0$ 取一步 TD，$\lambda=1$ 取整段回报减当前估值。只有片段走到真正终点，后者才等于完整 MC 优势。增大 $\lambda$ 通常降低对中途估值的依赖，偏差与方差未必单调变化。

## 5. 代码示例

Python 3 标准库，已在 CPU 复算与 [[Actor-Critic]] 一致的两步回报。这里直接按奖励求和，便于和倒序递推交叉检查。

```python
from math import isclose

def n_step(rewards, first_value, final_value, terminated, gamma=0.9):
    total = sum(gamma**k * r for k, r in enumerate(rewards))
    if not terminated:
        total += gamma**len(rewards) * final_value
    return total - first_value

assert isclose(n_step([1, 1], 1, 2, False), 2.52)
assert isclose(n_step([1, 1], 1, 2, True), 0.9)
```

> [!tip] 选择经验
> 短回合可直接估 MC。需要在线反馈时考虑一步或多步 TD。已有 critic 且希望复用一段轨迹时可试 GAE。

## 6. 与其他知识点的关系

- **上游**: [[REINFORCE]]（完整回报估计）、[[advantage function]]（要估的目标）、[[value network]]（critic 提供减项）、[[return与reward]]（$G_t$）、[[baseline]]（$G-V$）。
- **下游**: [[Actor-Critic]]、[[PPO clipped objective]]（GAE 是 PPO 标配）、[[GAE]]（主力方法专篇）、[[variance reduction]]。
- **对比**:
  - **advantage estimation vs advantage function**：前者是估计方法，后者是定义量。
  - **critic target vs advantage**：target 回归 $V$，advantage 给 actor；同轨迹同时算两份。
  - **advantage 归一化 vs reward 归一化**：前者控梯度权重，后者控 reward 尺度。

## 7. 常见误区与易错点

1. **优势未停止求导**。actor 损失会经 critic 多出一条梯度路径。
2. **GAE 递推方向错**：必须从后往前（$A_t$ 依赖 $A_{t+1}$），正推漏项。
3. **critic target 用 advantage 不加 $V$**：`target = A` 丢 baseline，critic 学偏；用 `target = V + A` 或 `G_t`。
4. **λ=0 直接用 TD**：critic 未收敛时偏差大；先用大 λ 过渡。
5. **误读 $\gamma=0$**。此时只剩 $r_{t+1}-V_\phi(s_t)$。即时奖励为零也未必让优势为零。
6. **不看掩码便归一化**。应排除无效位置，检查组内是否有变化。
7. **不查采样版本便复用旧优势**。若出现 [[KL explosion]] 或 [[policy collapse]]，同时核对行为策略、估值版本和更新幅度。
8. **让回归目标随预测值一起求导**。用固定的旧估值加上原始优势构造目标，半梯度更新时停止对目标求导。
9. **折扣与任务不匹配**。有限回合可以取 $\gamma=1$，持续任务要确认回报可定义，如采用折扣回报或另定义平均奖励。

## 8. 延伸细节

### 8.1 GAE 物理直觉

GAE 把"未来每步的 TD 误差"按 $\gamma\lambda$ 衰减累加——远处 $\delta$ 权重小（critic 已含其期望，信它即可），近处 $\delta$ 权重大（信实际）。$\lambda$ 控制"信 critic 多远"。

### 8.2 V-trace（IMPALA）

IMPALA 使用 V-trace，通过截断的重要性权重修正行为策略与目标策略的差异。它另外处理了样本分布偏移，不能只靠改 GAE 的 $\lambda$ 实现。

### 8.3 与 reward normalization 协同

奖励缩放会影响价值回归目标的单位，优势归一化只用于策略权重。二者的统计范围和更新时机应分别记录。

---
相关: [[Actor-Critic]]、[[GAE]]、[[value network]]、[[advantage function]]、[[baseline]]、[[variance reduction]]、[[PPO clipped objective]]
