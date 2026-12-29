# policy与value function

> **所属章节**: [[整体目录#6.1 决策过程与价值估计|决策过程与价值估计]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

## 1. 一句话定义

**策略（policy）** $\pi$ 是智能体在状态 $s$ 下选动作 $a$ 的规则——确定性 $\pi(s)=a$ 或随机性 $\pi(a\mid s)$，是最终执行的决策规则。**价值函数（value function）** 是在策略 $\pi$ 下从某状态（或状态-动作）出发的**期望累积折扣回报**：$V^\pi(s)$（状态价值）与 $Q^\pi(s,a)$（动作价值），评估"这个状态/动作有多好"。策略是"做什么"，价值是"这么做能拿多少"。

> [!note] 主角与辅助
> 策略梯度方法（[[REINFORCE]]/[[PPO clipped objective]]）里 $\pi_\theta$ 是被梯度直接优化的主角，$V_\phi$ 是减方差的辅助 critic。基于价值方法（DQN）可不训练独立的策略网络，学 $Q$ 后用 $\pi(s)=\arg\max_a Q(s,a)$ 隐式派生。[[Actor-Critic]] 两者都学。

## 2. 为什么需要它

[[MDP]] 定义了环境 $(S,A,P,R,\gamma)$，但没说智能体怎么决策。要"求解"一个 MDP，需要两个量：策略 $\pi$（智能体的行为，部署时只需它）和价值 $V^\pi/Q^\pi$（改进策略的信号）。二者形成"评估→改进"循环（policy iteration）：估当前 $\pi$ 价值 → 贪心改进 → 再估，直到收敛到 $\pi^*$。深度 RL 把这循环做在线：神经网络同时逼近 $\pi$ 与 $V/Q$，用采样数据增量更新。

策略的**参数化**是关键创新：$\pi_\theta(a\mid s)$ 可用梯度上升优化，这是 [[REINFORCE]] 的起点，也是 LLM-RL 的本质——LLM 本身就是策略网络 $\pi_\theta(\text{token}\mid\text{prompt})$。

## 3. 核心概念

### 3.1 策略的两种形式

| 形式 | 表达 | 典型场景 |
|---|---|---|
| 确定性 | $a=\pi(s)$ | DQN 派生、连续控制 DDPG/TD3 |
| 随机性 | $\pi(a\mid s)$，$\sum_a\pi=1$ | 离散分类、策略梯度、探索 |

[[REINFORCE]] 用 $\nabla_\theta\log\pi$，需要对抽到的动作有可求导的对数概率。确定性策略梯度（DPG）则通过 $Q(s,a)$ 对动作求导，再沿确定性 actor 反传。

### 3.2 参数化

- 离散：$\pi_\theta(a\mid s)=\mathrm{softmax}(\mathrm{NN}_\theta(s))_a$。
- 连续（高斯）：$\pi_\theta(a\mid s)=\mathcal{N}(\mu_\theta(s),\sigma^2)$。
- LLM：$\pi_\theta(\text{token}\mid\text{context})$ 就是下一个 token 分布。

**探索与利用**。确定性地选最大 Q 容易反复错过早期低估的动作。随机探索也有代价，执行中可能放弃已知的高回报动作。

- **ε-greedy** 以 $1-\epsilon$ 选贪心动作，余下 $\epsilon$ 在全部动作中均匀抽取。四个动作、唯一最优、$\epsilon=0.2$ 时，最优动作的总概率为 $0.8+0.2/4=0.85$，其余各为 0.05。若只在非最优动作里抽取，结果会变。
- **Boltzmann 采样** 给动作分数 $z_a$ 除以温度 $T>0$ 再做 softmax。分数可取 Q 或网络 logits。计算时先减最大分数，分子分母抵消同一个因子，可避免指数溢出。提高温度通常让采样更分散。
- **[[entropy bonus]]** 在训练目标中鼓励高熵。换温度直接改变采样分布，换熵系数改变梯度。对语言模型还要核对 [[采样策略]] 与训练时使用的概率是否一致。

### 3.3 三大价值函数

| 函数 | 定义 | 含义 |
|---|---|---|
| $V^\pi(s)$ | $\mathbb{E}_\pi[G_t\mid s_t=s]$ | 在 $s$ 按 $\pi$ 走的期望回报 |
| $Q^\pi(s,a)$ | $\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]$ | 在 $s$ 先做 $a$ 后按 $\pi$ 走的期望回报 |
| $A^\pi(s,a)$ | $Q^\pi(s,a)-V^\pi(s)$ | 优势：这步比平均好多少 |

关系：$V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$。

**两张表不能互换**。某状态的 Q 表为 $(4,1)$，策略表为 $(0.9,0.1)$。价值为 $0.9\times4+0.1\times1=3.7$，优势为 $(0.3,-2.7)$。仅策略表要求非负且和为 1。改变策略后，第一步概率和后续动作的选择都可能改变。

### 3.4 贝尔曼方程（价值的递推）

$$V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')]$$

$$Q^\pi(s,a)=\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')]$$

$V^\pi$ 是不动点。TD 学习用 $r+\gamma V(s')$ 作为 $V(s)$ 的带噪目标去回归。

### 3.5 on-policy vs off-policy

先标出产生样本的**行为策略** $\mu$ 和希望评估或改进的**目标策略** $\pi$。同一条转移可以支持两种更新。

- **On-policy** 按目标策略采样。SARSA 用同一套探索规则抽到的下一动作，[[REINFORCE]] 用当前策略产生的完整回合。
- **Off-policy** 允许两者不同。Q-Learning 用带探索的动作采样，目标里取下一状态的最大 Q。即使没有回放池也属于这类更新。见 [[从MC与TD到Q-Learning和SARSA]]。

**用一组数验证分布差异**。固定一个状态，两个动作得分为 1、3。行为策略 $(0.8,0.2)$ 的平均分为 1.4，目标策略 $(0.5,0.5)$ 的平均分为 2。将每个已采动作乘以 $\pi(a\mid s)/\mu(a\mid s)$，期望变成

$$
0.8\times\frac{0.5}{0.8}\times1+0.2\times\frac{0.5}{0.2}\times3=2.
$$

若 $\mu$ 从不选第二个动作，样本无法支持上述换算。只在给定状态修正动作概率，也不能自动修正状态访问分布。Q-Learning 直接更新采到的状态动作对，使用贪心自举，无需照搬这里的比值。

[[PPO clipped objective]] 通常按近期策略快照采样，一批内有限次复用，分母保持固定。异步训练还需区分采样、训练锚点和参考策略的概率，见 [[rollout train reference logprob一致性]]。

## 4. 数学原理

### 4.1 策略梯度定理

$$\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\right]$$

这里优化从起点计算的折扣回报，外层 $\gamma^t$ 把本步回报折回起点。若 $\gamma=1$ 可省略。证明要点：轨迹概率求导时只有 $\pi_\theta$ 含 $\theta$，$\nabla P/P=\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)$。这是"对数策略导数×回报"的来源。

### 4.2 价值作 baseline 减方差

$$\nabla_\theta J=\mathbb{E}\left[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,A^{\pi_\theta}(s_t,a_t)\right]$$

把 $G_t$ 换成优势 $A^{\pi_\theta}=Q-V$，合适的基线通常有助于降低梯度方差——这就是 [[Actor-Critic]] 的形态。

### 4.3 贝尔曼最优的压缩性

有限状态动作、有界奖励且 $\gamma<1$ 时，算子 $TV(s)=\max_a\sum_{s'}P(s'\mid s,a)[R+\gamma V(s')]$ 是 $\gamma$-压缩：$\|TV_1-TV_2\|_\infty\le\gamma\|V_1-V_2\|_\infty$，因为同一动作下的转移概率和为 1，期望差至多为原差的最大值，取动作最大值也不会放大这个上界，乘折扣后严格缩小。因此值迭代收敛。

## 5. 代码示例

Python 3、PyTorch 2.8，CPU 已验证单样本批次的输出形状。策略头输出动作分布，价值头每个观测只给一个标量。

```python
import torch
from torch import nn

# 离散动作的 Actor-Critic 共享主干
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_act):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim,64), nn.Tanh(),
                                   nn.Linear(64,64), nn.Tanh())
        self.actor = nn.Linear(64, n_act)   # 策略 logits
        self.critic = nn.Linear(64, 1)     # V(s)
    def policy(self, s):
        return torch.distributions.Categorical(logits=self.actor(self.trunk(s)))
    def value(self, s):
        return self.critic(self.trunk(s)).squeeze(-1)

net = ActorCritic(4, 2)
x = torch.zeros(1, 4)
assert net.policy(x).probs.shape == (1, 2) and net.value(x).shape == (1,)
```

## 6. 与其他知识点的关系

- **上游**: [[MDP]]、[[return与reward]]（价值=期望回报）、概率论。
- **下游**: [[REINFORCE]]、[[baseline]]、[[advantage function]]、[[Actor-Critic]]、[[PPO clipped objective]]、RLHF。
- **对比**: policy-based（显式学 $\pi$）vs value-based（学 $Q$ 隐式派生 $\pi$）；on-policy vs off-policy；确定性 vs 随机性策略。

## 7. 常见误区

1. 把 $V^\pi$ 当成"状态本身的价值"——它依赖策略 $\pi$，换策略就变。
2. 确定性策略直接用策略梯度——$\nabla\log\pi$ 无定义，要用随机性策略或 DPG。
3. 混淆 $V^*$（最优上限）与 $V^\pi$（当前策略的，训练中随训练变化）。
4. 直接复用未经处理的旧样本可能引入偏差，要结合更新目标判断是否需要重要性采样或其他修正。
5. 策略网络输出不归一化——连续要输出分布参数，离散要 softmax。
6. Actor-Critic 里 critic 落后 actor 太多 → 梯度方向错。
7. 任意连续动作上的最大 Q 通常难求，但具有特殊结构时可能有解析解。
8. LLM-RL 里忘了 $\pi_\theta$ 就是 LLM，导致把 RL 目标和 SFT 损失混着写。

## 8. 延伸

- **MC vs TD**：MC 用完整轨迹 $G_t$ 作目标，无偏高方差；TD(0) 用 $r+\gamma V(s')$，有偏低方差可在线；TD(λ)/GAE 是插值（见 [[GAE]]）。
- **策略熵与探索**：随机性策略的熵衡量探索度，[[PPO clipped objective]] 可加 $+\beta H$ 鼓励探索。
- **LLM 作为策略**：$\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t})$，策略梯度对 $\theta$ 求导等于对序列对数概率求导——与语言建模交叉熵梯度同构，是 RLHF 能套 PPO 的数学原因。

---
相关: [[整体目录#6.1 决策过程与价值估计|RL基本概念]]、[[MDP]]、[[return与reward]]
