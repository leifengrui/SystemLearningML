# 从MC与TD到Q-Learning和SARSA

> **所属章节**: [[整体目录#6.1 决策过程与价值估计|决策过程与价值估计]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

**看更新目标里最后一项，先判断有没有用自己的估计，再判断下一动作由谁选。** 已知完整转移表时可以像 [[贝尔曼方程与网格世界]] 那样枚举所有落点。只拿到交互样本时，用采到的转移近似那层期望。

## 1. 预测与控制是两个问题

**预测**在策略固定时估计 $V^\pi$ 或 $Q^\pi$。**控制**还要根据估值改进策略。下文每步记录 $(s_t,a_t,r_{t+1},s_{t+1})$，学习率 $\alpha$ 控制新目标 $y$ 占多大权重。以状态价值为例，

$$
V(s_t)\leftarrow (1-\alpha)V(s_t)+\alpha y
=V(s_t)+\alpha[y-V(s_t)].
$$

方括号表示目标和当前估计的差。更新动作价值时，同样的式子只作用于表中被访问的 $Q(s_t,a_t)$。

## 2. MC 和 TD 何时可以更新

| 方法 | 目标 $y$ | 何时有目标 |
|---|---|---|
| MC，蒙特卡洛 | $G_t$ | 回合自然结束 |
| TD(0)，一步时序差分 | $r_{t+1}+\gamma V(s_{t+1})$ | 走完一步 |
| n-step TD | 前 n 步折扣奖励加 $\gamma^n V(s_{t+n})$ | 走满 n 步或提前终止 |

**MC 的首次访问**。假设同一回合两次访问同一个状态动作对，奖励依次为 2、1，随后终止。$\gamma=0.9$ 时两次回报是 2.9 和 1。首次访问只用 2.9，每次访问则两次都用。倒序算回报时最先遇到的是最后一次访问。若要按首次访问取样，先记住正向首次出现的位置。

固定策略下，完整回报的条件期望就是对应的价值。每对第 $k$ 次用于更新时取 $\alpha=1/k$，上面的加权平均正好得到样本均值。做 MC 控制时，每轮还可根据 Q 表更新带探索的策略，数据来源将随之变化。

**TD 的自举**。设 $V(s_t)=2$，奖励 1，下一状态估值 3，$\gamma=0.9,\alpha=0.1$。未终止时目标为 3.7，误差 $\delta_t=1.7$，更新到 2.17。若任务真正终止，未来价值清零，更新到 1.9。若只是采集时间到，仍用重置前的后继估值，见 [[GAE]]。

**多步和资格迹**。把 $G_t=r_{t+1}+\gamma G_{t+1}$ 展开 n 次，再用估值替代尾部，就得到 n 步目标。若还剩 N 步自然终止，TD($\lambda$) 给前 $N-1$ 个目标权重 $(1-\lambda)\lambda^{n-1}$，把剩余 $\lambda^{N-1}$ 给完整回报。也可用累积资格迹记录近期访问，把本步误差分给过去的状态。

$$
e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbf{1}[s=s_t],\qquad
V(s)\leftarrow V(s)+\alpha\,\delta_t e_t(s).
$$

每回合清零。经典前向加权与后向资格迹在回合内固定价值估计、回合末统一更新时对应。在线逐步修改估计时，不能直接假设两者数值一致。

## 3. 同一条转移，两个控制目标

假设下一状态的两个动作估值为 4 和 1，本次探索选到后者，奖励为 0，$\gamma=0.9$。

| 算法 | 非终止时的目标 | 代入 | 行为策略与目标 |
|---|---|---:|---|
| Q-Learning | $r_{t+1}+\gamma\max_b Q(s_{t+1},b)$ | 3.6 | 可以探索，更新时假定下步贪心 |
| SARSA | $r_{t+1}+\gamma Q(s_{t+1},a_{t+1})$ | 0.9 | 下一动作按同一套行为规则抽取 |
| Expected SARSA | $r_{t+1}+\gamma\sum_b\pi(b\mid s_{t+1})Q(s_{t+1},b)$ | 3.33 | 假设目标策略以 0.9、0.1 选择两个动作 |

SARSA 名称中的五个字母依次对应状态、动作、奖励、下一状态、下一动作。若回合继续，**更新时抽到的下一动作要接着执行**。沿悬崖边走虽然近，但只要持续随机探索就有掉下去的风险。SARSA 会在目标中体现这种风险。两者都依赖足够的访问覆盖，不能凭算法名称判断谁先收敛。

## 4. 逐条记录核算 Q 表

下面只用 Python 3 标准库，CPU 已核对单步目标、终止、自举和首次访问。输入是已采到的离散动作，假设所有后继动作均合法。完整环境实验见 [[强化学习CPU实验]]。

```python
def first_visit(trajectory, gamma=0.9):
    first, out = {}, {}
    for t, (s, a, _) in enumerate(trajectory):
        first.setdefault((s, a), t)
    g = 0.0
    for t in reversed(range(len(trajectory))):
        s, a, reward = trajectory[t]
        g = reward + gamma * g
        if t == first[s, a]:
            out[s, a] = g
    return out

def update(q, s, a, reward, nxt, terminated, method,
           next_action=None, alpha=0.1, gamma=0.9):
    target = reward
    if not terminated:
        if method == "q_learning":
            target += gamma * max(q[nxt])
        elif method == "sarsa" and next_action is not None:
            target += gamma * q[nxt][next_action]
        else:
            raise ValueError("请指定算法，SARSA 需要下一动作")
    q[s][a] += alpha * (target - q[s][a])
    return target

assert first_visit([("S", 0, 2), ("S", 0, 1)])["S", 0] == 2.9
q = {"S": [0., 0.], "D": [4., 1.]}
assert update(q, "S", 0, 0., "D", False, "q_learning") == 3.6
assert update(q, "S", 1, 0., "D", False, "sarsa", next_action=1) == 0.9
assert update(q, "S", 0, 1., None, True, "q_learning") == 1.0
```

## 5. 表格法没有进展时先查什么

1. **奖励总是零**。用一条已知能到达目标的动作序列直接检查奖励与终止标记，再看采样时是否走到过这里。
2. **能到终点但起点价值不变**。检查每个状态动作对的访问次数、折扣和学习率。正向逐步更新时，首次到达终点可能只更新了最后一步，前面的状态还需再次访问。
3. **几乎没有重复状态**。连续向量直接作为键，精确命中的机会很小。可按任务尺度分箱，或用 [[value network]] 逼近 Q。
4. **加入回放后表现变化**。缓存应保留终止与截断两种标记。DQN 可复用旧转移，目标网络提供相对稳定的估值。Double DQN 用在线网络选下一动作、用目标网络评估它。普通 SARSA 直接复用旧动作会改变它原来评估的行为策略。

---

相关: [[policy与value function]]、[[贝尔曼方程与网格世界]]、[[REINFORCE]]、[[Actor-Critic]]、[[强化学习CPU实验]]
