# 强化学习CPU实验

> **所属章节**: [[整体目录#6.1 决策过程与价值估计|决策过程与价值估计]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **运行条件**　Python 3.9、NumPy 2.0.2、Gymnasium 1.0.0、PyTorch 2.8.0、Stable Baselines3 2.5.0。下面四段 Python 在 CPU 独立运行，验证接口、数值和参数更新。短跑结果不代表策略收敛。

把实验穿插在主线里。学完 [[从MC与TD到Q-Learning和SARSA]] 先做实验一，学完 [[GAE]]、[[PPO clipped objective]] 再做实验二和三。LLM 组采样用 [[GRPO组采样与梯度实验]]，无需模型权重。

| 要验证什么 | 最小实验 | 观察什么 |
|---|---|---|
| 表格更新能否传回起点 | [[强化学习CPU实验#实验一 用 Q 表走出冰湖\|FrozenLake]] | 成功率、起点最大 Q |
| 策略参数能否更新 | [[强化学习CPU实验#实验二 手写一次 PPO 更新\|CartPole]] | 首次 ratio、优势、参数变化 |
| 能否独立复评与恢复推理 | [[强化学习CPU实验#实验三 用 Stable Baselines3 对照\|SB3]] | 独立环境的回报、重载前后的动作 |

## 环境准备

下面的 Python 代码块各自独立，直接保存成脚本即可。这些实验用 CPU，不需要窗口。建议在空目录里使用虚拟环境。以下为一组可复核的版本，已有兼容环境可直接使用。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.2 gymnasium==1.0.0 torch==2.8.0 stable-baselines3==2.5.0
```

Gymnasium 给出环境接口，NumPy 适合验证小规模数值，PyTorch 负责自动求导，Stable Baselines3 提供算法实现。需要分布式采样时再考虑 Ray / RLlib。

## Gymnasium 的两个结束标记

一次交互先取 `obs, info = env.reset(seed=7)`，再执行 `next_obs, reward, terminated, truncated, info = env.step(action)`。这里的 `reward` 是执行当前动作后得到的 $r_{t+1}$。

| 情况 | 是否重置环境 | TD 目标中保留下一状态价值 | GAE 是否接到重置后的下一条 |
|---|---|---|---|
| 正常转移 | 否 | 是 | 同一轨迹且下一条在批内时可以 |
| 到达任务终点或真正失败 | 是 | 否 | 否 |
| 外部时间上限截断，任务仍可继续 | 是 | 是，用重置前的最后观测 | 否 |

若有限时长本来就是任务定义的一部分，时间耗尽属于终止，状态中应包含剩余时间。自动重置的向量环境还要核实最后观测在哪个字段。参见 [Gymnasium 的时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

### 空间与环境怎么选

- `Discrete(4)` 允许四个离散值，适合表格索引。`Box` 声明连续向量的范围、形状和类型，`Dict` 可组合图像和向量。
- [FrozenLake-v1](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) 有离散格子和动作。CartPole-v1 的观测是连续四维向量，直接把浮点元组当键几乎无法复用旧经验。可先分箱，或使用下文的神经网络。
- MountainCar 可以练习延迟奖励，Pendulum 可以练习连续动作。Atari、MuJoCo 和 LunarLander 涉及额外依赖，先确认环境已经注册。需要画面时在创建环境时传入 `render_mode="human"`。

## 实验一 用 Q 表走出冰湖

先关掉打滑，隔离环境随机性。探索期遇到多个最大值时随机打破平局，避免全零表把智能体一直推向第一个动作。训练后固定贪心策略，单独评估。

```python
import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
rng = np.random.default_rng(7)
q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma = 0.3, 0.95
for episode in range(1500):
    s, _ = env.reset(seed=episode)
    epsilon = max(0.05, 0.995 ** episode)
    while True:
        if rng.random() < epsilon:
            a = int(rng.integers(q.shape[1]))
        else:
            a = int(rng.choice(np.flatnonzero(q[s] == q[s].max())))
        nxt, reward, term, trunc, _ = env.step(a)
        target = reward + gamma * (not term) * q[nxt].max()
        q[s, a] += alpha * (target - q[s, a])
        s = nxt
        if term or trunc:
            break
env.close()

test = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
wins = 0
for seed in range(2000, 2020):
    s, _ = test.reset(seed=seed)
    while True:
        s, r, term, trunc, _ = test.step(int(q[s].argmax()))
        if term or trunc:
            wins += int(r)
            break
test.close()
print(wins, round(q[0].max(), 4))
assert wins == 20 and np.isclose(q[0].max(), gamma**5, atol=1e-3)
```

这张地图中起点到目标的曼哈顿距离为 6，且存在避开冰洞的六步路线。沿最短路线，第 6 次得到奖励 1，因此起点价值是 $0.95^5$。20 次都走通只说明在这张确定性地图上找到了路线。换成打滑地图后要更换断言，多次独立评估成功率。

## 实验二 手写一次 PPO 更新

采集 128 条转移，**固定采样时的 logprob、优势和价值目标**，用同一批样本更新 4 次。这个小实验只验证采样、GAE、反向传播和更新是否接通。为了便于逐项核算，每次都用整批，省略 minibatch 打乱和 KL 早停。

```python
import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical

torch.set_num_threads(1)
torch.manual_seed(7)
env = gym.make("CartPole-v1", max_episode_steps=16)
actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
critic = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
params = list(actor.parameters()) + list(critic.parameters())
opt = torch.optim.Adam(params, lr=0.003)
obs, _ = env.reset(seed=7)
batch = []
with torch.no_grad():
    for _ in range(128):
        s = torch.tensor(obs, dtype=torch.float32)
        pi = Categorical(logits=actor(s))
        a = pi.sample()
        nxt, r, term, trunc, _ = env.step(a.item())
        vn = critic(torch.tensor(nxt, dtype=torch.float32)).item()
        batch.append((s, a, pi.log_prob(a), r, critic(s).item(), vn, term, trunc))
        obs = env.reset()[0] if term or trunc else nxt
env.close()

states, actions, old, rewards, values, next_v, terms, truncs = zip(*batch)
states, actions, old = map(torch.stack, (states, actions, old))
adv = torch.zeros(len(batch))
tail = 0.0
for t in reversed(range(len(batch))):
    bootstrap = 0.0 if terms[t] else next_v[t]
    delta = rewards[t] + 0.99 * bootstrap - values[t]
    continue_trace = not (terms[t] or truncs[t])
    tail = delta + 0.99 * 0.95 * continue_trace * tail
    adv[t] = tail
returns = adv + torch.tensor(values)
adv = (adv - adv.mean()) / (adv.std(correction=0) + 1e-8)
before = actor[0].weight.detach().clone()
for epoch in range(4):
    pi = Categorical(logits=actor(states))
    ratio = (pi.log_prob(actions) - old).exp()
    assert ratio.shape == adv.shape == (128,)
    if epoch == 0:
        assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)
    gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    value_error = critic(states).squeeze(-1) - returns
    loss = -gain.mean() + 0.5 * value_error.square().mean() - 0.01 * pi.entropy().mean()
    opt.zero_grad()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(params, max_norm=0.5, error_if_nonfinite=True)
    opt.step()
    print(epoch, round(loss.item(), 4), round(norm.item(), 4))
assert not torch.equal(before, actor[0].weight)
print("终止数与外部截断数", sum(terms), sum(truncs))
```

在上述版本和随机种子下，128 条转移有 2 次自然终止和 6 次外部截断。这里要检查的是两条分支和梯度路径，不能把这些次数当作换版本后的硬性指标。

**检查方式**

1. 首轮 ratio 接近 1，前提是采样和重算使用同一权重、相同输入及相同分布。故意把动作顺序打乱一次，观察断言能否发现错位。
2. `values`、`next_v` 来自采样阶段。最后一条若处于回合中，仍可用下一状态价值，递推在批尾停止。每轮都重算优势会改变对照条件。
3. `squeeze(-1)` 保留 batch 维度。把形状为 `[128,1]` 的价值直接减去 `[128]` 的目标，会广播成 `[128,128]`。
4. 范数反映裁剪前的总梯度大小。即使参数变化、loss 有限，也需要多轮采集和独立评估才能判断策略有没有进步。裁剪分支的导数方向可在 [[GRPO组采样与梯度实验]] 中单独验证。

## 实验三 用 Stable Baselines3 对照

用回调记步，在独立的环境中评估，临时保存后重载。这里只比较同一观测下的确定性动作，模型保存位置随临时目录清理。完整训练可以增加采集轮数，记录多个种子下的均值和离散程度。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

class CountSteps(BaseCallback):
    def _on_step(self):
        if self.n_calls % 128 == 0:
            print("训练环境步数", self.num_timesteps)
        return True

torch.set_num_threads(1)
train = gym.make("CartPole-v1")
test = Monitor(gym.make("CartPole-v1"))
test.reset(seed=100)
model = PPO("MlpPolicy", train, device="cpu", seed=7, n_steps=128,
            batch_size=32, n_epochs=2, policy_kwargs=dict(net_arch=[32, 32]))
model.learn(total_timesteps=256, callback=CountSteps())
mean, std = evaluate_policy(model, test, n_eval_episodes=3, deterministic=True)
obs, _ = test.reset(seed=101)
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "cartpole.zip"
    model.save(path)
    loaded = PPO.load(path, device="cpu")
    assert np.array_equal(model.predict(obs, deterministic=True)[0],
                          loaded.predict(obs, deterministic=True)[0])
print(round(mean, 2), round(std, 2))
train.close()
test.close()
```

单环境时每轮收集 128 步，按 32 分成 4 个 minibatch，每轮做 2 个 epoch，总计 2 轮、16 次 minibatch 更新。换成 4 个并行环境，每轮变为 512 条。对照 [SB3 PPO 参数说明](https://stable-baselines3.readthedocs.io/en/v2.5.0/modules/ppo.html)，再比较 [[batching strategy]] 的 prompt、回答和 token 单位。

## 创建自定义环境

用三种动作在数轴上左移、停留、右移。观测必须和声明的空间一致。下面由外层 TimeLimit 处理截断，核心环境只报告是否到达目标。用 [check_env](https://gymnasium.farama.org/api/utils/) 验证接口，再验证一条确定轨迹。

```python
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

class Line(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Discrete(6)
        self.action_space = spaces.Discrete(3)
        self.x = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = 0
        return self.x, {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.x = max(0, min(5, self.x + int(action) - 1))
        goal = self.x == 5
        return self.x, float(goal), goal, False, {}

check_env(Line(), skip_render_check=True)
if "RLNotesLine-v0" not in gym.registry:
    gym.register("RLNotesLine-v0", entry_point=Line, max_episode_steps=8)
env = gym.make("RLNotesLine-v0")
env.reset(seed=7)
for _ in range(5):
    x, r, term, trunc, _ = env.step(2)
assert (x, r, term, trunc) == (5, 1.0, True, False)
env.reset()
for _ in range(8):
    x, r, term, trunc, _ = env.step(1)
assert (x, r, term, trunc) == (0, 0.0, False, True)
env.close()
```

## 扩展练习与监控

- **自定义网络**。先用 `policy_kwargs` 修改隐藏层。图像和向量需要不同编码器时，再继承 `BaseFeaturesExtractor`，核对输出是否是 `[batch, features_dim]`。换网络时保持环境步数、种子和评估规则一致。
- **并行环境**。从 `stable_baselines3.common.env_util` 导入 `make_vec_env`，用 `make_vec_env("CartPole-v1", n_envs=4)` 创建环境。改用 `SubprocVecEnv` 时把入口放进 `if __name__ == "__main__"`。SB3 向量环境的 `step` 返回四项，检查每条 `info` 中的结束原因和最后观测。
- **TensorBoard**。另装 `tensorboard` 后给 SB3 模型设置 `tensorboard_log="./runs"`，用 `tensorboard --logdir ./runs` 查看曲线。手写实现可用 `SummaryWriter` 记录回报、价值误差、熵、clip 比例与梯度范数，训练结束时关闭 writer。
- **调参与复现**。先固定随机种子定位差异，再在多个训练种子和独立评估种子上重复。分别改动学习率、折扣或探索率，每次保留基线。若以 CartPole 平均回报 195 为自定目标，先写清评估回合数与是否启用随机动作。也可以在数轴环境上比较表格法和策略梯度。
- **继续排查**。奖励始终为零、Q 值不更新或梯度异常时，先用 [[从网格世界到异步RL]] 的排查表定位，再扩大训练规模。

---

相关: [[从网格世界到异步RL]] · [[从MC与TD到Q-Learning和SARSA]] · [[GAE]] · [[PPO clipped objective]] · [[GRPO组采样与梯度实验]]
