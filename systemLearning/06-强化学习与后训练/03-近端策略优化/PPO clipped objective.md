# PPO clipped objective

> **所属章节**: [[整体目录#6.3 近端策略优化|近端策略优化]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

## 1. 一句话定义

**PPO（Proximal Policy Optimization）** 的核心目标函数（**clipped surrogate objective**）是

$$
L^{CLIP}(\theta)=\mathbb{E}_t\left[\min\bigl(\rho_t(\theta)\,\hat A_t,\ \text{clip}(\rho_t(\theta),\,1-\epsilon,\,1+\epsilon)\,\hat A_t\bigr)\right]
$$

其中 **importance ratio** $\rho_t(\theta)=\dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}$ 是新策略与采样策略的概率比，$\hat A_t$ 是 [[advantage function]] 的估计（通常用 [[GAE]]），$\epsilon$ 是 clipping 范围（常 0.1~0.3）。这里讨论 **PPO-Clip**。单个样本朝有利方向改变到一定程度后，继续走同一方向不再增加该项收益。最终概率比仍可能越界，整个分布的 KL 也没有硬上限。

## 2. 为什么需要它

[[REINFORCE]] 通常用当前策略采样。第一次参数更新后，这一批样本已来自旧策略。如果想再多用几次，需考虑两个问题。

1. 同一动作在新策略下的概率已经改变，如何调整它在当前目标中的权重？
2. 少数动作的概率比特别大时，如何减弱继续放大这种变化的激励？

[TRPO](https://arxiv.org/abs/1502.05477) 的实用算法近似求解带平均 KL 约束的优化问题，涉及曲率信息和线搜索。[PPO](https://arxiv.org/abs/1707.06347) 可以用一阶优化器。PPO-Penalty 加 KL 惩罚，PPO-Clip 直接修改代理目标。两种实用更新都不能据此保证每轮实测回报单调上升。

> [!tip] PPO 的本质贡献
> 用固定采样快照构造可多次求导的代理目标。配合 [[Actor-Critic]] 时，价值函数提供优势估计，裁剪规则决定每个样本在哪个方向继续提供策略梯度。

## 3. ratio 与 clip 怎么工作

### 3.1 importance ratio $\rho_t$

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}
$$

本节假设数据来自固定快照 $\pi_{\rm old}$。分子与分母必须对齐到同一个状态和同一个已选动作。若 $\rho_t=1$，只说明这一个动作在此状态下的概率相同，其他动作的概率仍可不同。异步训练要先核对采样策略与分母是否一致，见 [[rollout train reference logprob一致性]]。

### 3.2 clipped surrogate 与四象限行为

$$
L^{CLIP}=\mathbb{E}_t\bigl[\min(\rho_t\hat A_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\bigr]
$$

**外层 min 比较的是乘上优势后的两个数**。它逐样本不超过未裁剪的代理项，不构成对真实环境回报的下界。

设 $\epsilon=0.2$，旧概率为 0.20。新概率 0.30 和 0.14 分别对应比值 1.5 和 0.7。

| 优势 | 比值 | 原分支 | 裁剪分支 | 取较小值 | 该样本的策略项 |
|---:|---:|---:|---:|---:|---|
| +2 | 1.5 | 3.0 | 2.4 | **2.4** | 继续提高无额外收益 |
| +2 | 0.7 | 1.4 | 1.6 | **1.4** | 仍鼓励提高概率 |
| −2 | 0.7 | −1.4 | −1.6 | **−1.6** | 继续降低无额外收益 |
| −2 | 1.5 | −3.0 | −2.4 | **−3.0** | 仍鼓励降低概率 |

> [!note] min 的双向保护
> 正优势时目标为 $\hat A\min(\rho,1+\epsilon)$，负优势时乘负数反转大小关系，目标为 $\hat A\max(\rho,1-\epsilon)$。当变化方向不利时，原分支保留梯度。优势为 0 时两个分支都为 0。

### 3.3 梯度的分段性

固定分母和优势，每个样本在折点以外的策略梯度为

$$
\nabla_\theta L_t=
\begin{cases}
0 & \hat A_t>0,\ \rho_t>1+\epsilon \ \text{或}\ \hat A_t<0,\ \rho_t<1-\epsilon,\\
\hat A_t\,\rho_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)&\text{其他情况}.
\end{cases}
$$

边界处两个分支等值，折点上的导数取法取决于实现。即使策略项进入平坦区，其他样本、共享骨干的价值梯度、熵或优化器动量仍可改变概率。

**怎么看 clip fraction**。若统计比值越界的比例，上表四行都越界。若统计裁剪分支严格压低收益的比例，只有第一、三行满足。排查时先确认记录的是哪一种，再结合 KL、优势符号和回报判断。

### 3.4 多 epoch 复用

PPO 一个 rollout batch 做 $K$ epoch（典型 2~10，LLM-RL 常 2~4）的 mini-batch SGD。每个 epoch：

1. 重算 $\rho_t=\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{\theta_{old}}(a_t|s_t))$（$\pi_{\theta_{old}}$ 全程冻结）；
2. $\hat A_t$ 用 rollout 时的 critic 算好，**全程不变**（detach）；
3. 算 $L^{CLIP}$ 反传。

$K$ 太大 → clip 过多、样本失真；$K$ 太小 → 样本利用率低。

### 3.5 完整 PPO loss

$$
L^{PPO}(\theta)=\underbrace{-L^{CLIP}(\theta)}_{\text{actor}}+\underbrace{c_v\,L^{VF}(\theta)}_{\text{critic}}\underbrace{-c_e\,S[\pi_\theta]}_{\text{entropy bonus}}
$$

- $L^{VF}=(V_\phi(s_t)-\hat G_t)^2$，critic 回归（$\hat G_t=V_{\rm old}+\hat A_{\rm raw}$，优势标准化前先固定目标，[[GAE]]）；
- $S[\pi_\theta]$ 是 [[entropy bonus]]，鼓励探索；
- $c_v\approx0.5$，$c_e\approx0.01$（LLM-RL 常更小或 0）；
- actor 项取负：因优化器做梯度下降，而要**最大化** $L^{CLIP}$。

### 3.6 LLM-RL 的 token 级 ratio

RLHF 里 $a_t$ 是 token，$\pi_\theta(a_t|s_t)$ 是 LLM 在 prompt+已生成前缀下对下一 token 的 softmax 概率。一条 response 长 $T$ → $T$ 个 $(s_t,a_t)$ 样本，每个算一个 $\rho_t$、$\hat A_t$。ratio 与 advantage 都在 token 级。

## 4. 关键推导

### 4.1 从 importance sampling 推 surrogate

先固定状态 $s$，假设新策略可能选择的动作在旧策略下概率均为正。把求和中每一项乘除同一个旧概率：

$$
\sum_a\pi_\theta(a\mid s)A^{\pi_{\rm old}}(s,a)
=\sum_a\pi_{\rm old}(a\mid s)\rho(s,a)A^{\pi_{\rm old}}(s,a).
$$

同理可得 $\mathbb E_{a\sim\pi_{\rm old}}[\rho]=1$。用样本优势代替真实优势、对旧策略访问到的状态做平均，得到未裁剪的代理目标。单步比值没有校正整条轨迹的状态访问分布。

### 4.2 clip 与 KL 约束的近似关系

令 $\rho=1+u$，在同一状态下假设两个策略支持集相同且 $|u|$ 一致很小。由 $-\log(1+u)\approx-u+u^2/2$ 和 $\mathbb E_{\rm old}[u]=0$ 得

$$
D_{\rm KL}(\pi_{\rm old}\Vert\pi_\theta)\approx \tfrac12\mathbb E_{\rm old}[u^2].
$$

右侧需要所有动作实际变化的二阶矩。$\epsilon$ 只规定代理项的分段位置，所以不能从 $\epsilon=0.2$ 推出 KL 为 0.02。若需要进一步限制本批漂移，可监控近似 KL 并提前结束更新。

## 5. 代码示例

Python 3、PyTorch 2.8，CPU 已核对四个目标值和损失对当前动作对数概率的导数。这里直接构造概率，不运行训练。完整的采样、GAE、价值损失、熵与多轮更新示例在 [[强化学习CPU实验]]。

```python
import torch

new = torch.tensor([0.30, 0.14, 0.14, 0.30], dtype=torch.float64).log().requires_grad_()
old = torch.full_like(new, 0.20).log()
adv = new.new_tensor([2., 2., -2., -2.])
ratio = (new - old.detach()).exp()
gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
loss = -gain.mean()
loss.backward()
assert torch.allclose(gain, new.new_tensor([2.4, 1.4, -1.6, -3.0]))
assert torch.allclose(new.grad, new.new_tensor([0., -0.35, 0., 0.75]))
```

> [!tip] 工程要点
> 本轮旧概率固定，策略项使用停止梯度的优势，价值目标在优势标准化前构造。先查首轮比值、动作对齐和非有限值。若对 log 比值额外限幅，需要单独记录，因为它会改变目标及梯度。

## 6. 与其他知识点的关系

- **上游**: [[REINFORCE]]（策略梯度骨架）、[[advantage function]]（$\hat A$）、[[GAE]]（$\hat A$ 估计）、[[Actor-Critic]]（critic 提供 $V$）、importance sampling（$\rho$）。
- **下游**: RLHF 的 PPO 内核、verl/TRL/DeepSpeed-Chat 实现、[[KL penalty与KL control]]（clip 外的第二道闸）、[[entropy bonus]]（loss 第三项）。
- **对比**:
  - **PPO vs TRPO**。前者可用一阶优化更新裁剪目标，后者显式考虑 KL 约束。
  - **PPO vs REINFORCE**：REINFORCE 严格 on-policy 用一次、无 clip；PPO 多 epoch 复用+clip 防漂移。
  - **PPO vs [[DPO]]**：DPO 把 RLHF 重写成监督损失，隐式含 KL 与 reward；PPO-Clip 使用 rollout 和裁剪目标，参考 KL 可另配。
  - **clip vs KL penalty**。裁剪作用于采样动作的代理项，KL 衡量分布差异，需另查参考对象和采样分布。

## 7. 常见误区

1. **分母没冻结**。若两端使用同一带梯度的计算路径，`exp(new-new)` 恒为 1，导数也为 0。若每轮重设 `old=new.detach()`，导数仍存在，但比值无法反映从采样快照以来的变化。
2. **符号反**：$L^{CLIP}$ 要最大化，优化器做梯度下降 → actor loss 取负。漏负号越训越差。
3. **advantage 没 detach**。策略损失会沿价值估计反传，混入额外梯度。
4. **min 方向搞反**。改用 max 会取更乐观的分支，失去有利方向的收益上限。
5. **更新目标漂移**。本例固定旧概率、优势和价值目标，各轮重算当前策略与当前价值。
6. **clip 只截 $\rho$ 再乘 $\hat A$**：错。应是 $\min(\rho\hat A,\text{clip}(\rho)\hat A)$，否则丢"倒退方向仍修正"的保护。
7. **同一批更新次数过多**。监控实际 KL、各分支比例和独立评估，单个固定轮数不适用于所有任务。
8. **概率单位混淆**。本文逐 token 计算比值。序列级目标另有定义和归约规则，见 [[token-level与sequence-level objective]]。

---
相关: [[整体目录#6.3 近端策略优化|PPO]]、[[REINFORCE]]、[[GAE]]、[[KL penalty与KL control]]、[[entropy bonus]]、[[Actor-Critic]]、[[DPO]]
