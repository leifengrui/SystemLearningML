# clipping strategies

> **所属章节**: [[整体目录#4.3 混合精度与训练稳定性|混合精度与训练稳定性]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **别名**: clipping strategies / clip / gradient clipping / PPO clip / ratio clip
> **难度**: 入门（需懂 [[gradient explosion and vanishing]] + PPO）


## 1. 一句话定义

训练中有两处常见的裁剪。**梯度裁剪**在反向传播后、优化器更新前缩小过大的梯度。**PPO 裁剪**在计算策略目标时，按优势的正负截去部分继续提高目标的收益。两者可以同时用。

> [!note] 三句话定位
> - **看对象**。梯度裁剪作用于参数的 `.grad`，PPO 裁剪作用于每个有效动作的代理目标。
> - **看时机**。先算 PPO 目标，再反向传播、累积和同步梯度。若用了梯度缩放，先取消缩放，再测范数并裁剪。
> - **看边界**。全局范数裁剪给有限梯度设上限。PPO 裁剪后仍可能观察到超出区间的概率比，KL 也可能很大。


## 2. 为什么需要它（动机与背景）

### 2.1 梯度爆炸的硬限

深层网络反向传播时，多个雅可比矩阵连乘可能放大梯度。遇到 [[gradient explosion and vanishing|梯度爆炸]]，可对已得到的有限梯度 $g$ 做如下处理，其中 $c>0$。

$$
\text{if } \|g\| > c: \quad g \leftarrow g \cdot \frac{c}{\|g\|}
$$

缩放后范数为 $\|g\|\cdot c/\|g\|=c$，方向保持不变。若出现 [[loss spike handling|loss 尖峰]]，还需定位产生大梯度的样本或计算步骤。

### 2.2 PPO ratio 的偏离

给定同一个前缀 $s_t$ 和已采样的 token $a_t$，记 $r_t=\pi_\theta(a_t\mid s_t)/\pi_{\rm old}(a_t\mid s_t)$。标准 PPO 用采样时的旧策略作分母。在同一批数据上多次更新时，分母和优势 $A_t$ 保持固定，分子随参数变化。每个有效动作要最大化的目标是

$$
L_t = \min(r_t A_t, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t).
$$

取较小值是为了让超出区间、对目标有利的变化不再额外获益，同时保留对不利变化的纠正信号。异步训练里若重算的 old 与实际采样分布不同，还需单独检查 [[rollout correction与IS weight|采样分布修正]]。

### 2.3 clip vs KL 的不同

| 观察项 | 全局梯度裁剪 | PPO-Clip | RLHF 中的参考策略 KL 惩罚 |
|---|---|---|---|
| 操作对象 | 选定参数的梯度 | 当前策略与旧策略的动作概率比及优势 | 当前策略与参考策略的分布差异 |
| 机制 | 统一缩放梯度 | 让代理目标的一侧变平 | 在优化目标或奖励中计入偏离代价 |
| 能保证什么 | 对有限梯度，裁剪后范数至多约为 $c$ | 特定样本的策略项在相应一侧梯度为零 | 提高偏离成本，实际 KL 仍需监控 |

计算一次更新时，奖励或损失中的 KL 项、PPO 策略项都可以影响最后测到的梯度。

### 2.4 clip 的局限性

- 裁剪可以缩小有限的大梯度，无法修复反向传播已经产生的 NaN 或 Inf。
- 即便某个样本的策略项进入平坦区，共享参数仍会受到其他样本、熵奖励和 KL 项的影响。
- 过小的阈值会削弱有用信号。应结合 [[warmup]]、初始化、学习率和损失归一化排查。


## 3. 核心概念详解

### 3.1 gradient clip by global norm（主流）

算所有参数梯度的 global norm $\|g\| = \sqrt{\sum_p \sum_i g_{p,i}^2}$，若 $> c$ 则整体缩：

$$
g \leftarrow g \cdot \min(1, c/\|g\|)
$$

对非零梯度统一乘一个正数，向量方向保持不变。零梯度直接保持为零。PyTorch 的 `clip_grad_norm_` 会在分母加入很小的正数以避免除零。

### 3.2 gradient clip by value

截断每个梯度元素到 $[-v, v]$：

$$
g_i \leftarrow \max(-v, \min(v, g_i))
$$

PyTorch 的 `clip_grad_value_` 对每个分量单独处理，可能改变方向。例如 $(3,4)$ 在 $v=1$ 时变为 $(1,1)$，总范数仍为 $\sqrt{2}>1$。

### 3.3 global norm vs per-layer

- **global norm** 把选定参数视为一个向量。某一层很大时，其他层跟着缩小。
- **per-layer** 为每层独立计算缩放因子。若 $n$ 层各自的范数都裁到 $c$，拼接后总范数可能达到 $\sqrt n\,c$。

记录 `grad_norm` 时写清是 actor、critic 还是两者合算。分别训练时，两个优化器的参数范围和阈值可各自设置。

### 3.4 PPO clip

对所有有效动作取平均得到要最大化的 [[PPO clipped objective|PPO 代理目标]]。若使用最小化损失的优化器，策略损失取 $-L$。

$$
L = \mathbb{E}\left[\min(r_t A_t, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t)\right]
$$

令 $\epsilon=0.2$。同一动作旧概率为 $0.20$，新概率为 $0.26$，则 $r=1.3$。把新概率改成 $0.14$ 可检验另一侧。下表只看该样本的策略项，优势作为常数。

| $r$ | $A$ | $rA$ | 裁剪分支 | 取较小值后的 $L_t$ | 对 $r$ 的导数 |
|---|---|---|---|---|---|
| 1.3 | +1 | 1.3 | 1.2 | 1.2 | 0 |
| 1.3 | −1 | −1.3 | −1.2 | −1.3 | −1 |
| 0.7 | +1 | 0.7 | 0.8 | 0.7 | +1 |
| 0.7 | −1 | −0.7 | −0.8 | −0.8 | 0 |

$A>0$ 时，只有 $r>1+\epsilon$ 的一侧变平。$A<0$ 时，乘负数使大小关系反转，只有 $r<1-\epsilon$ 的一侧变平。$A=0$ 时整个策略项为零。因此按概率比越界统计的 `clipfrac` 和真正进入裁剪平坦区的比例可能不同，读日志前先看指标定义。

### 3.5 clip 阈值的选择

| 参数 | 示例起点 | 怎么判断是否合适 |
|---|---|---|
| 梯度范数上限 $c$ | 1.0 | 固定批量和损失归一化口径，对照裁剪前范数分布、实际缩放因子和验证指标 |
| PPO 半宽 $\epsilon$ | 0.2 | 对照正负优势两侧进入平坦区的比例、新旧策略 KL、更新轮数和独立评估回报 |

这些数值只用于演示。改变有效 token 数、损失聚合方式或奖励尺度之后，需要重新检查梯度分布。

### 3.6 clip 与 warmup 的配合

[[warmup]] 使早期学习率逐渐增大，初始化影响前向和反向信号的尺度，梯度裁剪限制当前这一步的梯度。若第一批数据就出现 [[gradient explosion and vanishing|梯度爆炸]]，先查初始化和数据，再排查优化器历史状态。


## 4. 数学原理 / 公式

### 4.1 gradient clip by global norm

$$
\|g\| = \sqrt{\sum_{p,i} g_{p,i}^2}, \quad g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|}\right)
$$

这里写的是非零梯度的理想公式。若 $\|g\|\le c$ 则保持原值，否则缩到 $c$。

### 4.2 gradient clip by value

$$
g_i \leftarrow \max(-v, \min(v, g_i))
$$

### 4.3 PPO clip

$$
L = \min\left(r_t A_t, \, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t\right)
$$

$\text{clip}(r,a,b)=\max(a,\min(b,r))$。固定优势时，$A_t>0$ 可化为 $A_t\min(r_t,1+\epsilon)$，$A_t<0$ 可化为 $A_t\max(r_t,1-\epsilon)$。

### 4.4 clip 的效果

- 对无动量、无权重衰减的普通 SGD，$\Delta\theta=-\eta g'$，因此 $\|\Delta\theta\|=\eta\|g'\|\leq\eta c$。[[Adam与AdamW|AdamW]] 还使用历史矩估计和权重衰减，不能直接套用这一上界。
- PPO 裁剪只改变策略目标的斜率。上例中的 $r=1.3$ 在算完目标后仍是 $1.3$。

### 4.5 clip 与 KL 的关系

区分两种 KL。新旧策略之间的 KL 可用于监测这一批数据上策略走了多远，例如 [OpenAI Spinning Up 的 PPO 实现](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 采用近似 KL 触发提前停止。RLHF 中还可单独惩罚相对固定参考策略 $\pi_{\rm ref}$ 的偏离。即使参考概率为 $0.25$，§3.4 的分母仍是旧概率 $0.20$。另见 [[KL divergence control]]。


## 5. 代码示例（可选

### 5.1 gradient clip（模拟 PyTorch clip_grad_norm_）

```python
import math
def clip_grad_norm(grads, c=1.0):
    """global norm clip: 若 ||g||>c, 整体缩到 c."""
    total_norm = math.sqrt(sum(g*g for g in grads))
    scale = min(1.0, c / (total_norm + 1e-6))
    return [g * scale for g in grads], total_norm

grads = [3.0, 4.0]  # ||g|| = 5
clipped, norm = clip_grad_norm(grads, c=1.0)
print(f"original norm={norm:.2f}, clipped={clipped}, new norm={math.sqrt(sum(c*c for c in clipped)):.4f}")
```

### 5.2 PPO clip

```python
def ppo_clip(ratio, advantage, epsilon=0.2):
    """min(r*A, clip(r, 1-eps, 1+eps)*A)."""
    r_clipped = max(1-epsilon, min(1+epsilon, ratio))
    return min(ratio * advantage, r_clipped * advantage)

for r, a, expected in [(1.3, 1, 1.2), (1.3, -1, -1.3),
                       (0.7, 1, 0.7), (0.7, -1, -0.8)]:
    assert abs(ppo_clip(r, a) - expected) < 1e-8
```

### 5.3 PyTorch 实际用法

下面的 CPU 检查用一个线性标量损失产生梯度 $(3,4)$。对照 [PyTorch 2.8 的函数说明](https://docs.pytorch.org/docs/2.8/generated/torch.nn.utils.clip_grad_norm_.html)，函数返回裁剪前的范数，参数的 `.grad` 保存原位修改后的值。

```python
import torch

p = torch.nn.Parameter(torch.tensor([1., 2.]))
(p * torch.tensor([3., 4.])).sum().backward()
before = torch.nn.utils.clip_grad_norm_([p], max_norm=0.5)
assert before.item() == 5.0
assert abs(p.grad.norm().item() - 0.5) < 1e-6
```

同一次调用可以同时看到日志里的 $5$ 和实际用于更新的约 $0.5$。若要记录裁剪后范数，应读取更新前的梯度重新计算。


## 6. 与其他知识点的关系

- [[gradient explosion and vanishing]]、[[loss spike handling]] 和 [[warmup]] 分别涉及梯度异常、尖峰定位和早期学习率。
- [[reward normalization]] 会影响优势的尺度，[[entropy regularization]] 和 [[KL divergence control|KL penalty]] 可以给策略损失增加不同的梯度信号。
- [[GRPO组采样与梯度实验]] 可用于检查组内全同奖励时的优势。[[AsyncFlow一题多答与训练排障]] 可用于追查样本版本和有效 token 数。


## 7. 常见误区与易错点

> [!warning] 误区 1：clip 无害可任意紧
> 当 $c$ 长期远小于裁剪前范数时，许多梯度都会被大幅缩小。比较调整前后的缩放因子和任务指标，避免只盯着裁剪后的平滑曲线。

> [!warning] 误区 2：clip 解决梯度爆炸
> 裁剪发生在反向传播之后。若梯度已经非有限，先定位第一个异常算子，检查输入、损失分母、精度和学习率，再评估 [[warmup]] 是否有帮助。

> [!warning] 误区 3：PPO clip = KL penalty
> 单个样本的 PPO 目标进入平坦区时，KL 仍可能变化。检查 [[KL divergence control]] 时写明比较的策略、KL 方向以及它用于损失、奖励还是提前停止。

> [!warning] 误区 4：clip 阈值任意
> 先对齐统计范围。每层各裁到 1、全模型裁到 1 和每个分片各裁到 1，结果可能不同。

> [!warning] 误区 5：by value = global norm
> 逐元素裁剪可能改变方向，全局范数裁剪给所有选中梯度乘相同系数。用 §3.2 的 $(3,4)$ 可以直接检查。

> [!warning] 误区 6：clip 后无需 warmup
> 即使梯度范数一直小于阈值，学习率也可能过大。是否使用 [[warmup]] 需结合训练早期的实际参数更新量判断。

> [!warning] 误区 7：PPO clip ε 越小越稳
> $\epsilon$ 越小，给定同一批概率比和非零优势，越多样本可能进入平坦区。仍需观察实际 KL 和回报，防止有效策略梯度太少。


## 8. 延伸细节

### 8.1 PyTorch clip_grad_norm_ 的实现

对有梯度的参数计算总范数，得到统一缩放系数，再原位乘到每个梯度上。分布式训练要先确定哪些梯度是同一份参数的副本。

- **普通 DDP** 在本次累积结束并同步完整梯度后，每张卡可在本地计算全模型范数。若把 $D$ 个相同副本的平方和再相加，范数会虚增到 $\sqrt D$ 倍。
- **分片梯度** 需要让每个独立分片只贡献一次平方和。例如两张卡各持一个梯度分量 3 和 4，总范数为 5。分别裁到 1 会得到 $(1,1)$，按全局范数裁到 1 则得到约 $(0.6,0.8)$。
- 对 [PyTorch 2.8 的 FullyShardedDataParallel](https://docs.pytorch.org/docs/2.8/fsdp.html#torch.distributed.fsdp.FullyShardedDataParallel.clip_grad_norm_)，只要有实例使用分片策略，就应由所有参与的 rank 调用根模块的 `clip_grad_norm_` 方法。它内部使用集合通信，日志可以只由一个 rank 写。

### 8.2 clip 与 fp16/bf16

使用 FP16 和 `GradScaler` 时，按一次有效批次进行以下操作。这里假设单个优化器负责全部待裁剪参数，并且各微批次的损失已按整个批次的目标正确加权。

1. 清空上一步的梯度。每个微批次执行 `scaler.scale(loss).backward()`，累积期间保持同一缩放因子。
2. 完成本次累积和必要的梯度同步，调用一次 `scaler.unscale_(optimizer)`。每个优化器在两次更新之间只取消缩放一次。
3. 调用适合当前并行方式的梯度裁剪函数。用返回值记录取消缩放后、裁剪前的范数。
4. 依次执行 `scaler.step(optimizer)` 和 `scaler.update()`。若取消缩放时检测到梯度有 Inf 或 NaN，`scaler.step` 会跳过该优化器的参数更新。调试时也可对普通 `clip_grad_norm_` 设置 `error_if_nonfinite=True`，遇到非有限总范数直接报错。

**顺序反了会怎样？** 假设原始范数是 5，缩放因子是 1024，阈值是 1。若先把缩放后的 5120 裁到 1，再除以 1024，交给优化器的范数只剩约 $1/1024$。正确顺序得到约 1。

未启用梯度缩放时，例如常见的 BF16 路径，累积和同步完成后即可裁剪，再执行 `optimizer.step()`。具体顺序见 [PyTorch AMP 梯度累积与裁剪示例](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html) 和 [[mixed precision training|混合精度]]。

### 8.3 PPO clip 的来源

[Schulman 等人的 PPO 论文](https://arxiv.org/pdf/1707.06347) 在第 3 节公式（7）给出裁剪代理目标。与 TRPO 显式处理 KL 约束的做法相比，PPO-Clip 可以用一阶优化器直接优化该目标。论文中 $\epsilon=0.2$ 是示例值。

### 8.4 gradient clip 的阈值监测

> [!question] 训练不稳定怎么办？`grad_norm` 是什么？
> 它通常表示选定参数梯度拼接后的 L2 范数。先确认参数范围、统计时点、各 rank 是否持有完整梯度，以及记录的是裁剪前还是裁剪后的值。不同口径不能直接比较。

| 现象 | 优先核查 |
|---|---|
| 范数突然尖峰或非有限 | 保留可复现批次，检查异常样本、有效 token 分母、奖励尺度、重要性比值、学习率和首次非有限的位置 |
| 范数长期接近零 | 区分 `grad is None` 与数值为零，检查冻结参数、误用 `detach`、空掩码、组内优势全零、策略项进入平坦区等情况，也可能已接近驻点 |
| 范数稳定，回报下滑 | 固定独立评估集和解码设置，核对奖励规则、数据与采样权重版本，再对照熵、KL、价值预测和有效样本数 |
| 大多数更新都触发裁剪 | 比较裁剪前分位数与实际缩放因子，排除归一化变化、重复统计数据并行副本和未取消缩放，再试改阈值 |

将裁剪前范数、缩放因子、是否跳步和训练回报按同一更新步记录。先在固定批次上核对目标值和梯度方向，再一次改一个因素。改变奖励缩放时也要复查价值目标和 KL 惩罚的相对大小。

### 8.5 RLHF 的 clip 栈

按数据流看，奖励裁剪可选，会改变极端样本的相对权重。若将 KL 惩罚计入奖励，就在估计优势前处理。若将其计入损失，就与 PPO 策略损失一起反向传播。反向传播完成后才处理梯度范数。调试时需分别查看奖励被截断的比例、策略项进入平坦区的比例和梯度被缩小的比例。

### 8.6 clip 与 mode collapse

PPO 裁剪无法保证输出多样性。如果同题多答逐渐趋同，先对齐采样温度等解码设置，再检查策略熵、重复率、组内奖励方差和独立评估结果。[[entropy regularization]] 可鼓励探索，实际效果仍需用这些指标验证。

---
相关: [[整体目录#4.3 混合精度与训练稳定性|常见trick]] | [[warmup]] | [[loss spike handling]] | [[gradient explosion and vanishing]] | [[KL divergence control]] | [[reward normalization]] | [[entropy regularization]] | [[整体目录#6.3 近端策略优化|PPO]] | [[mixed precision training|混合精度]] | [[Adam与AdamW|AdamW]] | He initialization | [[torch.compile]] | [[torch profiler]]
