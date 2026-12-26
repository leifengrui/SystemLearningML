# token-level与sequence-level objective

> **所属章节**: [[整体目录#79. GRPO 体系|GRPO体系]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名**: loss 归一化粒度 / token-mean vs token-sum / sample-level vs token-level / 长度偏差归一化
> **难度**: 中高（需懂 [[GRPO]]、[[DrGRPO]]、[[整体目录#13. Policy Gradient体系|policy gradient]]、[[advantage function]]、[[REINFORCE]]）


## 1. 一句话定义

同一批 response，**先对每条求均值再平均**让序列等权，**所有有效 token 一起平均**让 token 等权。读实现时找分母和 mask 的范围。奖励可以每条给一次，训练仍可逐 token 计算 loss。

## 2. 三种分母

令 $m_{it}$ 为 response 的有效位置标记，$L_i=\sum_t m_{it}$，$S_i=\sum_t m_{it}\ell_{it}$。$\ell_{it}$ 是单位置损失，已含优势和策略比等项。只计 $L_i>0$ 的 $B$ 条序列，$N=\sum_i L_i$，$H$ 为固定长度预算。

| 目标 | 计算顺序 | 单个有效 token 的系数 |
|---|---|---|
| [[GRPO]] 论文的逐条平均 | $\frac{1}{B}\sum_i S_i/L_i$ | $1/(B L_i)$ |
| [[DAPO]] 的全批 token 平均 | $(\sum_i S_i)/N$ | $1/N$ |
| [[DrGRPO]] 的固定长度归一化示例 | $(\sum_i S_i)/(BH)$ | $1/(BH)$ |

全批有效 token 数为零时，数学上的均值无定义。`8fcf000b` 的 `token-mean` 将分母下限设为 1，得到零损失。零梯度仍可能触发 Adam 动量或权重衰减，不能据此推断优化器已跳步。

## 3. 一个能区分三者的反例

两条序列长度为 1 和 3。第一条的 token loss 为 2，第二条全为 0。逐条平均得到 $(2+0)/2=1$，全批 token 平均得到 $2/4=0.5$，固定 $H=4$ 得到 $2/8=0.25$。若每条单独放一个 micro-batch，分别取 mean 再平均会误算成 1。

在同一批、相同 mask 和相同分子下，后两种梯度仅相差正因子 $N/(BH)$。但 $N$ 随采样而变。举例，两个等概率批次的标量梯度和分别是 $+1,-1$，长度分别是 1、3。先除长度再取期望得到 $(1-1/3)/2=1/3$，用共同常数除则期望为 0。不能从单批同向推出跨批无偏。

## 4. verl 的实际参数

对照 [verl 1ec15fed 的 agg_loss](https://github.com/verl-project/verl/blob/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3/verl/trainer/ppo/core_algos.py#L1140-L1204) 和 [8fcf000b 的实现](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/core_algos.py#L1172-L1244)。配置键为 `actor_rollout_ref.actor.loss_agg_mode`，实现还要看调用方传入的全局计数。

| 模式 | 梯度按 DP 平均后对应的目标 |
|---|---|
| `seq-mean-token-mean` | 每条按有效长度平均，再除以传入的 `global_batch_size`。未传且单卡时按非空行计数 |
| `token-mean` | 除以 `batch_num_tokens` |
| `token-sum` | 所有有效位置求和 |
| `seq-mean-token-sum` | 每条求和，再除以 `global_batch_size` |
| `seq-mean-token-sum-norm` | 上一行再除以 `loss_scale_factor`，未传时用 mask 末维长度。动态 padding 下这个长度可能变化 |

## 5. CPU 自测

Python 3 标准库。模拟两个 DP rank 各持一条序列，第二条包含三个有效位置和一个 padding。

```python
rows = [[2, 99], [0, 0, 0, 99]]
masks = [[1, 0], [1, 1, 1, 0]]
sums = [sum(x for x, m in zip(row, mask) if m)
        for row, mask in zip(rows, masks)]
lengths = list(map(sum, masks))
B, N, H, D = len(rows), sum(lengths), 4, 2
seq = sum(s / n for s, n in zip(sums, lengths)) / B
tok = sum(sums) / N
fixed = sum(sums) / (B * H)
assert (seq, tok, fixed) == (1, 0.5, 0.25)
assert sum(D * s / N for s in sums) / D == tok
```

## 6. 切分前后的核对方法

对默认平均梯度的 DDP，先汇总整个更新窗口的有效 token 数 $N$。各 rank 用本地损失和乘 $D/N$，规约时的 $1/D$ 恰好抵消 $D$。如果框架已做该缩放，再除以累积步数会缩小梯度。可固定同一批样本，改变切分方式，对比更新前的梯度，见 [[梯度累积与有效batch]]。

## 7. 从掩码追到策略梯度

以 verl `8fcf000b` 的 V1 + FSDP + vanilla PPO 为例。窗口怎么形成见 [[扩展阅读  verl中的batch]]。

- **分母**。[采样端](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/agent_loop_tq.py#L250-L251) 将 `response_mask` 赋给 `loss_mask`。[rollout correction 修改 mask 后](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/trainer_base.py#L2037-L2044) 要同步写回这两个字段。[FSDP](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L691-L700) 在切 micro-batch 前汇总整个更新窗口的 `loss_mask`。
- **分子**。[ppo_loss](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/utils/losses.py#L99-L151) 传递全局计数，[vanilla 策略损失](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/core_algos.py#L1393-L1426) 对每个位置计算裁剪后的损失，按需乘重要性权重，再按 `response_mask` 聚合。若 12 个位置中拒绝 3 个，分子只剩 9 个却仍除以 12，梯度会缩为应有值的 $9/12$。
- **序列模式**。若外部传入 4 条真实轨迹，其中 1 条被完全屏蔽，`seq-mean-token-mean` 的分子只含 3 条，分母仍可能为 4。上文公式按非空行平均，复现时先核对这个差别。

**CPU 对照实验**。分别从 [v0.10.0](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/core_algos.py#L1140-L1204) 与 `8fcf000b` 的源码提取 `compute_policy_loss_vanilla`、`agg_loss` 和依赖函数，使用 PyTorch 2.8、float64、线性层和 Gloo DDP。固定四条回答，有效长度为 1、2、4、5。分别用 1 或 2 个 rank，每次每个 rank 算 1 或 2 条。对 token 均值、逐条均值、固定长度归一化三种目标，逐一比较各自整批与分块的权重和偏置梯度。每个版本各 12 组，最大绝对误差低于 $1.4\times10^{-17}$。故意将各局部均值等权平均后，token 目标误差约 0.0445。另传全零 mask 和全局 token 数 0，发布版 `token-mean` 返回 NaN，主分支返回 0。数值只描述这组输入。未启动 Ray、FSDP 或完整 trainer。

## 8. 梯度对齐后，参数是否也对齐？

对一个更新窗口，先累加各 micro-batch 的梯度、完成 DP 规约，再按全局范数裁剪一次并更新。设梯度为 $g$，范数上限为 $c$，裁剪后的梯度为 $g \min(1,c/\lVert g\rVert_2)$（忽略数值稳定项，零梯度原样保留）。每块先裁剪会分别引入不同的系数，累加后可能改变方向。[verl 的训练调用顺序](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/base.py#L112-L129)

沿用上节的四条回答、三种目标与切分方式。参考组对整批梯度裁剪一次后执行 SGD。实验组用 CPU DDP 累加梯度，提取并执行同一提交的 `FSDPEngine.optimizer_step`，走普通 PyTorch 模块的裁剪分支。裁剪上限 0.001，学习率 0.2。12 组均触发裁剪，权重和偏置均按整批基准检查，参数增量的最大绝对差为 0。把单进程 token 均值实验改成每条先裁剪再累加，保持全窗分母与学习率，更新增量的最大绝对差约为 $2.37\times10^{-4}$。[verl 的裁剪与更新实现](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L749-L789)

以上固定切分由测试脚本指定，验证的是一次 SGD 更新。真实 trainer 的动态切批、激活重算、FSDP 分片裁剪和混合精度仍需在相应运行环境复核。

[Dr.GRPO 论文](https://arxiv.org/html/2503.20783v1) · [DAPO 论文](https://arxiv.org/html/2503.14476v1)

---
相关: [[整体目录#79. GRPO 体系|GRPO体系]] | [[GRPO]] | [[DrGRPO]] | [[DAPO]] | [[REINFORCE]] | [[整体目录#13. Policy Gradient体系|policy gradient]] | [[advantage function]] | [[整体目录#86. reward 工程|reward工程]] | [[value network]] | [[baseline]] | [[variance reduction]] | [[PPO clipped objective]] | [[RLHF (PPO)]] | [[importance sampling与off-policy correction]] | [[rollout train reference logprob一致性]]
