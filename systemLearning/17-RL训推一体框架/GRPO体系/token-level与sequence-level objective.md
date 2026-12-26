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

全批有效 token 数为零时，不要做除法。多卡必须一致处理空窗口，保持通信顺序相同。

## 3. 一个能区分三者的反例

两条序列长度为 1 和 3。第一条的 token loss 为 2，第二条全为 0。逐条平均得到 $(2+0)/2=1$，全批 token 平均得到 $2/4=0.5$，固定 $H=4$ 得到 $2/8=0.25$。若每条单独放一个 micro-batch，分别取 mean 再平均会误算成 1。

在同一批、相同 mask 和相同分子下，后两种梯度仅相差正因子 $N/(BH)$。但 $N$ 随采样而变。举例，两个等概率批次的标量梯度和分别是 $+1,-1$，长度分别是 1、3。先除长度再取期望得到 $(1-1/3)/2=1/3$，用共同常数除则期望为 0。不能从单批同向推出跨批无偏。

## 4. verl 的实际参数

按 [verl 1ec15fed 的 agg_loss](https://github.com/verl-project/verl/blob/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3/verl/trainer/ppo/core_algos.py#L1140-L1204) 静态核对。配置键为 `actor_rollout_ref.actor.loss_agg_mode`，实现还要看调用方传入的全局计数。

| 模式 | 梯度按 DP 平均后对应的目标 |
|---|---|
| `seq-mean-token-mean` | 每条按有效长度平均，再按有效序列数平均 |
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

[Dr.GRPO 论文 `3](https://arxiv.org/html/2503.20783v1) · [DAPO 论文 `3](https://arxiv.org/html/2503.14476v1)

---
相关: [[整体目录#79. GRPO 体系|GRPO体系]] | [[GRPO]] | [[DrGRPO]] | [[DAPO]] | [[REINFORCE]] | [[整体目录#13. Policy Gradient体系|policy gradient]] | [[advantage function]] | [[整体目录#86. reward 工程|reward工程]] | [[value network]] | [[baseline]] | [[variance reduction]] | [[PPO clipped objective]] | [[RLHF (PPO)]] | [[importance sampling与off-policy correction]] | [[rollout train reference logprob一致性]]
