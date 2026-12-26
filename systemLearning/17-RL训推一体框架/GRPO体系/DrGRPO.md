# DrGRPO

> **所属章节**: [[整体目录#79. GRPO 体系|GRPO体系]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名**: Dr. GRPO / GRPO Done Right / 去 std 与长度偏差的 GRPO
> **难度**: 高（需懂 [[GRPO]]、[[token-level与sequence-level objective]]、[[advantage function]]、[[baseline]]、[[整体目录#13. Policy Gradient体系|policy gradient]]）


## 1. 一句话定义

**Dr.GRPO** 保留 [[GRPO]] 的组内相对奖励，去掉两处重加权。计算优势时只减组均值，聚合策略损失时用固定长度常数代替每条回答自己的长度。

## 2. 两个改动分别影响什么

- **问题之间**。同题采样 $G$ 次，奖励为 $R_i$，组均值为 $\bar R$。原来 $(R_i-\bar R)/(\sigma_R+\epsilon)$ 会随组内离散程度调整尺度。改成 $A_i=R_i-\bar R$ 后，同样的奖励差不再因组标准差小而放大。全组同分时两者均为零。
- **回答之间**。逐条除以实际长度 $L_i$ 时，其他条件相同，短回答每个位置的权重更大。固定分母后，长回答有更多位置参与求和。实际梯度还取决于优势符号、裁剪状态和各位置梯度方向。

## 3. 目标与实现

令 $r_{it}$ 为当前策略相对采样策略的 token 概率比，$c_{it}$ 为它在 $[1-\epsilon,1+\epsilon]$ 内的截断值。只看策略项，按 [[PPO clipped objective]] 取保守值，对有效位置求和再除以组大小和固定长度预算 $H$，得到最大化目标

$$
J=\frac{1}{GH}\sum_{i=1}^{G}\sum_{t=1}^{L_i}\min(r_{it}A_i,c_{it}A_i).
$$

用优化器最小化时对 $J$ 取负号。[[DAPO]] 的分母是当前批的有效 token 总数。两者在长度变化时有不同的跨批缩放，算例见 [[token-level与sequence-level objective]]。

## 4. “无偏”需要哪些前提

固定同一道题，假定 $G>1$ 条回答独立同分布、on-policy，不做裁剪、过滤、标准差归一化或多轮复用。令 $s_i=\nabla\log\pi(o_i|q)$。因为 $\mathbb E[s_i]=0$，对 $j\ne i$ 有 $\mathbb E[s_i R_j]=0$。组均值仍含自己的 $R_i/G$，所以在固定长度缩放之前

$$
\mathbb E[s_i(R_i-\bar R)]
=\mathbb E[s_iR_i]-\frac1G\mathbb E[s_iR_i]
=(1-1/G)\mathbb E[s_iR_i].
$$

$G=8$ 时系数为 0.875。[[RLOO]] 用其他 $G-1$ 条的均值作 baseline，可消去这个因子。这个推导只讨论 baseline，不能保证完整的裁剪目标严格无偏。

## 5. CPU 自测

Python 3，枚举两次独立采样，动作来自概率为 0.5 的 Bernoulli 策略，奖励等于动作。对 logit 的 score 为 $a-0.5$。

```python
from itertools import product

pairs = list(product((0, 1), repeat=2))
def estimate(baseline):
    return sum((a - 0.5) * (a - baseline(a, b))
               for a, b in pairs) / len(pairs)

assert estimate(lambda a, b: 0) == 0.25
assert estimate(lambda a, b: (a + b) / 2) == 0.125
assert estimate(lambda a, b: b) == 0.25
```

## 6. 复核训练配置

[verl 1ec15fed](https://github.com/verl-project/verl/tree/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3/verl/trainer/config) 中，先查 `algorithm.norm_adv_by_std_in_grpo`，再查 actor 的 `loss_agg_mode` 和 `loss_scale_factor`。用 `seq-mean-token-sum-norm` 模拟固定长度分母时，显式指定 $H$，并核对实际传入聚合函数的值。仅关闭标准差归一化只完成一半。

## 7. 实验结论的范围

[论文 `3 与实验表](https://arxiv.org/html/2503.20783v1) 报告了错误回答长度增长减缓的现象，Oat-Zero-7B 在 AIME 2024 上为 43.3%。这是整套训练配方的结果。自行比较时固定数据和采样预算，分开记录正确与错误回答长度、截断率、有效 token 数和准确率。

[作者训练代码](https://github.com/sail-sg/understand-r1-zero)

---
相关: [[整体目录#79. GRPO 体系|GRPO体系]] | [[GRPO]] | [[token-level与sequence-level objective]] | [[DAPO]] | [[RLOO]] | [[REINFORCE]] | [[baseline]] | [[advantage function]] | [[variance reduction]] | [[PPO clipped objective]] | [[整体目录#13. Policy Gradient体系|policy gradient]] | [[importance sampling与off-policy correction]] | [[KL penalty与KL control]]
