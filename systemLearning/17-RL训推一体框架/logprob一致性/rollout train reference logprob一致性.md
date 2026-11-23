# rollout train reference logprob一致性

> **所属章节**：[[整体目录#83. logprob 一致性|logprob 一致性]]
> **所属模块**：[[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **所属小节**：§83
> **别名**：rollout-train-ref logp parity / 行为策略、近端策略、当前策略与参考策略

## 1. 一句话定义

RL 训练中的 logprob 一致性要求先对齐**同一 token、前缀、掩码、策略版本和概率口径**，再比较两套引擎的数值。同一训练批次涉及不同策略，概率差在 PPO 裁剪、rollout 修正和 reference KL 中各有含义。

## 2. 为什么需要它（动机与背景）

一条已采样 token 的行为概率来自采样时的策略。学习器可以用当前或批次开始时的权重在同一前缀上重算概率。两次计算的差可能来自引擎、权重版本或采样规则。只有取得相同输入、权重与概率口径的对照，才能把残差归到 [[训推不一致|训推引擎差异]]。

## 3. 核心概念详解

### 3.1 三端 logp 的数据流

| 策略 | 常见字段 | 何时得到 | 用途 |
|---|---|---|---|
| 行为策略 $q=\pi_{\text{rollout}}$ | `rollout_log_probs` | rollout 生成 token 时记录 | 描述数据实际由哪一分布采出，供采样修正 |
| 近端策略 $p_0=\pi_{\text{old}}$ | `old_log_probs` | 学习器对这批样本做一次固定参考前向，bypass 模式则复用行为概率 | PPO 裁剪的分母 |
| 当前策略 $p_\theta=\pi_\theta$ | 当前前向的 `log_prob` | 每个优化 mini-batch 前向时计算 | PPO 比率的分子和梯度来源 |
| 参考策略 $p_{\text{ref}}$ | `ref_log_prob` | 参考模型在同样本上前向 | 训练启用 reference KL 时提供正则项锚点 |

字段名称随版本变化。定位 bug 时先追**值从哪次前向来**，再看字段名。上表的近端策略与参考策略是两个作用不同的锚点。

### 3.4 衡量指标

在相同权重、token 对齐和掩码下，用逐 token $\Delta=\log p-\log q$ 计算有符号均值、绝对差分位数和最大值。Pearson 可作趋势辅助，它在 $\log p=\log q+c$ 时可以等于 1，而比率仍统一偏移到 $e^c$。词表 KL 要么拿到完整条件分布，要么使用带采样分布说明的估计量。阈值应按相同模型、dtype、负载和采样设置建立基线。详见 [[训推不一致#3.2 怎么衡量训推不一致（指标体系）|指标与误区]]。

### 3.5 分离引擎差异与版本漂移

对学到的近端策略 $p_0$ 和真实行为策略 $q$，若能用学习器按行为版本重算同口径的 $\tilde q$，那么
$\log p_0-\log q=(\log p_0-\log\tilde q)+(\log\tilde q-\log q)$。
第一段比较同一学习引擎上的版本差，第二段比较同版本的引擎差。采样规则也不同时，应再单独对照温度、top-k/top-p 截断与概率归一化。路由日志问题见 [[R3 rollout routing replay]]。

### 3.6 选择修正位置

| 手段 | 解决的问题 | 边界 |
|---|---|---|
| 对齐输入、采样口径、权重与精度 | 排除配置差异 | 相同 dtype 仍可能有算子或归约顺序差异 |
| 学习器重算近端 logprob | 固定 PPO 裁剪锚点 | 样本仍来自 $q$，额外的行为分布修正由配置决定 |
| R3 路由回放 | 对齐 MoE 的专家选择 | 算子、权重版本与采样分布仍需分别检查 |
| IS 截断 / 样本 mask | 限制高方差比率或剔除极端样本 | 调整了估计量，要同时观察保留比例和数据覆盖 |

### 3.7 两类比率

对同一有效 token，先用 $w=p_0/q$ 描述行为分布到近端策略的变化，再用 $r=p_\theta/p_0$ 度量当前策略离近端策略多远。两项的差别在于**哪一段概率漂移进入 PPO 裁剪**。工程实现见 [[rollout correction与IS weight]]。

## 4. 数学原理 / 公式

### 4.1 从 logprob 得到比率

对同一个 $(s,a)$，把共同的 $p_0(a\mid s)$ 约掉，得到

$$
\underbrace{\exp(\log p_0-\log q)}_{w}\cdot
\underbrace{\exp(\log p_\theta-\log p_0)}_{r}
=\exp(\log p_\theta-\log q).
$$

这个代数恒等式要求各项有定义。应用截断、mask 或 PPO 的 $\min$ 后，两种写法通常产生不同的梯度。把 $q$ 理解为实际采样分布时，若 top-k/top-p 给某动作赋零概率而目标分布在该动作上为正，仅靠采到的 token 无法恢复这一部分期望。

### 4.2 哪一侧真的被 PPO clip

最大化的逐 token 目标为 $L=\min(rA,\operatorname{clip}(r,1-\epsilon,1+\epsilon)A)$。当 $A>0$，$L=A\min(r,1+\epsilon)$，因此**上侧**饱和。当 $A<0$，乘以负数翻转大小关系，$L=A\max(r,1-\epsilon)$，因此**下侧**饱和。若 $\epsilon=0.2,\ r=0.75$，$A=1$ 时 $L=0.75$，$A=-1$ 时 $L=-0.8$。 [PPO 原论文](https://arxiv.org/abs/1707.06347)

### 4.3 reference KL 的方向与采样口径

若 $a$ 确实采自 $p_\theta(\cdot\mid s)$，$\log p_\theta(a\mid s)-\log p_{\text{ref}}(a\mid s)$ 的期望等于 $D_{\rm KL}(p_\theta\Vert p_{\text{ref}})$。对于从行为策略 $q$ 采到的 token，直接平均同一个 logprob 差通常是 $q$ 下的另一个期望，需要说明修正方式。监控时先区分 **当前策略对 reference 的 KL** 和 **当前策略对近端策略的漂移指标**。

## 5. 代码示例（可选）

只用标准库，验证同一个当前策略与行为策略的比值可以拆成两项，且裁剪结果依赖 advantage 的符号。

```python
from math import exp, isclose, log


def ppo_surrogate(ratio, advantage, epsilon=0.2):
    clipped_ratio = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)


log_behavior, log_old, log_current = map(log, (0.40, 0.50, 0.375))
sample_weight = exp(log_old - log_behavior)
ppo_ratio = exp(log_current - log_old)
assert isclose(sample_weight * ppo_ratio, exp(log_current - log_behavior))
assert isclose(ppo_surrogate(ppo_ratio, 1), 0.75)
assert isclose(ppo_surrogate(ppo_ratio, -1), -0.8)
```

## 6. 与其他知识点的关系

- 同版本数值排查见 [[训推不一致]]，方法对比见 [[训练推理不一致TIM技术综述]]。
- PPO 裁剪原理见 [[PPO clipped objective]]，行为分布变化见 [[importance sampling与off-policy correction]]、[[Decoupled PPO]]。
- MoE 路由与异步策略版本分别见 [[R3 rollout routing replay]]、[[stale policy problem]]。

## 7. 常见误区与易错点

- **用参考模型当 PPO 分母。** reference 提供正则锚点，PPO 分母使用近端策略。
- **看到比率偏离 1 就归因为引擎。** 先对齐策略版本、token、采样变换及 mask。
- **把重算后的锚点当成真实行为分布。** 重算得到 $p_0$，数据仍由 rollout 侧的 $q$ 产生。
- **只看 Pearson 和 clip fraction。** Pearson 对平移不敏感，clip fraction 还依赖 advantage 符号、clip 区间和当前策略的位置。

## 8. 延伸细节

### 8.1 recompute 策略的工程实现

verl 的 decoupled 模式为同批训练样本重算并固定 $p_0$，用 $p_\theta/p_0$ 做 PPO 裁剪，并可按配置使用 $p_0/q$ 做采样修正。bypass 模式复用 rollout logprob 作为近端锚点，省略这次前向。bypass 的 PPO-clip 损失直接用 $p_\theta/q$，REINFORCE 实现可显式计算并截断采样权重。 [verl 的模式和数学定义](https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html)

### 8.2 定位数值差的操作顺序

1. 固定 checkpoint 和请求，按前缀、位置和有效 response token 对齐张量。
2. 比较同版本、同采样口径下的选中 token logprob。另行记录 MoE 专家 ID、精度与量化配置。
3. 在异步链路独立记录样本生成版本、近端锚点版本与优化步。部分 rollout 跨版本时，版本粒度跟随实际生成过程。
4. 使用 [[RLHF训练监控指标详解]] 区分 logprob 差、PPO clip fraction 和 reference KL，并按序列长度、策略年龄分桶。

### 8.3 和投机解码的关系

标准的精确拒绝采样在各步骤使用正确概率时保留 target 的输出分布，draft 质量主要影响接受率。采样器近似、采样后概率记录口径及权重版本仍需单独核验。见 [[投机解码原论文精读]]、[[verl-SpeCo]]。 [投机解码原论文](https://arxiv.org/abs/2211.17192)

---

相关：[[训推不一致]] · [[rollout correction与IS weight]] · [[训练推理不一致TIM技术综述]]
