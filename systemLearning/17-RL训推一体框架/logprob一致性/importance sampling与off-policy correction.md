# importance sampling与off-policy correction

> **所属章节**: [[整体目录#83. logprob 一致性|logprob一致性]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名** IS / 重要性采样 / 离策略修正

## 1. 从一个偏硬币的例子理解重要性采样

行为分布 $q$ 抽到正面的概率是 0.2，目标分布 $p$ 是 0.5。每次正面得 1 分，反面得 0 分。直接平均行为样本，期望是 0.2。把正面权重改成 $0.5/0.2=2.5$，反面改成 $0.5/0.8=0.625$，加权得分的期望变为 0.5。

对离散变量，只要 $p(x)>0$ 的地方都有 $q(x)>0$，就有

$$
\mathbb E_q[w f]=\sum_{x:q(x)>0}q(x)\frac{p(x)}{q(x)}f(x)=\mathbb E_p[f],\qquad w=p/q.
$$

普通 IS 用样本数作分母。改用权重和作分母是自归一化 IS，有限样本一般有偏。很少见的事件若带有极大权重，估计可能很不稳定，因为二阶矩里含有 $p(x)^2 f(x)^2/q(x)$。

## 2. 一条 LLM 轨迹里有几个比率

给定同一前缀 $h_t$ 和已采 token $a_t$，记实际行为分布为 $q$，本轮优化锚点为 $p_0$，当前训练策略为 $p_\theta$。以下概率都以 $h_t$ 为条件。

| 比率 | 核对的问题 |
|---|---|
| $p_0(a_t)/q(a_t)$ | 生成数据和本轮锚点之间有多大偏差 |
| $p_\theta(a_t)/p_0(a_t)$ | 优化期间当前策略相对锚点移动了多少 |
| $p_\theta(a_t)/q(a_t)$ | 前两项相乘，要求动作、前缀、概率口径一致且中间分母非零 |

若同一 token 的三个概率依次为 0.2、0.3、0.33，则前两项分别为 1.5、1.1，总比率为 1.65。拿 1.1 判断生成偏差会漏掉第一段。引入裁剪、归一化或拒绝采样后，不能再把两阶段处理随意折成一个比率。用于 KL 的 reference 又是另一条分布。

## 3. 实际训练怎样处理

### 3.1 先确定样本空间

在固定 prompt 和相同环境转移下，完整回答的概率比是所有采样动作条件概率比的乘积。若只对某个 token 乘局部比率，校正的是给定前缀的动作分布，前缀本身仍来自旧分布。工具返回的文本通常属于环境输入，不应当作策略采样动作。

### 3.2 检查覆盖性

行为策略若用了 top-k、top-p 或硬约束，即使温度为正也可能删掉目标策略有概率的动作。未被采到的部分无法靠重加权补回。另查服务输出的是原始模型 logprob 还是采样变换后的 logprob。

### 3.3 检查数值与 mask

先求 logprob 差。序列比率先对有效动作求和再取指数。长序列仍有溢出风险，记录截断前 log 比率分位数。区分为零的奖励、被 mask 的 token 和因异常未上报的概率。

### 3.4 区分三种裁剪

- **截断 IS** 给权重设上限。硬币例子中上限为 2 时，期望降为 0.4。较小的极端贡献伴随偏差。
- **PPO** 取 $\min(r A,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A)$。当 $A>0$ 时限制比率过大带来的收益，$A<0$ 时限制比率过小带来的收益。另一侧仍可能有梯度，不能据此断言参数更新幅度受到硬约束。
- **V-trace** 用截断权重修正 TD 残差，另用迹系数控制未来残差向当前传播的程度。常见形式为 $v_s=V_s+\sum_{t=s}^{s+n-1}\gamma^{t-s}(\prod_{i=s}^{t-1}c_i)\rho_t(r_t+\gamma V_{t+1}-V_t)$，终止处停止自举。这里 $\rho_t$ 和 $c_t$ 分别由目标对行为的比率截断得到。见 [IMPALA](https://arxiv.org/abs/1802.01561) 和 [PPO](https://arxiv.org/abs/1707.06347)。

### 3.5 核对 verl v0.10.0

[修正入口](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/rollout_corr_helper.py#L863-L913) 用 `old_log_prob - rollout_log_prob`，整批无有效 token 时显式报错。可分别算权重和拒绝 mask。[权重实现](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/rollout_corr_helper.py#L603-L665) 中单上限做截断，双边阈值路径把区间外权重置零，随后将修正权重从计算图分离。具体是否调用、是否重算 old logprob 要看配置。PPO 目标里当前策略的概率仍需要梯度。

### 3.6 观察权重是否集中

对非负权重，常用 $\mathrm{ESS}=(\sum w_i)^2/\sum w_i^2$ 描述集中程度。全零时无定义。记录裁剪前后 ESS、有效样本数、组内被拒比例和奖励分布。相邻 token 高度相关，token 级 ESS 不能当作独立轨迹数。

### 3.7 版本差与引擎差

同一前缀上，跨版本的 logprob 差等于各次更新的变化量之和。增减可能互相抵消。发布间隔也限制不了排队和多轮工具调用耗时。先固定同版参数和采样口径复核 [[rollout train reference logprob一致性]]，再按实际生成版本分桶。跨版本续跑要保留每段行为概率，单个批次版本号不够。

## 4. 最小复算

```python
from math import isclose

q = [0.2, 0.8]
p = [0.5, 0.5]
reward = [1, 0]
w = [target / behavior for target, behavior in zip(p, q)]
def expected(weights):
    return sum(prob * weight * value for prob, weight, value in zip(q, weights, reward))

assert isclose(expected(w), 0.5)
assert isclose(expected([min(x, 2) for x in w]), 0.4)
assert isclose((0.3 / 0.2) * (0.33 / 0.3), 1.65)
```

---
相关: [[PPO clipped objective]] · [[RL权重同步]] · [[V1 async trainer]] · [[stale policy problem]]
