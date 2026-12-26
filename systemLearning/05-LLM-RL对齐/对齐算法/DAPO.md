# DAPO

> **所属章节**: [[整体目录#17. 对齐算法|对齐算法]]
> **所属模块**: [[整体目录#五、LLM RL（RLHF / RLAIF）|05-LLM-RL对齐]]

> **论文全文翻译**: [[论文全文翻译/DAPO论文全文中文翻译]]
> **动态采样系统对照**: [[17-RL训推一体框架/采样工程/DAPO动态采样与AsyncFlow实现对照]]

## 1. 一句话定义

DAPO 在 [[GRPO]] 的组内相对奖励基础上，分别调整策略比裁剪、题组筛选、损失归一化和超长回答奖励。四处改动要分开核对。

## 2. 先看一组样本

同一题采 4 条回答，二元正确性为 $[1,0,0,0]$，组均值为 0.25。减均值后为 $[0.75,-0.25,-0.25,-0.25]$。若按总体标准差 $\sqrt{3}/4$ 标准化，第一条优势为 $\sqrt{3}$，可超过 1。全对或全错时，单靠正确性无法区分组内回答。

## 3. 核心概念详解

### 3.1 总目标

对保留组中的第 $i$ 条回答、第 $t$ 个有效 token，令 $r_{it}$ 为新策略概率除以采样策略概率，$A_i$ 为组内标准化奖励。令 $c_{it}$ 为 $r_{it}$ 裁到 $[1-\epsilon_l,1+\epsilon_h]$ 的值。取两种收益中较小者，汇总后按有效 token 数平均，最大化

$$
J=\frac{\sum_i\sum_{t=1}^{L_i}\min(r_{it}A_i,c_{it}A_i)}{\sum_i L_i}.
$$

### 3.2 Trick 1 — Clip-Higher：解耦上下裁剪，治熵坍塌

论文设 $\epsilon_l=0.20,\epsilon_h=0.28$。正优势时，$r>1.28$ 后这一项进入平台。负优势时，$r<0.80$ 后进入平台。其他样本仍能通过共享参数改变该位置的概率。

若旧概率为 0.01，正优势的平台起点由 0.012 移到 0.0128。若旧概率为 0.9，概率最多为 1，比值最多 $1/0.9\approx1.11$，连 1.20 都到不了。[[PPO clipped objective]] 调整目标的激励范围，[[梯度裁剪]] 在反向后限制梯度。

### 3.3 Dynamic Sampling

用正确性筛选时，组大小 $G$、答对数 $k$ 应满足 $0<k<G$。若按带长度惩罚的总奖励筛选，即使全错也可能有差异。先看过滤指标，再看优势使用的奖励。

> [!note] 解答：Timely rollout、prompt-group、dynamic sampling、pre-filter、post-filter、replay 和 refill 怎么区分？
> **prompt-group** 是同一题的一组回答。**dynamic sampling** 按有效组数决定是否继续采，**refill** 补足缺口。**pre-filter / post-filter** 需要指明相对哪个阶段做判断，指标可用时间决定最早过滤点。**replay** 涉及已有数据的再次使用，新生成一轮叫补采。Timely rollout 的具体时序、能否跨版本复用，要查对应系统的队列与版本规则。论文没有规定这些接口。

### 3.4 Token-Level Policy Gradient Loss

长度分别为 2 和 8 的两条回答，逐序列平均时各占一半系数总量。全批按有效 token 平均时分别占 20% 和 80%。梯度还取决于各位置的方向和优势，见 [[token-level与sequence-level objective]]。

### 3.5 Overlong Reward Shaping

屏蔽截断样本的 loss 和追加软惩罚是两种不同操作。以硬上限 20480、缓冲区 4096 为例，前 16384 个 token 无长度惩罚，之后线性下降，在上限处为 $-1$。长度 18432 已走过一半缓冲区，奖励加 $-0.5$。

## 4. 工程核对

在 [verl 1ec15fed 的 actor 配置](https://github.com/verl-project/verl/blob/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3/verl/trainer/config/actor/actor.yaml) 中核对 `actor_rollout_ref.actor` 下的 `clip_ratio_low`、`clip_ratio_high` 和 `loss_agg_mode`。要对应上文需核对最终生效值为 0.20、0.28 和 `token-mean`。只改这三个字段还缺采样与奖励逻辑。

## 5. 代码示例

Python 3 标准库，模拟按整组补采。一次输入是一轮候选，输出按组计数。预算最后一轮若已凑满，仍应成功返回。

```python
def collect(rounds, target, group_size):
    kept = []
    for batch in rounds:
        for group in batch:
            if len(group) != group_size:
                raise ValueError("incomplete group")
            if 0 < sum(group) < group_size:
                kept.append(group)
                if len(kept) == target:
                    return kept
    raise RuntimeError("insufficient valid groups")

rounds = [[[1, 1], [1, 0]], [[0, 0], [0, 1]]]
assert collect(rounds, 2, 2) == [[1, 0], [0, 1]]
```

## 6. 排查顺序

记录候选组数、有效组比例、补采轮数、总生成 token、实际训练 token 和等待时间。保留组数稳定时，补采仍可能增加耗时。在 [[asynchronous training]] 中还要记录行为策略版本和旧 logprob，排查 [[训推不一致]]。队列与分组实现见 [[DAPO动态采样与AsyncFlow实现对照]]。

## 7. 论文实验口径

[DAPO v1 `4 与表 1](https://arxiv.org/html/2503.14476v1) 报告 Qwen2.5-32B 在 AIME 2024 的 avg@32 为 50 分。每次 rollout 的目标为 512 个 prompt，每题 16 条，共 8192 条回答。按每个 mini-batch 512 条计算，一遍对应 16 次更新。论文使用 AdamW，学习率 $10^{-6}$，前 20 个 rollout step 线性 warmup。这里引用论文结果，未复跑训练。

---
相关: [[RLHF (PPO)]]、[[GRPO]]、verl、[[训推不一致]]、[[asynchronous training]]、[[rollout worker]]、[[整体目录]]
