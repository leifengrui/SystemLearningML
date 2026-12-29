# goodput

> **所属章节**: [[整体目录#5.2 请求生命周期与服务指标|请求生命周期与服务指标]]
> **所属模块**: [[整体目录#五、推理系统|05-推理系统]]
> **别名**: goodput / 有效吞吐 / SLO 约束吞吐 / goodput throughput / 有效 QPS

**请求 goodput** 衡量一个时间窗内每秒完成多少条达标请求。**输出 token goodput** 衡量这些达标请求每秒合计交付多少输出 token。两项分别用于请求容量与输出成本核算。

## 1. 三种容易混淆的口径

| 名称 | 如何计算 |
|---|---|
| [vLLM v0.36.0 bench serve](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py) | 对成功请求逐条核对已配置的 ttft、tpot、e2el 上限（毫秒，含等号），全部通过的请求数除以测量秒数 |
| 本文的输出 token goodput | 对每条合格请求累加实际输出长度，再除以同一时间窗。单独计算，不从请求达标比例推算 |
| [DistServe 的每 GPU goodput](https://arxiv.org/html/2401.09670v1) | 在给定服务目标和达标率要求下，每 GPU 能承载的最大请求速率。需要扫描负载，单次压测无法证明容量上限 |

逐请求达标和窗口级服务目标（SLO）要分别报告。若目标是“所有尝试中至少 99% 同时满足两个时延阈值”，失败、超时都留在分母。单独两个 [[P99延迟]] 无法还原联合达标率。

## 2. 同一批请求算吞吐和成本

沿用 [[TTFT与TPOT]] 的 10 秒合成窗口。5 次尝试，4 条成功，1 条超时。成功输出 $3+5+8+1=17$ 个 token。先要求 TTFT ≤ 300 ms、TPOT ≤ 40 ms，再加一条产品规则，最大 [[ITL]] ≤ 80 ms。

| 统计条件 | 请求 | 请求数/秒 | 输出 token/秒 |
|---|---|---:|---:|
| 成功完成 | A、B、C、D | 0.4 | 1.7 |
| 同时满足 TTFT、TPOT | A、B、D | 0.3 | 0.9 |
| 再限制最大停顿 | A、D | 0.2 | 0.4 |

C 首 token 太慢，B 有 110 ms 的停顿。D 只有一个输出，无后续间隔，本文免检后续速度。vLLM 该版本将单 token 请求排除在 TPOT 分布外，计算请求 goodput 时 TPOT 按 0 处理。最大停顿是此处额外的产品规则。

第二行对全部尝试的达标率是 $3/5$，对成功请求则为 $3/4$。请求 goodput 可用 $0.4\times3/4=0.3$ 复核。直接拿 $1.7\times3/4$ 算达标 token/s 会高估，因为被剔除的 C 恰好最长。

假设两张卡全程计费，每卡每小时 3.6 元，仅为算例。10 秒卡费 $2\times3.6\times10/3600=0.02$ 元。分摊到第二行，每条达标请求约 0.0067 元，每千个合格输出 token 约 $0.02\times1000/9=2.22$ 元。加入停顿限制后变成 0.01 元和 5 元。零达标时单位成本无定义。

## 3. CPU 复算

Python 3 标准库。时间以 ms 计，假设逐 token 到达。用断言复核单 token、超时、边界等号、长输出超时延和短暂停顿。

```python
from math import isclose

rows = {"A": [100, 140, 180], "B": [200, 210, 220, 330, 340],
        "C": list(range(500, 641, 20)), "D": [200], "E": []}
seconds = 10
cost = 2 * 3.6 * seconds / 3600
ok, good, smooth = {}, {}, {}
gaps = []
for key, times in rows.items():
    if not times:
        continue
    ok[key] = len(times)
    itl = [b - a for a, b in zip(times, times[1:])]
    gaps.extend(itl)
    tpot = sum(itl) / len(itl) if itl else None
    if times[0] <= 300 and (tpot is None or tpot <= 40):
        good[key] = len(times)
        if max(itl, default=0) <= 80:
            smooth[key] = len(times)

assert (len(gaps), sum(gaps), max(gaps)) == (13, 360, 110)
assert set(good) == {"A", "B", "D"} and set(smooth) == {"A", "D"}
assert [sum(x.values()) for x in (ok, good, smooth)] == [17, 9, 4]
assert isclose(cost * 1000 / sum(smooth.values()), 5)
for group in (ok, good, smooth):
    print(len(group) / seconds, sum(group.values()) / seconds)
```

## 4. 线上比较要固定什么

1. 固定模型和引擎版本、采样参数、输入与输出长度分布、到达过程、前缀复用和预热方式。区分固定到达速率与固定并发。对跨窗口请求、取消、重试和计费时段使用相同规则。
2. 每个负载点记录发送数、完成数、失败数、排队变化、TTFT、TPOT、最长停顿和两类 goodput。同步记录 [[vLLM scheduler]] 的 token 预算、命中与抢占情况。若队列持续增长，短窗完成速率不足以证明稳态容量。
3. 扫描 [[batching tradeoff]] 与 [[PD分离]] 的资源配比。预填、解码池分别按实际卡时计费，再合并网络、CPU 等费用。增加并发未必提高达标产出，按同一约束比较单位成本。
4. 稳态下，累计每条请求的停留时间等于在途请求数曲线下面积（长窗口忽略边界项）。两边除以窗口长度，得到 Little 定律 $L=\lambda W$。这里是平均在途数、吞吐和平均停留时间，不能把 P99 阈值代入反推最大可持续速率。

延伸对照见 [Sarathi-Serve](https://arxiv.org/abs/2403.02310)、[DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671) 与 [流式 SLO 和 smooth goodput](https://arxiv.org/abs/2410.14257)。

---
相关: [[整体目录#5.2 请求生命周期与服务指标|推理性能指标]] | [[TTFT与TPOT]] | [[ITL]] | [[P99延迟]] | [[batching tradeoff]] | [[continuous batching的调度实现]] | [[vLLM scheduler]] | [[PD分离]] | [[KV block manager]] | [[chunked prefill]] | [[GPU utilization]] | [[memory bandwidth]]
