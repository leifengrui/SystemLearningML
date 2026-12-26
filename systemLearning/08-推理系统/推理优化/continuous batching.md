# continuous batching

> **所属章节**: [[整体目录#25. 推理优化|推理优化]]
> **所属模块**: [[整体目录#八、推理系统（Inference System）|08-推理系统]]
> **别名** 连续批处理 / 迭代级调度 / iteration-level batching

## 1. 哪些请求能参加下一轮

**连续批处理**允许生成结束的请求退出，其他请求继续执行，同时让等待请求在后续调度轮次加入。[[dynamic batching]] 讨论单次执行前如何凑批。两套机制可以出现在同一个系统。

> [!note] 解答：什么是 slot（执行槽）？
> slot 是示意并发上限的逻辑位置。请求仍需记录进度、采样状态与 KV 映射。空出一个 slot 后，只有队列中有合适请求、token 预算和 KV 空间都足够，才可能补位。slot 与 CUDA stream 没有一一对应关系。

## 2. 四个位置，六条请求

设 A 至 F 同时到达，依次需要 4、1、3、2、3、2 轮。为看清补位，假设每轮每条活跃请求完成一个输出，忽略 prefill、抢占和轮次耗时差异。

| 轮次 | 固定批次，等整批结束再开下一批 | 连续批处理 |
|---|---|---|
| 1 | A B C D | A B C D |
| 2 | A C D | A E C D |
| 3 | A C | A E C F |
| 4 | A | A E F |
| 5 | E F | 已结束 |
| 6 | E F | 已结束 |
| 7 | E | 已结束 |

第一轮 B 结束，第二轮 E 补位。第二轮 D 结束，第三轮 F 补位。若只有 A 至 D，后面无人可补，两种策略都需 4 轮。这说明收益依赖等待队列，不能把 $7/4$ 直接当作真机加速比。

Python 3 标准库，比较同一批请求的轮数。

```python
from collections import deque

def rounds(lengths, capacity=4, continuous=True):
    assert capacity > 0 and all(n > 0 for n in lengths)
    waiting, live, steps = deque(lengths), [], 0
    while waiting or live:
        if continuous or not live:
            while waiting and len(live) < capacity:
                live.append(waiting.popleft())
        live = [n - 1 for n in live if n > 1]
        steps += 1
    return steps

jobs = [4, 1, 3, 2, 3, 2]
assert rounds(jobs, continuous=False) == 7
assert rounds(jobs) == 4
assert rounds(jobs[:4]) == rounds(jobs[:4], continuous=False) == 4
```

## 3. 真实调度还要算哪些预算

[Orca](https://www.usenix.org/conference/osdi22/presentation/yu) 以迭代为调度粒度。实际引擎还要检查并发上限、每轮 token 预算、可用 KV 块和优先级。[[PagedAttention]] 有助于按需分配 KV 块，连续批处理本身不要求某一种内存布局。

> [!note] 解答：分块预填如何影响时间？
> 假设本轮有 512 个 token 预算，优先给 32 条普通 decode 各 1 个位置，尚余 480。新来的 960 token 提示在无缓存命中、无其他竞争时，最早也要两轮预填。常规自回归模型须处理完完整提示才能生成首 token。
>
> 分块让已有请求有机会继续出流，可能减小 [[ITL]]。长提示自己的首 token 可能更晚。块太小还会增加调度次数，收益应对照 [[TTFT与TPOT]] 和 [[goodput]] 实测。

## 4. 有人排队却没有补位

- **并发数低、每轮 token 预算已满**。检查是否在处理长提示。按轮记录 prefill 和 decode 位置数。
- **预算还有余量、KV 块紧张**。检查上下文分布、抢占和重算。即使物理显存已预分配，KV 池内也可能没有可用块。
- **两项都空闲**。检查请求是否已进入可调度队列，是否在等分词、媒体特征、外部 KV 或上游批次。

实现入口见 [[continuous batching的调度实现]]、[[vLLM scheduler]] 和 [vLLM 优化文档](https://docs.vllm.ai/en/latest/configuration/optimization/)。具体抢占和优先级规则按部署版本核对。

---
相关: [[整体目录#25. 推理优化|推理优化]] | [[KV cache management]] | [[dynamic batching]] | [[batching tradeoff]] | [[GPU utilization]]
