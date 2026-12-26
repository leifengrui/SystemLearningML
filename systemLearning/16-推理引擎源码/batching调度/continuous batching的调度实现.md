# continuous batching的调度实现

> **所属章节**: [[整体目录#69. batching 调度实现|batching调度]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: continuous batching 的调度实现 / iteration batching / vLLM V1 调度实现 / 动态拼批实现 / 连续批调度源码
> **难度**: 中高（需懂 [[continuous batching]] + [[vLLM scheduler]] + [[PagedAttention]] + [[chunked prefill]] + [[请求生命周期]]）

## 1. 一句话定义

**连续批处理允许每轮改变请求集合和各请求的计算量。** 看 vLLM v0.36.0 V1 的 `SchedulerOutput`，可以直接回答三个问题。谁本轮获得计算，算多少 token，哪些请求已经结束。

## 2. 从调度结果还原两轮工作

假设每轮最多调度 8 个 token，KV 和请求数上限均允许。A、B 各需要解码一步，C 的 prompt 有 10 个 token，D 的 prompt 有 3 个 token。开启分块预填，无前缀命中和投机解码。

| 轮次 | 各请求本轮输入 token 数 | 轮末结果 |
|---|---|---|
| 1 | A 取 1，B 取 1，C 取 6 | A 结束，B 继续，C 还剩 4，D 等待 |
| 2 | B 取 1，C 取 4，D 取 3 | C、D 都处理完 prompt，可以各采样首个输出 |

两轮都处理 8 个 token，第一轮只有 A、B 能产生输出。**调度 token 数、请求数和生成 token 数分别统计**。在 [[rollout worker]] 测 [[sampling throughput]] 时，若把 prefill 也计作生成，会高估采样速度。

## 3. 对照 SchedulerOutput

| 字段 | 怎么读 |
|---|---|
| `num_scheduled_tokens` | 请求 ID 到本轮工作量的映射，第二轮为 B、C、D 分别分配 1、4、3 |
| `total_num_scheduled_tokens` | 上一行求和，受本轮调度预算约束 |
| `scheduled_new_reqs`、`scheduled_cached_reqs` | 分别传输新请求资料和可复用执行端已有状态的更新。cached 不能直接解读为 KV 前缀命中 |
| `finished_req_ids` | 通知执行端释放已结束请求的状态 |

[[PagedAttention]] 解决 KV 物理分配与寻址，[[Radix Tree prefix cache]] 说明另一种前缀检索方式。是否能动态替换请求由调度过程决定。实际是否有 padding、排队以及吞吐收益，还要看执行后端、负载和资源限制。

## 4. 内容来源

静态核对 vLLM v0.36.0 的 [SchedulerOutput](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/output.py#L265) 和 [预算检查](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L1854)。迭代级调度的背景见 Orca，KV 分页设计见 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

---
相关: [[整体目录#69. batching 调度实现|batching调度]] | [[continuous batching]] | [[vLLM scheduler]] | [[PagedAttention]] | [[chunked prefill]] | [[请求生命周期]] | [[KV block manager]] | [[autoregressive decoding]] | [[dynamic batching]] | [[batching tradeoff]] | [[Radix Tree prefix cache]] | [[sampling throughput]]
