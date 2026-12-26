# chunked prefill

> **所属章节**: [[整体目录#69. batching 调度实现|batching调度]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: chunked prefill / 分块预填 / prefill 切块 / prefill chunk scheduling / 混合 prefill+decode batch
> **难度**: 中（需懂 [[vLLM scheduler]] + [[continuous batching]] + [[autoregressive decoding]] + [[PagedAttention]]）

## 1. 一句话定义

**分块预填把一个请求的 prompt 分到多轮处理，允许其他请求在其间继续 decode。** 对普通因果语言模型，最后一个 prompt token 的隐藏状态依赖完整前缀。前面的块只积累 KV，处理完最后一块后才能从对应的 logits 采样首个输出。

## 2. 首块结束时谁能拿到输出

沿用 [[continuous batching的调度实现]] 的例子。每轮预算 8 个 token，A、B 各解码一步，C 有 10 个未计算的 prompt token。第一轮 C 能用 6 个，第二轮再用 4 个。第一轮结束后 A、B 可以继续输出，C 仍在等待首 token。

若 C 到达后排队 5 ms，两轮各耗时 12、9 ms，忽略通信、采样和轮间空隙，C 的 TTFT 约为 $5+12+9=26$ ms。第一轮完成的 17 ms 处只处理了 C 的部分 prompt。[[prefix caching]] 能减少实际待处理的前缀长度，两者可以同时使用。

## 3. 块大小由什么决定

vLLM v0.36.0 V1 的引擎参数未显式指定 `enable_chunked_prefill` 时，会根据模型是否支持来决定，并可能受后续兼容性检查影响。调参时查看最终生效的配置。

- `max_num_batched_tokens` 限制单轮处理总量。`max_num_scheduled_tokens` 可单独限制调度器下发量。还有其他请求时，单个 prompt 只能分到剩余预算的一部分。
- `long_prefill_token_threshold` 可限制长 prompt 单轮推进量。该版本仅在启用分块且有多个符合条件的请求时应用这一阈值，默认值 0 表示不额外限制。
- KV 的 `block_size` 描述存储粒度。prefill chunk 描述一次调度的工作量，两者可因对齐约束关联，不能把 512 当作固定默认块长。

缩小每轮预填量可能改善已有请求的输出间隔，也可能让长请求跨越更多轮。用相同到达序列和长度分布比较 [[TTFT与TPOT]]、尾部 [[ITL]]、吞吐及抢占率。[[PD分离]] 还涉及不同执行资源间的 KV 传输，需另算传输开销。

## 4. 内容来源

静态核对 vLLM v0.36.0 的 [默认开关](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py#L3158)、[配置定义](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py#L48) 和 [有效阈值](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L3488)。[官方调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/) 讨论 TTFT 与 ITL 的取舍。

---
相关: [[整体目录#69. batching 调度实现|batching调度]] | [[vLLM scheduler]] | [[continuous batching]] | [[continuous batching的调度实现]] | [[autoregressive decoding]] | [[PagedAttention]] | [[KV block manager]] | [[PD分离]] | [[prefix caching]] | [[TTFT与TPOT]]
