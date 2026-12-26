# vLLM scheduler

> **所属章节**: [[整体目录#68. 请求生命周期与 scheduler|请求生命周期与scheduler]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: vLLM scheduler / iteration 调度 / running 与 waiting 队列 / 调度器 / vLLM 调度循环
> **难度**: 中高（需懂 [[请求生命周期]] + [[KV block manager]] + [[continuous batching]] + [[chunked prefill]] + [[cache eviction与swap offload]]）

## 1. 一句话定义

**调度器每轮决定哪些请求推进多少 token，并为它们申请 KV 空间。** vLLM v0.36.0 V1 统一计算待处理的 token 数。处于 `RUNNING` 的请求也可能还在做分块 prefill。

## 2. 一轮调度怎么读

以普通自回归文本生成为例，先忽略投机解码、异步占位和外部 KV 传输。

1. **算需求**。从 prompt 与已确认输出的 token 总数减去 `num_computed_tokens`。正常 decode 常差 1，长 prompt 和抢占后的请求可能差很多。
2. **先看 running**。逐个应用分块限制和本轮剩余 token 预算，再调用 `KVCacheManager.allocate_slots`。尾块有空位时，追加 token 可能完全不需要新块。
3. **分配失败时处理抢占**。普通 FCFS 分支从 running 队尾选请求。priority 分支按 `(priority, arrival_time)` 取最大值，数值越大优先级越低，同级里越晚到越先让位。被抢占请求释放 KV 引用，重置计算进度并重新排队。
4. **接纳 waiting**。本轮发生抢占时跳过常规 waiting 调度。否则还要看运行请求数上限、token 预算、前缀命中和 KV 余量。新请求拿不到空间可以继续等待。
5. **交给执行端**。`SchedulerOutput` 包含各请求本轮 token 数和块分配等信息。[[worker与executor]] 和 [[model runner]] 执行模型，调度器再据返回结果更新请求。异步调度允许多轮工作重叠。

## 3. 一轮能装下多少

假设预算为 8 个输入 token，A、B 各需解码一步，C 还剩 10 个 prompt token。若按 A、B、C 的顺序调度，允许分块且 KV 足够，A 和 B 各取 1，C 取 6，还剩 4 个 prompt token 留到后续轮次。C 已进入 running，这一轮还不能产生首个输出。

| 观测 | 优先检查 |
|---|---|
| 还有 KV 空间，仍有请求排队 | 本轮 token 预算、运行请求数上限、等待语法编译或远端 KV |
| 抢占增加，输出间隔变长 | 活动序列长度、可用 KV 块和恢复时重算量 |
| 调大每轮预算，首 token 变快但流式输出变慢 | 同一轮混入的 prefill 工作量和单步耗时 |

`SchedulerConfig.policy` 提供 `fcfs`（默认）和 `priority`。调度顺序会影响 [[TTFT与TPOT]]，达标率要按实际负载统计。与 [[Megatron Core目录与执行链路|Megatron 训练 step]] 相比，这里每轮都可以改变参与的请求集合。

## 4. 内容来源

静态核对 vLLM v0.36.0 的 [Scheduler.schedule](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L806)、[_preempt_request](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L2048) 和 [SchedulerConfig](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py#L201)。旧路径 `vllm/core/scheduler.py` 与 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) 适合追溯早期设计。

---
相关: [[整体目录#68. 请求生命周期与 scheduler|请求生命周期与scheduler]] | [[请求生命周期]] | [[KV block manager]] | [[continuous batching]] | [[continuous batching的调度实现]] | [[chunked prefill]] | [[cache eviction与swap offload]] | [[autoregressive decoding]] | [[worker与executor]] | [[model runner]] | [[dynamic batching]] | [[Radix Tree prefix cache]]
