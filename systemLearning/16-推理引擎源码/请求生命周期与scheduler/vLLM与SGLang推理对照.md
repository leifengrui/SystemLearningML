# vLLM与SGLang推理对照

> **所属章节** [[整体目录#68. 请求生命周期与 scheduler|请求生命周期与scheduler]]
> **所属模块** [[整体目录#十六、推理引擎源码|16-推理引擎源码]]

同一个请求进入服务，沿三件事读源码。**哪一轮被选中，哪些 token 能跳过重算，训练换权后怎样避免读到旧 KV。** 这里按 [verl v0.10.0 的镜像记录](https://github.com/verl-project/verl/blob/v0.10.0/docker/README.md#L231) 选 vLLM v0.24.0 和 SGLang v0.5.12，讨论普通文本、单引擎、本地前缀缓存。[[vLLM scheduler]] 使用另一个版本，行号以本页为准。

## 1. 一轮调度先看什么

| 检查点 | vLLM V1 | SGLang |
|---|---|---|
| 已有请求 | [Scheduler.schedule](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/core/sched/scheduler.py#L379-L465) 先给 running 请求分配本轮可推进的 token。长提示也可以处于 running | [get_next_batch_to_run](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/scheduler.py#L2309-L2363) 处理上轮结果，将尚未完成分块预填的请求留出，避免提前进入正常 decode |
| 新请求与解码 | 还有预算且满足准入条件时再检查 [waiting 队列](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/core/sched/scheduler.py#L568-L640)。分配受 token、并发、KV 空间等约束 | [预填与运行批次选择](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/scheduler.py#L2374-L2437) 会尝试构造新 prefill 批次，无合适新批次时可推进 running batch。是否混合执行还要看实际配置 |
| 前缀定位 | [KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/core/kv_cache_manager.py#L184-L212) 查找最长可复用块前缀，[BlockPool](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/core/block_pool.py#L183-L202) 按块哈希与缓存组定位物理块 | [RadixCache.match_prefix](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/mem_cache/radix_cache.py#L330-L375) 在树上匹配最长可复用前缀，返回 KV 索引和树节点。页大小大于 1 时按页对齐 |

[[PagedAttention]] 关注物理布局，[[Radix Tree prefix cache]] 关注如何找到共享前缀。二者解决的问题不同，树索引同样可以指向分页存储。

## 2. 算例：重复请求为何仍要 prefill

假设两条长度均为 80 的请求，前 50 个 token ID 完全相同，KV 均已驻留、可读且隔离标识一致。用 16 个 token 的完整块或页时，可复用 $16\lfloor50/16\rfloor=48$ 个位置。剩余 32 个位置包括 2 个相同但未对齐的 token。

若整个 80 个位置都匹配，vLLM 上述路径为了得到最后位置的 logits，令最大命中长度为 $80-1=79$。按 16 对齐得到 64，仍要重算 16 个位置。SGLang 的 `match_prefix` 只说明**交给它的键**如何对齐。判断完整请求时，还要看上游传入多少个 token，不能直接拿树匹配长度推断端到端 TTFT。

## 3. verl 换权时追哪条链

`actor_rollout_ref.rollout.name` 决定 [Replica](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/replica.py#L418-L446) 和 [ServerAdapter](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/base.py#L139-L145) 的选择。是否同卡、在什么时点暂停、能否与训练重叠由 [[V1 async trainer]] 和 checkpoint 后端共同决定。

- **vLLM**。[同卡适配器](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/vllm_rollout/vllm_rollout.py#L236-L270) 启动 IPC 接收，通过分桶发送权重，等待接收端完成后清理 KV，再设置可用的版本号。另有 [原生权重更新协议](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/worker/gpu_worker.py#L983-L1009)。使用外部 KV 时另查 [reset 或 salt](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1070-L1097)，本地清理不等于外部缓存也已失效。
- **SGLang**。[普通全量更新路径](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/sglang_rollout/sglang_rollout.py#L364-L396) 分桶传递命名张量，由 server TP leader 刷新缓存并按需写版本。[引擎更新接口](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/scheduler_update_weights_mixin.py#L42-L98) 还区分不同来源及 `flush_cache` 开关。增量传输要追到最后一桶，不能看到首桶返回就认为整套权重已可用。

## 4. 用三个排障问题自测

1. **相同问题第二次更慢**。能否对比最终 token ID、模板、路由到的副本、缓存命中位置数与排队时间？命中主要减少重复前缀计算，队列等待仍可抬高 [[TTFT与TPOT|TTFT]]。
2. **长提示进来后短请求卡顿**。能否找出出问题的迭代，记录 prefill 与 decode 的实际 token 数、KV 余量、抢占及 [[ITL]]？固定请求分布与到达率，只改一项分块或调度预算，再看 [[goodput]]。
3. **换权后输出像旧版本**。能否按副本对应发送完成、接收完成、缓存失效、恢复接单和轨迹版本？用同权重冷缓存作对照，固定输入与采样参数，再比较首位置 logits 或 logprob。仅凭生成文本相同无法判定换权失败。

本页为标签源码走读与手算，三个问题是实机验证方法，未测两套引擎的性能。

---
相关: [[请求生命周期]]、[[KV block manager]]、[[chunked prefill]]、[[RL权重同步]]、[[trainer与rollout引擎组合]]
