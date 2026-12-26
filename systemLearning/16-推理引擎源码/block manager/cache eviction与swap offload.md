# cache eviction与swap offload

> **所属章节**: [[整体目录#67. block manager|block manager]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: cache eviction与swap offload / KV 驱逐与换出 / LRU KV / CPU swap / KV offload / KV 溢出
> **难度**: 中（需懂 [[KV block manager]] + [[vLLM scheduler]] + OS swap + [[GPU内存层级]]）

## 1. 一句话定义

**驱逐针对缓存块，抢占针对运行中的请求，卸载改变 KV 的存储位置。** 三者可以独立发生。以下按 vLLM v0.36.0 V1 说明。

| 操作 | 触发与作用 | 恢复时的代价 |
|---|---|---|
| 缓存驱逐 eviction | 空闲块重新分配给其他内容，原哈希映射失效 | 后续相同前缀可能需要重算 |
| 请求抢占 preemption | running 申请 KV 空间失败时，调度器可暂停请求、释放引用并重新排队 | 排队，重建未命中的 KV |
| KV 卸载 offload | 单独配置后端，将 KV 保存到 CPU 等位置以备复用 | 占用额外容量，加载需要带宽 |

[[KV block manager]] 的空闲缓存块可按近似 LRU 顺序复用。[[vLLM scheduler]] 选择让位的请求时看 running 队尾或显式优先级。前者操作的块已经没有活跃引用，后者会改变请求的计算进度。

## 2. 被抢占后算哪些 token

假设 prompt 长 128，已生成并确认 33 个 token。恢复时有 161 个已知 token。若前 144 个 token 的 KV 可复用，还有 17 个要送入模型，才能获得下一个 token 的 logits。若全部未命中，需处理 161 个，**已确认的输出也参与前向，但不重新采样这些输出**。

普通全注意力 APC 按完整块复用，并为获取 logits 至少留出最后一个 token。若已知长度恰好 160、块长 16，即使缓存中存了 160 个 token，本地最多复用 144 个，仍要处理最后一整块。[[chunked prefill]] 可以把工作分散到多轮。

## 3. 比较重算与卸载

一份 $M$ 字节的 KV 若完整传出再传回，分别用两个方向的有效带宽计算耗时。忽略固定开销、传输重叠和压缩，串行往返时间约为

$$
T_{\rm transfer} \approx \frac{M}{\beta_{\rm out}} + \frac{M}{\beta_{\rm in}}.
$$

两向均为 20 GiB/s 时，1 GiB 往返约 100 ms。若 CPU 已有副本，恢复只付传回成本。比较时测量相同前缀命中长度、相同并发下的实际重算时间和未被计算遮蔽的传输时间。

V1 的 `CacheConfig.kv_offloading_size` 以 GiB 计，TP 大于 1 时为各 TP rank 总量，默认 `None`。`kv_offloading_backend` 可选 `native` 或 `lmcache`。不能从旧版 `--swap-space` 推断 V1 抢占时会把请求换到 CPU。

## 4. 内容来源

静态核对 vLLM v0.36.0 的 [CacheConfig](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py#L433)、[抢占路径](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L2048) 和 [前缀命中上限](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py#L347)。[原论文](https://arxiv.org/abs/2309.06180) 介绍早期交换与重算的取舍。

---
相关: [[整体目录#67. block manager|block manager]] | [[KV block manager]] | [[vLLM scheduler]] | [[请求生命周期]] | [[KV cache]] | [[KV cache management]] | [[GPU内存层级]] | [[chunked prefill]] | [[Radix Tree prefix cache]] | [[gradient checkpointing]]
