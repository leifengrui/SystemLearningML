# KV block manager

> **所属章节**: [[整体目录#67. block manager|block manager]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: KV block manager / block allocator / block table / 引用计数 / free list / KV 内存分配器
> **难度**: 中（需懂 [[PagedAttention]] + [[KV cache]] + OS 内存管理）

## 1. 一句话定义

**KVCacheManager** 给请求分配和释放 KV 块，**BlockPool** 维护物理块的引用和复用顺序。[[PagedAttention]] 通过 block table 把逻辑页映射到物理块，连续的 token 可以落在不同位置。

## 2. 一块 KV 什么时候能复用

以 vLLM v0.36.0 V1 的普通全注意力、开启自动前缀缓存（APC）为例。

| 动作 | 块 42 的引用数 | 块 42 的去向 |
|---|---|---|
| A 写满一个块并建立前缀索引 | 1 | A 的第 0 页 |
| B 命中同一完整前缀块 | 2 | A、B 共享第 0 页，后续不同 token 写各自的块 |
| A 结束或被抢占 | 1 | B 仍在读，不能覆盖 |
| B 释放 | 0 | 进入空闲队列，哈希索引仍可命中 |
| C 在覆盖前命中 | 1 | 通过 touch 从空闲队列移除，再次被引用 |

若先被分给无关请求，旧哈希映射会失效。**空闲表示可分配，缓存命中表示内容仍可用**，同一块可以同时满足两者。普通 APC 共享完整块，分叉无需复制所有共享页。写时复制只在允许共享可写尾块、且某个分支要改写它时才有必要。

在这个版本中，未缓存的空闲块优先复用，普通缓存块放到队尾，特殊释放路径可指定优先驱逐。块的复用顺序与 [[vLLM scheduler]] 选择被抢占请求的顺序分开维护。

## 3. 单卡容量与增量

设单卡有 $L$ 层，每层本地有 $H$ 个 KV 头，头维度 $D$，每个元素 $b$ 字节，每块容纳 $B$ 个 token。按各层形状相同的全注意力估算，单层一个 token 的 K 和 V 共 $2HDb$ 字节。乘本地层数和块长得到一份跨层逻辑块的成本。

$$
M_{\rm block}=2LHDbB,\qquad
N_{\rm raw}=\left\lfloor\frac{M_{\rm pool}}{M_{\rm block}}\right\rfloor
$$

取 $L=32,H=8,D=128,b=2,B=16$，每个 token 占 128 KiB，每块 2 MiB，8 GiB 池理论容纳 4096 块。实际可分配数还要扣除保留块、对齐等开销。混合注意力、滑窗和 MLA 需要按实际各组布局计算。

已存 $n$ 个 token，再写入 $k$ 个。忽略共享和预留，前后块数相减即新增块数。

$$
\Delta N=\left\lceil\frac{n+k}{B}\right\rceil-\left\lceil\frac nB\right\rceil
$$

块长 16 时，15 → 16 不新增块，16 → 17 新增 1 块。多个请求共享前缀时按物理块去重。若所有请求等长、无共享，每个请求占 $\lceil n/B\rceil$ 块，用可分配块数整除该值才得到这一假设下的容量上限。

## 4. 内容来源

静态核对 vLLM v0.36.0 的 [KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py#L317) 和 [BlockPool](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/block_pool.py#L702)。[APC 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) 解释哈希命中与引用计数，[原论文](https://arxiv.org/abs/2309.06180) 展示了写时复制。

---
相关: [[整体目录#67. block manager|block manager]] | [[PagedAttention]] | [[KV cache]] | [[KV cache management]] | [[cache eviction与swap offload]] | [[vLLM scheduler]] | [[Radix Tree prefix cache]] | [[continuous batching的调度实现]] | [[请求生命周期]] | [[GPU内存层级]] | [[autoregressive decoding]]
