# prefix caching

> **所属章节**: [[整体目录#25. 推理优化|推理优化]]
> **所属模块**: [[整体目录#八、推理系统（Inference System）|08-推理系统]]
> **别名**: prefix caching / 前缀缓存 / Automatic Prefix Caching (APC) / prompt caching

**前缀缓存**让新请求复用先前算好的公共前缀 KV，减少重复 prefill。它不复用上次生成的答案。处理新后缀和后续 decode 时，注意力仍需访问相应的历史 KV。

## 1. 使用者各自要做什么

> [!note] 解答：直接调 API 就行吗？训推框架开发者需要感知吗？
> - API 用户先看模型的自动缓存与显式断点规则。固定的系统提示、工具定义和文档放前面，动态问题放后面。以 [OpenAI Responses 的缓存说明](https://developers.openai.com/api/docs/guides/prompt-caching) 为例，可从 `usage.input_tokens_details.cached_tokens` 核对复用量。计费和保留时长随服务与模型变化。
> - 自部署时核对实际启用配置、分词模板、块大小和请求路由。同样的前缀若落到另一份独立缓存上，仍可能重算。
> - 做训推框架时还要处理权重版本、LoRA、图像输入和租户隔离。[[RL权重同步]] 后，旧 KV 若依赖已变更的权重，需要失效或隔离，再放行新请求。

## 2. 相同文本为何可能没命中

自回归模型中，同一个 token 受到此前上下文的影响。只有模型状态、位置与前缀内容兼容才可复用。两段提示只在中间一句不同，即便结尾完全相同，通常也只能命中到第一个差异位置。

[vLLM v0.36.0 的 APC 设计](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/design/prefix_caching.md) 以父块哈希、当前块 token ID 和额外上下文标识构成查找依据。额外字段可含 LoRA ID、多模态内容哈希与请求级 `cache_salt`。相同占位符不保证对应同一张图片。隔离不同信任域时，盐值应由可信服务管理。

SGLang 的 RadixAttention 用基数树组织前缀。其 [RadixKey.match 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) 也考虑 `page_size` 对齐，不能仅凭数据结构就断言任意长度都能复用。

## 3. 对齐与末 token 重算

假设普通全注意力、单一块大小 $B$、完整块复用，已驻留的兼容公共前缀长度为 $C$，新 prompt 长度为 $L>0$。在 [vLLM v0.36.0 本地 get_computed_blocks 路径](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py) 中，取首个生成 token 的 logits 至少需要重算最后一个输入 token。因此先把可命中长度限制到 $L-1$，再只保留完整块。

$$
H=B\left\lfloor\frac{\min(C,L-1)}{B}\right\rfloor,\qquad R=L-H.
$$

这里 $H$ 是可复用的 token 数上界，$R$ 是至少要重新处理的输入数。块被驱逐、特殊注意力布局或额外调度限制都可能减少命中。

```python
# Python 3，CPU。只模拟普通完整块对齐
def split_prefix(common, length, block=16):
    hit = min(common, length - 1) // block * block
    return hit, length - hit

assert split_prefix(3047, 3100) == (3040, 60)  # 7 个公共残余 + 53 个新 token
assert split_prefix(3047, 3047) == (3040, 7)
assert split_prefix(3040, 3040) == (3024, 16)  # 对齐后留下整块重算
```

## 4. 显存与排障

> [!note] 解答：项目一打开就把显存打爆，和 prefix caching 有什么关系？
> 启动时先区分显存占用高和分配失败。若请求尚未到达，先查模型加载、预热、CUDA Graph、KV 池定容及共卡进程。vLLM 的 `--gpu-memory-utilization` 表示实例显存预算，其中还要容纳非 KV 开销，具体路径见 [[GPU utilization]]。仅凭显存读数不能归因于前缀缓存。

共享物理块时多个请求可同时引用同一份 KV。引用数归零后，块可暂时保留内容供复用，也可被重新分配。活跃块占满时需区分调度抢占和 CUDA OOM。诊断时记录空闲块数、活跃序列长度、命中 token、抢占次数及同一时段的显存峰值。

## 5. 如何验证收益

固定模型、输入输出长度分布和到达过程，先跑无共享前缀，再跑冷缓存和已预热的共享前缀。把同一文档的不同问题送到同一实例，比较总命中 token 除以总输入 token、实际处理的输入 token、[[TTFT与TPOT]] 与 [[goodput]]。另做一次仅改变前部时间戳的对照，检查模板是否破坏共享。

命中率高不保证 TTFT 同比例下降。队列、未命中后缀、历史 KV 读取和跨实例传输仍有成本。[[chunked prefill]] 可以继续拆分未命中部分，让正在解码的请求有机会更早被调度。

---
相关: [[整体目录#25. 推理优化|推理优化]] | [[KV cache management]] | [[continuous batching]] | [[batching tradeoff]] | [[sampling throughput]]
