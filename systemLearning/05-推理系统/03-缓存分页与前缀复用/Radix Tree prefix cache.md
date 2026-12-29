# Radix Tree prefix cache

> **所属章节**: [[整体目录#5.3 缓存分页与前缀复用|缓存分页与前缀复用]]
> **所属模块**: [[整体目录#五、推理系统|05-推理系统]]
> **别名**: Radix Tree prefix cache / RadixAttention / SGLang 前缀树缓存 / 前缀复用树 / 自动 prefix caching
> **难度**: 中高（需懂 [[PagedAttention]] + [[KV block manager]] + [[prefix caching]] + [[KV cache]] + 数据结构 Radix Tree）


## 1. 一句话定义

**Radix Tree prefix cache** 用压缩前缀树索引已经计算的 KV。请求沿树查找可复用的 token 前缀，只为剩余部分执行 prefill。[[prefix caching]] 讲通用机制，本篇以 SGLang 的 RadixCache 为例。

> [!note] 先分清两个长度
> 输入共享的 token 数决定理论上限。实际可复用长度还受缓存是否驻留、缓存键是否一致、页大小和请求可查询长度限制。

## 2. 为什么需要它（动机与背景）

### 2.1 前缀复用的普遍性

LLM serving 多请求常共享前缀：
- system prompt（"You are a helpful assistant..."）每请求都有
- few-shot examples（相同的几个示例）
- RAG context（相同的检索文档）
重算这些前缀的 prefill 浪费算力（相同输入算相同 KV）。

### 2.2 复用前缀 KV

前缀的 KV 已算过（在 cache）。新请求若前缀匹配，直接复用（不重算 prefill）。省算力 + 降 TTFT。是 prefix caching 的核心。

### 2.3 完整块与尾部

以 vLLM 的完整块哈希路径为例。两个请求共享 37 个 token，块大小为 16，且前两个完整块仍在缓存中。可以复用前 32 个 token，余下 5 个需要重算。尾部不足一块不影响前两个块的命中。

### 2.4 SGLang 的页对齐

SGLang 的 RadixCache 在查询时按页对齐键，沿树匹配时也传入页大小。若其他条件相同，页大小为 16 时，上例同样最多复用 32 个 token。页大小为 1 时，单看对齐条件可复用 37 个。仅凭索引类型无法判断命中率。

### 2.5 核对生效配置

回放前记录实际引擎版本、是否启用缓存、块或页大小、可用缓存容量和冷启动状态。比较时固定请求顺序和模型版本。

## 3. 核心概念详解

### 3.1 Radix Tree 结构

```
Radix Tree (压缩前缀树):
  root
  ├── "System: You are" -> [KV block 42, refcount=3]  (3 请求共享)
  │   ├── "a helpful assistant" -> [block 7, refcount=2]
  │   │   ├── "Question A" -> [block 103, refcount=1]  (req A 独有)
  │   │   └── "Question B" -> [block 88, refcount=1]   (req B 独有)
  │   └── "an evil assistant" -> [block 9, refcount=1] (req C 分叉)
  ...
每边 = token 子串, 每节点 = 该前缀的 KV block
```

图中用文本表示 token 子串，用块号代指对应的 KV 位置。一个节点可覆盖多个页。分叉时继续共享已有前缀，新增后缀分别分配空间。

### 3.2 最长公共前缀匹配

```
新请求 "System: You are a helpful assistant. Question C":
  沿树匹配:
    root -> "System: You are" (命中, block 42)
    -> "a helpful assistant" (命中, block 7)
    -> "Question C" (不命中, 新节点)
  复用 block 42 + 7 (前缀 KV 已算, 不重算)
  只算 "Question C" 的新 KV (新 block)
```

沿树匹配最长公共前缀。命中复用（不重算 prefill）。只算新部分。

### 3.3 KV block 复用

```
命中前缀的 KV block:
  直接指向 (block table 引用 block 42, 7)
  不重算 prefill (省算力)
  refcount 增 (共享)
```

复用 = block table 指向已有 block。不重算。省算力 + 降 TTFT。

### 3.4 copy-on-write（分叉）

```
共享 "System: You are a helpful assistant" (block 42, 7, refcount=2)
req A: "...Question A" (分叉, block 103)
req B: "...Question B" (分叉, block 88)
分叉处 (Question 出现):
  共享前缀不变 (block 42, 7 继续共享)
  分叉后的新 token 各自新 block (103, 88)
  若某请求修改共享前缀 (不常见, 如 in-place 编辑):
    copy-on-write (copy 新 block, 原块 refcount-1)
```

分叉后的新 token 各自新 block。共享前缀不变。copy-on-write 仅在修改共享前缀时（罕见）。详见 [[KV block manager]]。

### 3.5 LRU 驱逐

```
显存满:
从未被锁定的叶节点中挑选最久未访问者
  释放对应 KV，删除节点
  若父节点成为未锁定的叶节点，将其加入候选集
```

这里假设使用 LRU。请求释放引用后，缓存仍能服务后续请求。详见 [[cache eviction与swap offload]]。

### 3.6 vs vLLM block-hash

| 维度 | vLLM 完整块哈希 | SGLang RadixCache |
|---|---|---|
| 查找方式 | 由父块哈希、当前块 token 等构造缓存键 | 逐段匹配压缩前缀树的边 |
| 对齐单位 | 完整块 | KV 页 |
| 核对收益 | 记录实际复用 token 数和 TTFT | 同一负载、同一计时口径下比较 |

### 3.7 与 PagedAttention 的关系

RadixAttention 建在 [[PagedAttention]] 之上（底层仍用 paged KV block）。RadixTree 是逻辑层（前缀索引），PagedAttention 是物理层（非连续 block）。两者叠加：物理非连续 + 逻辑前缀复用。

### 3.8 树的更新

```
新请求来:
  匹配最长前缀 (复用)
  新部分加新节点 (边=新子串, 节点=新 block)
请求走:
  释放路径上的锁引用，未锁定的叶节点成为驱逐候选
显存满:
  LRU 选 victim 节点, 回收 block, 删节点
```

树动态更新（匹配/加节点/删节点）。是活的数据结构。


## 4. 数学原理 / 公式

### 4.1 前缀复用的省算力

设输入共有 $L$ 个 token，实际复用 $M$ 个。只看一个 $d\times d$ 的线性投影，每个 token 做约 $d^2$ 次乘加，一次乘加按两次浮点运算计。该投影节省的计算量约为 $2Ld^2-2(L-M)d^2=2Md^2$。整层还包含其他投影和注意力计算，不能直接套用该结果。

### 4.2 TTFT 如何变化

剩余的 $L-M$ 个 token 做注意力时仍需读取此前的 KV。缓存查找、排队和调度也会影响首字时间。用同一批请求分别测冷缓存和热缓存，按输入长度与命中长度分桶比较 [[TTFT与TPOT]]。

### 4.3 RadixTree 匹配复杂度

$$T_{\text{match}} = O(L) \quad (L = \text{请求 token 数, 沿树遍历})$$

线性匹配（沿树走）。高效。

### 4.4 LRU 的驱逐

$$\text{victim} = \arg\min_{\text{node}} \text{last\_access\_time}(\text{node})$$

上式的候选集合仅包含未锁定的可驱逐叶节点。若集合为空，当前无法从树中驱逐。


## 5. 代码示例（可选）

### 5.1 SGLang RadixAttention

以下两段为流程示意，未运行服务。真实请求是否命中需从引擎指标确认。

```python
from sglang import Engine
engine = Engine(model="...")  # RadixAttention 默认开, 零配置
# 多请求共享前缀自动复用
out1 = engine.generate("System: You are... Question A")
out2 = engine.generate("System: You are... Question B")  # 前缀复用, 不重算
```

### 5.2 RadixTree 概念

```python
class RadixNode:
    tokens: list         # 该边的 token 子串
    kv_blocks: list      # 该前缀的 KV block
    refcount: int        # 引用数
    children: dict       # 子节点 (按下一 token)

def match_and_insert(root, tokens):
    # 沿树匹配最长前缀
    node, matched = longest_prefix_match(root, tokens)
    # 复用 matched 的 KV block
    # 新部分 (tokens[matched:]) 加新节点
    ...
```


## 6. 与其他知识点的关系

- **上游（依赖）**: [[prefix caching]]（概念）、[[PagedAttention]]（物理层非连续 block）、[[KV block manager]]（block 管理 + 引用计数）、[[KV cache]]、[[cache eviction与swap offload]]（LRU 驱逐）、[[chunked prefill]]（前缀复用减 prefill 量）。
- **下游（应用）**: SGLang serving 引擎、多请求共享前缀场景（system prompt/few-shot/RAG）、RLHF rollout（前缀复用提生成吞吐）、API 服务（前缀缓存降成本）。
- **对比 / 易混**:
  - **RadixTree 与 vLLM block-hash** 分别用树和哈希索引前缀，实际复用量受各自页或块边界限制。

  - **RadixTree vs [[PagedAttention]]**：前者是逻辑层（前缀索引复用），后者是物理层（非连续 block）。两者叠加（SGLang 都用）。
  - **[[prefix caching]]** 是通用机制，RadixTree 是实现前缀查找的一种索引。
  - **RadixTree vs [[continuous batching的调度实现]]**：前者是前缀复用（避重算），后者是 batch 动态进出（提利用率）。正交（可都开，SGLang 都开）。


## 7. 常见误区与易错点

> [!warning] 误区 1：RadixAttention 是新 attention 算法
> 不是。attention 的数学不变。RadixAttention 改的是 **KV cache 的复用索引**（RadixTree 前缀匹配）。是存储/工程优化，不是算法创新。

> [!warning] 误区 2：RadixTree 完全无对齐损失
> 页大小大于 1 时，共享前缀末尾不足一页的部分仍可能需要重算。

> [!warning] 误区 3：前缀复用免一切 prefill
> 只免**共享前缀**的 prefill。新部分（请求独有）仍需算。前缀长则省多，前缀短则省少。

> [!warning] 误区 4：共享 block 可修改
> 共享前缀 block 被多请求指向。修改（如 in-place 编辑）需 copy-on-write（copy 新 block），否则破坏其他请求 KV。引用计数管理。

> [!warning] 误区 5：RadixTree 不驱逐
> 显存满时 LRU 驱逐最近最少用的前缀节点。是显存管理。不驱逐会 OOM。

> [!warning] 误区 6：vLLM 不能/默认不开 prefix caching
> vLLM 也支持前缀缓存。默认行为和可用选项需要按具体版本、模型和启动配置核对。

> [!warning] 误区 7：weight sync 后 prefix cache 仍有效
> RLHF 中权重更新后，旧前缀 KV 失效（不同权重算不同 KV）。需失效 prefix cache（否则 staleness + TIM）。详见 [[weight sync mechanism]] 与 [[训推不一致]]。


## 8. 延伸细节

### 8.1 如何验证收益

把同一批请求按共享前缀分组，并保留原始到达时间。分别记录复用 token 占输入 token 的比例、排队时间、TTFT 分位数与达标吞吐。缓存命中率上升时，若排队也变长，单看 prefill 时间会高估收益。

### 8.2 跨引擎比较

对比不同引擎会同时改变调度器、算子和缓存管理。先在各引擎内单独比较缓存开关的收益，再比较整体服务。

### 8.3 RLHF 中的 staleness

RLHF 训练中权重更新，旧 prefix cache 的 KV 失效（新权重算不同 KV）。需失效 cache（weight sync 后）。否则 staleness + 训推不一致（TIM）。详见 [[weight sync mechanism]] 与 [[训推不一致]]。

### 8.4 内容来源

[SGLang RadixCache 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) 中，沿 `page_aligned`、`match_prefix`、`dec_lock_ref` 与 `evict` 核对对齐和驱逐。完整块缓存参见 [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)。这两处链接跟随主线更新，复现实验时记录具体提交。与 [[prefix caching]]、[[PagedAttention]] 对照阅读。


---
相关: [[整体目录#5.3 缓存分页与前缀复用|Prefix Cache]] | [[prefix caching]] | [[PagedAttention]] | [[KV block manager]] | [[cache eviction与swap offload]] | [[KV cache]] | [[chunked prefill]] | [[continuous batching的调度实现]] | [[vLLM scheduler]] | [[weight sync mechanism]] | [[训推不一致]]
