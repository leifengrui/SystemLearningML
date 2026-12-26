# KV cache

> **所属章节**: [[整体目录#7. 推理关键机制|推理关键机制]]
> **所属模块**: [[整体目录#二、Transformer & LLM核心结构|02-Transformer与LLM核心结构]]
> **难度**: 中高级

## 1. 一句话定义

**KV cache（键值缓存）** 保留因果 Transformer 中已处理位置各层的键和值。下一次 [[autoregressive decoding]] 只计算新位置的投影，新查询仍要读取可见历史。它节省历史重算，但占用额外存储。

## 2. 为什么需要它（动机与背景）

[[decoder-only architecture]] 在前缀、权重、位置与注意力规则固定时，旧位置的表示不因追加新 token 而改变。复用它们的 K/V 能避免重复计算。若权重、适配器或位置信息改变，要先确认缓存是否仍有效。

> [!note] 解答：训练时有 KV cache 吗？
>
> 普通预训练和 [[SFT]] 已知完整目标序列，一次前向就能通过 [[causal mask]] 并行计算各位置，通常无需跨步保留生成用的 KV cache。反向传播可能保存部分 K/V 激活，或用 [[gradient checkpointing]] 重算。优化器更新后，旧权重生成的缓存也不能直接用作新权重的精确结果。
>
> RL 训练系统内的 rollout 是生成过程，可以在固定版本的请求中复用缓存。需要区分整个训练作业与其中的梯度更新阶段。参见 [Transformers 缓存说明](https://huggingface.co/docs/transformers/en/cache_explanation)。

> [!note] 解答：KV cache 占多少显存？推理时有 KV cache 吗？
>
> 逐 token 生成通常启用缓存，也可关闭它做全前缀重算对照。一次性对现成回答打分时，通常无需保留后续生成用的缓存。常规全注意力下，每个已缓存位置的逻辑字节数为 $2L n_{\rm kv} d_h b$，推导与多请求变长情况见 [[#4. 数学原理 / 公式]]。
>
> 以下是等宽层配置的容量推算，以每个元素 2 字节、单请求、无共享和无分片为条件。长度用于展示理论占用，不表示具体模型一定支持该上下文。各行头维度均为 128。
>
> | 示例配置 | 层数 | KV 头数 | 每位置 | 4096 位置 | 8192 位置 | 32768 位置 | 131072 位置 |
> |---|---:|---:|---:|---:|---:|---:|---:|
> | MHA | 32 | 32 | 512 KiB | 2 GiB | 4 GiB | 16 GiB | 64 GiB |
> | GQA | 32 | 8 | 128 KiB | 0.5 GiB | 1 GiB | 4 GiB | 16 GiB |
> | GQA | 80 | 8 | 320 KiB | 1.25 GiB | 2.5 GiB | 10 GiB | 40 GiB |
>
> [[#3.4 GQA/MQA 省 cache]] 解释头数的影响。长上下文还可结合 [[#8.1 PagedAttention（vLLM）]]、[[#8.2 KV cache 量化]]、[[#8.3 prefix caching / RADIT]] 和 [[#8.4 sliding window cache]]。

## 3. 核心概念详解

### 3.1 prefill 与 decode 两阶段

1. **Prefill** 处理提示词，在各层写入已处理位置的 K/V，使用最后有效位置的 logits 选出首个回答 token。
2. **Decode** 将上轮选出的 token 送入模型，生成该位置的 K/V，再预测下一个 token。普通单步解码若输入 5 个 token，生成第 3 个回答 token 就停止，只有前两枚回答 token 经历了前向。最后一次采样刚完成时逻辑缓存长度为 $5+2=7$。逐步过程见 [[autoregressive decoding]]。

> [!note] 已展开为独立笔记：[[PD分离]]
> Prefill-Decode Disaggregation 将两个阶段部署在不同实例上，需要传输或共享可复用的历史 K/V。收益取决于负载、通信、调度与尾延迟，见 [[整体目录#八、推理系统（Inference System）|推理系统]]。
>
> > [!warning] 注意"PD"撞名
> > 此处的 PD 指推理阶段分离。[[policy deployment (PD)|Policy Deployment]] 指策略部署。

### 3.2 cache 的内容与结构

每层、每 KV 头、每历史位置存一对 $(K_{l,h,t}, V_{l,h,t})\in\mathbb{R}^{d_h}$。忽略 batch 和物理分块，单条请求的 K、V 各自的逻辑形状为

$$
\text{cache shape}: (L_{\text{layers}},\, n_{\text{kv}},\, n_{\text{seq}},\, d_h)
$$

- $L_{\text{layers}}$：Transformer 层数。
- $n_{\text{kv}}$：**KV 头数**（GQA 共享时少于 Q 头数，见 [[多头注意力]]）。
- $n_{\text{seq}}$：已写入缓存且需要保留的位置数（包括提示词）。
- $d_h$：每头维度。
> [!note] 解答：KV cache 选择性保留/驱逐——依据什么、怎么控制？
> 
> **背景**：长上下文下 KV cache 随序列线性增长（见 [[#4. 数学原理 / 公式]] 显存公式），$n_{\text{seq}}$ 上去后显存爆，于是出现一批"**只保留部分 token 的 K/V，其余驱逐**"的工作（H2O、StreamingLLM、SnapKV、NSA 等）。核心问题就是：**留谁、删谁、依据什么？**
> 
> **判断依据（按什么给 token 打"重要性分"）**：
> 
> | 依据 | 思路 | 代表 | 优点 | 缺点 |
> |---|---|---|---|---|
> | **attention score 累积** | 该 token 被后续 token 关注越多越重要 | **H2O**（Heavy-Hitter Oracle） | 有理论支撑（重击者决定生成） | 需统计历史 attention，开销 |
> | **recency（近期性）** | 越近越可能被关注 | **sliding window** | 实现极简、O(1) | 丢失远距离信息 |
> | **sink + recency** | 保留开头几个 sink token + 最近窗口 | **StreamingLLM** | 稳定注意力分布、可处理较长输入 | 中段全丢，长文档召回差 |
> | **importance 评分** | 综合注意力/范数/信息量打分 | SnapKV、PyramidKV | 更精细 | 实现复杂 |
> | **学习式稀疏** | 模型本身学 token 的保留/压缩 | **DeepSeek NSA**（Native Sparse Attention） | 可联合学习选择规则 | 要改架构、重训 |
> 
> **几个关键直觉**：
> 
> - **attention sink**。某些模型的开头位置会持续获得较高注意力。仅保留最近窗口可能影响输出分布，保留少量开头位置可以缓解这种现象。是否有效应结合具体模型评估。
> - **heavy hitter**：H2O 发现一小部分 token 累积被关注很多（重击者），它们主导生成质量，保留它们、驱逐轻击者，质量损失可控。
> - **recent > remote**：多数任务里近期 token 更相关，但**召回/长文档 QA** 例外——远处的关键事实不能丢，纯 recency 会失败。
> 
> **怎么控制（留几个、何时删）**：
> 
> - **预算 $k$**：每层保留的 token 数（或比例）。$k$ 越小越省显存、质量越降。常按层分配置（PyramidKV：浅层多留、深层少留，因浅层更需细粒度）。
> - **触发条件**：cache 长度达阈值、显存压力、或每个新 token 进来时驱逐一个最不重要的。
> - **驱逐策略**：选 importance 最低的驱逐；被驱逐的 slot 可复用（[[#8.1 PagedAttention（vLLM）]] 的分页让驱逐/复用高效）。
> - **窗口 $w$ + sink 数 $s$**：sliding window 系的两个超参；$w$ 决定保留近期多少，$s$ 决定留开头几个 sink。
> 
> **代价与权衡**：
> 
> - 驱逐会损失远距离信息，**长文档召回、多跳推理、key-value 检索**任务质量可能下降，需单独测试。
> - 越激进的驱逐省越多显存但质量越降，需按任务调（生成式对话可激进，召回任务要保守）。
> - KV 量化减少每个元素字节数，可以和驱逐叠加，但也可能引入精度损失。
> 
> **与跨请求 cache 管理的区别**：本条讲的是**单请求内**按重要性驱逐 token；跨请求的 cache 共享/驱逐（prefix caching 的 LRU、Mooncake 池化的冷热分层）是另一层，见 [[PD分离]] §8.2、[[KV cache management]]。
> 
> 相关：[[#3.5 长上下文的 cache 瓶颈]]、[[#8.1 PagedAttention（vLLM）]]、[[#8.2 KV cache 量化]]、[[#8.4 sliding window cache]]、[[PD分离]]。

### 3.3 与 causal mask 的协同

当一次只处理一个新位置，缓存里只有同一请求合法的历史 K/V 和当前位置时，不存在需要屏蔽的未来位置。若有补齐、静态预分配的空槽、多个请求打包，或一次送入多个候选，则必须按位置及样本边界控制可见性。设历史长度为 $p$，本次第 $i$ 个新位置从 0 编号，标准全因果注意力只能访问 $j\le p+i$。

### 3.4 GQA/MQA 省 cache

KV cache 显存 $\propto n_{\text{kv}}$。[[多头注意力]] 的 GQA/MQA 降低 KV 头数：

- MHA：$n_{\text{kv}}=h$（全头）。
- GQA：$n_{\text{kv}}=g<h$（如 Llama-3 8 头 KV）。
- MQA：$n_{\text{kv}}=1$。

cache 显存按 $n_{\text{kv}}/h$ 缩减。这是 Llama 系选 GQA 的主因之一——长上下文下 KV cache 是大头开销。

### 3.5 长上下文的 cache 瓶颈

全注意力下，每条活跃序列各层的已缓存位置数越多，读写与驻留成本越高。请求排队并伴随抢占时，先查可用物理块、重算次数和活跃长度。若只在 [[RL权重同步]] 时出现内存不足，检查通信、加载、旧权重释放与缓存清理的时间线。还可对比量化、共享或卸载后节省的容量与实际传输开销。

## 4. 数学原理 / 公式

### 算力对比（生成 $n$ 词）

设 $L$ 层、宽度 $d$、固定长度的起始提示，生成 $n$ 个 token。仅看全注意力中查询与键值交互的部分。每步对完整前缀重算时，长度 $t$ 的前缀要计算 $O(Lt^2d)$，累加为 $O(Ln^3d)$。复用缓存后每步只增加一行查询，代价 $O(Ltd)$，累加为 $O(Ln^2d)$。线性投影和 FFN 也从重复处理所有旧位置变为只处理新位置。提示长度不可忽略时，需另外计入 prefill 与历史读取，见 [[autoregressive decoding]]。

### 显存公式

设所有层使用普通全注意力，K、V 的头维度相同。每个 token 每层要保存 $n_{\rm kv}$ 个 KV 头，每头 $d_h$ 个元素，每元素 $b$ 字节。乘上层数 $L$ 以及 K、V 两份，各请求的有效缓存长度 $T_i$ 分别求和。

$$
M_{\rm KV}=2L n_{\rm kv} d_h b\sum_{i=1}^{B} T_i.
$$

当每条请求等长时，求和项就是 $B\,n_{\rm seq}$。若有 32 层、32 个 Q 头、8 个 KV 头、头维度 128，BF16 每元素 2 字节，按 **8 个 KV 头** 计量。

$$
2\times32\times8\times128\times2
=131072\ \text{bytes}=128\ \text{KiB}.
$$

7 个位置需 896 KiB，4096 个位置需 512 MiB，四条互不共享且各有 4096 个位置的请求共需 2 GiB。若改为 32 个 KV 头，单条 4096 位置则占 2 GiB。这些都是逻辑数据量的手算，未测量真实设备峰值。

实际估算单卡峰值还要核对以下因素。

- **模型并行**。按本卡实际持有的层和 KV 头计算。若某些头在不同 rank 上复制，直接将总量除以 TP 会低估。
- **块分配与前缀共享**。[PagedAttention 论文](https://arxiv.org/abs/2309.06180) 介绍将逻辑 KV 块映射到可不连续的物理块。块尾可能没用满，相同前缀也可能复用已有块。四条同题回答不一定对应四份独立的提示词缓存，更不能据此断定一定命中共享。
- **其他占用**。除权重和 KV 池，还有临时激活、算子工作区、通信及权重更新缓冲、运行时预留。估算峰值要看同时存在的分配。引擎预留的 KV 池容量和其中已使用的块要分开统计，不能相加两次。

### cache append 的增量

第 $t$ 步新增 $(K_t,V_t)\in\mathbb{R}^{n_{\text{kv}}\times d_h}$ 每层，append 到 cache 第 $t$ 槽。attention 用 $q_t$ 对 $K_{1..t}$ 算 $\alpha$，加权 $V_{1..t}$ 得输出。

## 5. 代码示例

以下示例使用 PyTorch 2.8.0 CPU，在单头、无填充条件下比较完整因果前向与增量结果。示例为直观起见使用拼接，实际服务常会预分配缓存或使用分页。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CachedAttention(nn.Module):
    """极简 KV cache attention（单头，示意）。"""
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.d = d
    def forward(self, x, cache=None):
        # x: (B, n_new, d)，n_new 在 decode 时=1
        B, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)     # 各 (B,n,d)
        if cache is not None:
            k = torch.cat([cache['k'], k], dim=1)  # append 历史 K
            v = torch.cat([cache['v'], v], dim=1)  # append 历史 V
        cache = {'k': k, 'v': v}                   # 更新 cache
        scores = q @ k.transpose(-2, -1) / d**0.5
        total = k.size(1)
        pos = torch.arange(total, device=x.device)
        visible = pos[None, :] <= pos[total-n:, None]
        weights = F.softmax(scores.masked_fill(~visible, -torch.inf), dim=-1)
        return weights @ v, cache

torch.manual_seed(7)
attn = CachedAttention(64).eval()
x = torch.randn(1, 7, 64)
with torch.no_grad():
    full, _ = attn(x)
    prefill, cache = attn(x[:, :5])
    assert cache["k"].size(1) == 5
    first, cache = attn(x[:, 5:6], cache)
    second, cache = attn(x[:, 6:], cache)
    assert cache["k"].size(1) == cache["v"].size(1) == 7
    torch.testing.assert_close(torch.cat([prefill, first, second], dim=1), full)
    _, past = attn(x[:, :5])
    chunk, _ = attn(x[:, 5:], past)
    torch.testing.assert_close(chunk, full[:, 5:])
```

## 6. 与其他知识点的关系

- **上游（依赖）**: [[多头注意力]]（GQA/MQA 决定 KV 头数）、[[自注意力]]、[[causal mask]]（cache 与因果性协同）。
- **下游（应用）**: [[autoregressive decoding]]（每步复用 cache）、推理服务系统（vLLM/TensorRT-LM 的核心优化对象）、长上下文工程。
- **对比 / 易混**:
  - **KV cache vs 模型权重**：权重是参数（不变），cache 是激活（随序列增长）。
  - **KV cache vs activation cache**：前者特指 K/V，后者泛指中间激活（[[gradient checkpointing|gradient-checkpointing]] 那种）。
  - **prefill cache vs decode cache**：同一个 cache，prefill 初始化、decode 增量更新。

## 7. 常见误区与易错点

> [!warning] 误区清单
> - 逻辑序列长度、已缓存位置数、已分配块容量是三个量。若按引擎预留池统计显存，不应再把池内已用块相加。
> - 同一批不同长度的请求可用补齐与掩码，也可用独立长度和页表管理。注意屏蔽无效槽位。
> - 同题多答不一定共享 KV。需检验前缀匹配、实际命中和分叉写入策略。
> - 投机验证可能一次计算多个候选位置。未接受的分支不能作为已提交历史继续使用。

## 8. 延伸细节

### 8.1 PagedAttention（vLLM）

借鉴 OS 虚拟内存：把 KV cache 分成固定大小"页"，按需分配，避免每请求预留最大长度导致的显存碎片与浪费。是 vLLM 高吞吐的核心。配合 continuous batching 实现动态拼批。

### 8.2 KV cache 量化

相对每元素 2 字节的基线，FP8 和紧密打包的 INT4 的数据主体约占一半和四分之一。实际还要记量化尺度、对齐与反量化开销，检查质量和吞吐变化。

### 8.3 prefix caching / RADIT

多个请求在相同模型、适配器、位置和输入前缀下可以共享 KV。命中时可减少重复 prefill，但仍需处理未命中的部分，并为分叉后的新内容分配空间。命中率和首 token 延迟应分别测量，见 [[prefix caching]]。

### 8.4 sliding window cache

长序列下 cache 无限增长不行，用**滑动窗口**只保留最近 $w$ 个 K/V（Mistral 等），牺牲远距离换取显存可控。配合 sink token 保留全局锚点。

### 8.5 cache 与 attention kernel

单步 decode 中查询短、历史长，可能受 KV 带宽或并行度限制。按历史分片计算并合并局部归一化结果可以增加并行度，代价是额外归约。见 [[FlashAttention|flash attention]]。

### 8.6 多模态的 cache

若视觉或音频特征被展开成语言模型的上下文位置，也需按实际展开长度估算。使用独立交叉注意力的结构应另算相应缓存。示例见 [[VLM RL与多模态reward]]。

---
相关: [[整体目录#7. 推理关键机制|推理关键机制]]、[[autoregressive decoding]]、[[多头注意力]]、[[自注意力]]、[[causal mask]]、[[FlashAttention|flash attention]]、[[decoder-only architecture]]
