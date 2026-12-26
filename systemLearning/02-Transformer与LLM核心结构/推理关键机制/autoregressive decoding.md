# autoregressive decoding

> **所属章节**: [[整体目录#7. 推理关键机制|推理关键机制]]
> **所属模块**: [[整体目录#二、Transformer & LLM核心结构|02-Transformer与LLM核心结构]]
> **难度**: 中级

## 1. 一句话定义

**自回归解码（autoregressive decoding）** 依据当前前缀预测下一个 token，将选出的 token 追加到逻辑序列，再继续预测。使用 [[KV cache]] 后，每次只需向模型送入尚未处理的部分。

> [!note] 解答：为什么要"采样一个词 + append 回输入"循环？
> 
> **1. 为什么必须逐词、不能一次出整段？——因果性**
> 普通单路径解码中，生成第 $t+1$ 个 token 的条件分布依赖第 $t$ 个 token。训练时示范序列已知，可以在 [[causal mask]] 下并行计算各位置损失。生成时真实前缀要逐步确定，[[speculative decoding]] 可以先提出候选，再并行验证。
>
> **2. 为什么是"采样"出一个词，而不是 argmax / 直接取分布？**
> [[logits generation]] 得到词表分数。贪心解码可以直接取最大值的位置。若需要多样性，可以按指定分布采样。例如两种候选的概率为 0.7、0.3，贪心会选第一种，按原分布抽样时第二种仍有 30% 的机会。温度和 top-p 等 [[采样策略]] 会改变实际抽样分布。
>
> **3. 为什么要 append 回输入序列？**
> 新选出的 token 是下一步的条件。追加到逻辑序列时，它还没有经过下一次前向。带缓存的实现只需送入这个新 token，以及历史 K/V、正确的位置和掩码。
>
> **4. 何时停？**
> 检查 [[tokenization]] 定义的结束符、输出长度上限和停止字符串。若已完成且不再续写，最后采出的 token 可以不再送入模型。

## 2. 为什么需要它（动机与背景）

在 [[decoder-only architecture]] 中，已知的输入位置可以并行处理，尚未确定的回答则需要依次作出选择。[[GRPO]] 可同时为同一道题生成多份候选。不同候选的长度可能不同，[[continuous batching]] 允许已完成的请求退出，减少其他请求等它们一起结束的时间。

## 3. 核心概念详解

### 3.1 两阶段：prefill + decode

假设 prompt 已经切成 5 个 token，最后生成 3 个 token。先按普通的因果 Transformer、单步采样、没有命中前缀缓存来追踪。

| 阶段 | 本次输入 | 注意力如何使用历史 | 这一步之后 |
|---|---|---|---|
| Prefill，处理提示词 | 5 个 prompt token | 序列内按因果掩码并行算各位置，逐层留下 K 和 V | 缓存 5 个位置，根据末位置 logits 采出第 1 个回答 token |
| Decode 第 1 步 | 刚采出的第 1 个 token | 当前查询读取先前缓存和当前位置的 K、V | 缓存 6 个位置，采出第 2 个 token |
| Decode 第 2 步 | 第 2 个 token | 在更长的上下文上执行同样的更新 | 缓存 7 个位置，采出第 3 个 token，若此时停止便不必再前向 |

**采出了一个 token 和把它写进下一次前向的 KV cache 是两个时点。** 长提示词往往增加首个 token 的等待，长回答会让请求占用更多轮次。[[TTFT与TPOT|首 token 延迟（TTFT）]]还包含排队等时间，不能直接当作 prefill 的设备耗时。

缓存保留每层历史位置的 Key、Value。下一步无需为旧位置重新计算这些投影，新的 Query 仍需在可见历史上算注意力，所以长上下文会增加读取量。参见 [Transformers 对缓存与注意力形状的说明](https://huggingface.co/docs/transformers/en/cache_explanation)。


一般地，设提示长度为 $P$，生成长度为 $G\ge1$。若最后一次采样后立即停下，且使用完整历史、无额外验证前向，则有 $P+G-1$ 个位置经过模型。表中只需两次独立 decode 前向。若还要继续生成，再处理第 3 个回答 token 才有 8 个缓存位置。服务端预留块数和请求结束后的缓存释放另计。

### 3.2 单步 forward 的流程

decode 每步：

1. 上一步选出的 token id → embedding（+ [[位置编码]]，RoPE 在 Q/K 作用）。
2. 逐层：新 token 的 Q/K/V，K/V append 进 [[KV cache]]，新 Q 与 cache K 做 attention（causal 天然满足），FFN。
3. final norm → [[logits generation]] → 取**最后有效位置**的 logits。
4. [[采样策略]]（greedy/top-k/top-p+temperature）选下一词。
5. append 到序列；若 `<eos>` 或达 max_len 则停。

### 3.3 训练 vs 推理的区别

| 维度 | 训练 | 推理 |
|---|---|---|
| 前文来源 | 真实数据（teacher forcing） | 模型自生成 |
| 并行性 | 一次前向算所有位置（causal mask） | 逐词串行 |
| 目标 | 按损失掩码计算交叉熵 | 生成下一词 |
| KV cache | 通常无需跨步复用 | 可选，避免重复计算历史 |

### 3.4 stopping criteria（停止条件）

- `<eos>`（end-of-sequence）token：模型主动输出结束符。
- max_len：达到最大长度上限。
- stop string：匹配特定文本（如 `\n\nuser:`）。
- EOS 概率阈值等自定义条件。

### 3.5 算力特征与瓶颈

较长 prefill 有较多可并行计算的 token，容易提高权重复用率。小批量 decode 每次只有少量新位置，更可能受权重和 KV 读取带宽限制。实际瓶颈还受并发、上下文长度、模型结构、量化和跨设备通信影响。应结合时间线、算子耗时和带宽利用率判断。

## 4. 数学原理 / 公式

### 自回归的联合概率

生成序列 $x_{1..n}$ 的概率按链式分解：

$$
P(x_{1..n}) = \prod_{t=1}^n P(x_t \mid x_{<t})
$$

每步模型输出 $P(\cdot\mid x_{<t})$（softmax of logits），采样得 $x_t$。分解来自概率链式法则，[[causal mask]] 保证训练时计算条件概率不会读到未来。

### 算力（有 KV cache）

设 $L$ 层、宽度 $d$，使用全注意力。只计注意力中查询与历史交互这一项，prefill 约为 $O(LP^2d)$，第 $j$ 次独立 decode 处理 $P+j$ 个可见位置。把 $j=1,\ldots,G-1$ 相加得到 $L d [(G-1)P+G(G-1)/2]$ 量级。线性投影和 FFN 还要计算 $P+G-1$ 个位置。无缓存时的对照见 [[KV cache#算力对比（生成 $n$ 词）|缓存复杂度]]。

### decode 的 memory-bound 本质

先只考虑稠密权重。设每个权重 $b$ 字节，一次乘加按 2 FLOPs 计。单个新位置、权重每轮读一次时，算术强度约 $2/b$ FLOPs/byte，FP16 约为 1。若 $B$ 个请求复用同一次权重读取，则该项可增至 $2B/b$。真实强度还要计入 KV 读取、中间结果、缓存命中和通信。

## 5. 代码示例

PyTorch CPU 示例，假设模型返回未移位的 logits，单条输入无填充。刻意重算前缀以展示采样顺序，返回的 token 序列保留真实 EOS。实际部署用缓存复用历史。

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def generate(model, tokenizer, prompt_ids, max_new=20, temperature=0.8, top_p=0.9):
    """极简自回归生成（贪心/采样，无 KV cache 简化版）。"""
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("temperature 应非负，top_p 应在 (0, 1]")
    ids = prompt_ids.clone()
    for _ in range(max_new):
        logits = model(ids)                       # (1, n, V)  真实系统用 KV cache
        next_logits = logits[0, -1]               # 取最后位置
        if temperature == 0:
            nxt = next_logits.argmax().reshape(1)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            keep = sorted_p.cumsum(-1) - sorted_p < top_p
            sorted_p[~keep] = 0
            nxt = sorted_i[torch.multinomial(sorted_p, 1)]
        ids = torch.cat([ids, nxt[None]], dim=-1)
        if nxt.item() == tokenizer.eos_token_id:
            break

    return ids

# 用合成 logits 检查停止条件，5 个输入依次生成 1、2、3，3 为结束符
from types import SimpleNamespace
def mock_model(ids):
    logits = torch.full((*ids.shape, 4), -1000.0)
    logits[:, -1, ids.size(1)-4] = 0.0
    return logits

prompt = torch.zeros((1, 5), dtype=torch.long)
for temp in (0, 0.8):
    result = generate(mock_model, SimpleNamespace(eos_token_id=3), prompt, temperature=temp)
    assert result[0, 5:].tolist() == [1, 2, 3]

# 真正启用 KV cache 时，通常由推理引擎管理增量状态
# from transformers import AutoModelForCausalLM
# out = model.generate(input_ids, use_cache=True, do_sample=True,
#                      temperature=0.8, top_p=0.9, max_new_tokens=20)
```

## 6. 与其他知识点的关系

- **上游（依赖）**: [[decoder-only architecture]]（自回归的主体）、[[causal mask]]（因果性使自回归成立）、[[logits generation]]（每步取 logits）、[[KV cache]]（避免重算历史）。
- **下游（应用）**: [[采样策略]]（每步如何选词）、推理服务系统（vLLM/TGI 的核心调度对象）、speculative decoding 等加速。
- **对比 / 易混**:
  - **自回归 vs 并行解码**：自回归串行，non-autoregressive（NAR）尝试并行输出（翻译领域有，LLM 生成少见）。
  - **autoregressive decoding vs teacher forcing**：见 3.3，推理自生成 vs 训练真实前文。
  - **prefill vs decode**：输入和新生成位置的处理阶段，性能瓶颈需实测。

## 7. 常见误区与易错点

> [!warning] 误区清单
> - 采样和贪心都能产生下一步的 token。训练日志若记录的是过滤前概率，要另查实际抽样分布。
> - 有右侧补齐时不能一律读张量最后一列，应取每条序列最后一个有效位置。
> - 注意力看到未来是信息泄漏。训练使用示范前缀、推理使用模型前缀造成的分布差异属于 [[exposure bias]]。
> - 生成前确认最大输出和结束条件。记录真实终止原因，以免将服务截断当成模型主动结束。

## 8. 延伸细节

### 8.1 speculative decoding（投机解码）

草稿模型可以逐步提出候选，目标模型一次并行验证多个位置。[原论文的精确算法](https://arxiv.org/abs/2211.17192) 使用相应接受规则和拒绝后的修正分布，保持目标分布。是否加速取决于接受长度、草拟与验证成本、并发以及调度。

### 8.2 continuous batching

每轮按活跃请求重新排批，新请求可以使用已完成请求释放的容量。[[vLLM scheduler]] 还要区分单条上下文上限、每轮序列数上限与每轮 token 预算。请求积压时，分别查活跃序列数、可用 KV 块、抢占和重算次数。

### 8.3 Medusa / EAGLE

Medusa 通过多个候选头预测未来 token，EAGLE 系列使用额外的草拟模块。比较时要区分候选如何生成、如何验证，以及验证是否保持目标分布。

### 8.4 exposure bias

真实示范前缀和模型生成的前缀可能不同，预测误差可能沿后续生成传播。可在同一批输入上分别检查示范前缀下的损失和自由生成的任务指标。

### 8.5 chunked prefill

分块处理长提示可以控制单轮新增位置数，与 decode 交错调度。观察首 token 延迟和相邻输出间隔的变化，分块本身不会减少完整历史最终需要存放的 K/V。

### 8.6 上下文长度上限

服务通常对输入和输出总长度设上限。应先核对模板、特殊 token、模型的 [[位置编码]] 支持与引擎限制。减少缓存占用可以缓解显存压力，但不能直接保证超出训练长度后的模型质量。

---
相关: [[整体目录#7. 推理关键机制|推理关键机制]]、[[KV cache]]、[[采样策略]]、[[causal mask]]、[[logits generation]]、[[decoder-only architecture]]
