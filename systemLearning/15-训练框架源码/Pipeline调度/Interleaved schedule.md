# Interleaved schedule

> **所属章节**: [[整体目录#59. Pipeline 调度|Pipeline调度]]
> **所属模块**: [[整体目录#十五、训练框架源码|15-训练框架源码]]
> **别名**: Interleaved 1F1B / virtual pipeline stage / 虚拟流水线
> **难度**: 高，依赖 [[1F1B调度]] 和 [[Pipeline Parallel]]

## 1. 一句话定义

**Interleaved 1F1B** 将模型按层切成更多 chunk，每个物理流水线 rank 负责多个不相邻的 chunk，并交错执行它们的 micro-batch 前向与反向，以减少流水线空闲时间。

## 2. 为什么需要它（动机与背景）

普通 1F1B 中，每个 rank 只负责一段连续层。流水线填充和排空期间，部分 rank 等待上游或下游。Interleaving 把同一 rank 的层分为多个 chunk，使调度粒度变细。代价是更多跨 rank 的激活和梯度传输。

## 3. 核心概念详解

### 3.1 virtual stage 的切分

设 16 层、4 个流水线 rank、每个 rank 2 个 chunk，按层顺序分配如下。

| 物理 rank | 第一个 chunk | 第二个 chunk |
|---|---|---|
| 0 | 层 0–1 | 层 8–9 |
| 1 | 层 2–3 | 层 10–11 |
| 2 | 层 4–5 | 层 12–13 |
| 3 | 层 6–7 | 层 14–15 |

每个 chunk 内的层连续。rank 0 的第一个 chunk 完成后，数据依次经过 rank 1、2、3，再从 rank 3 传回 rank 0 的第二个 chunk。反向按相反方向传递梯度。调度器在不同 micro-batch 的前向和反向之间交错安排计算。

### 3.3 气泡减 V 倍

在各 chunk 时间均匀、通信可忽略的理想模型中，每个 chunk 的计算时间约为普通 stage 的 $1/V$。填充与排空的**气泡时间**因此约为普通调度的 $1/V$。实际收益受负载不均、通信和调度约束影响。

### 3.4 通信增 V 倍

chunk 的划分沿**层维度**，不会自动把边界激活的 hidden size $H$ 除以 $V$。在边界张量形状相同时，每次跨 rank 仍传约 $B\cdot S\cdot H$ 个元素。更多 chunk 边界带来更多传输，总通信量在论文的理想分析中约增加到 $V$ 倍。真实流量还取决于边界位置、TP/SP 分片、dtype 和实现。

### 3.5 调度的三阶段

实现仍包含 warmup、steady 和 cooldown。调度器同时跟踪 micro-batch 与 chunk，warmup 数需按实际实现和 micro-batch 数计算。发送与接收是否能和计算重叠，取决于通信依赖和配置。

### 3.6 激活显存

chunk 数量、各 chunk 的激活大小、未完成反向的 micro-batch 数及重计算配置共同决定峰值。不能只根据 $V$ 推断显存增加倍数。原论文报告的调度在其实验中与普通 1F1B 的显存占用相近。

## 4. 数学原理 / 公式

### 4.1 气泡比例

令 $P$ 为物理流水线 stage 数，$M$ 为 micro-batch 数，$V$ 为每 rank chunk 数。将普通 stage 的一次前向加反向时间记为 $t$。均匀划分且忽略通信时，每个 chunk 耗时 $t/V$，有效计算时间为 $Mt$，空闲时间约为 $(P-1)t/V$，故空闲占总时间的比例约为

$$
b_{\text{interleaved}}
=\frac{(P-1)t/V}{Mt+(P-1)t/V}
=\frac{P-1}{MV+P-1}.
$$

普通 1F1B 的比例为 $(P-1)/(M+P-1)$。例如 $P=4,M=8,V=2$，两者分别约为 $3/11=27.3\%$ 和 $3/19=15.8\%$。气泡**时间**减半后，总时间的气泡**比例**不能简单再除以 2。 [Megatron 论文](https://arxiv.org/abs/2104.04473) · [NVIDIA 调度说明](https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/)

### 4.2 通信量

单向边界张量约为 $B S H$ 个元素，字节数还需乘 dtype 字节数。若开启序列或张量分片，应使用真实边界张量形状；训练中还要计入反向梯度。对具体部署应结合 profiler 测实际 P2P 字节数、耗时及重叠比例。

## 5. 代码示例（可选）

下面的 CPU 示例只计算理想气泡比例。

```python
def bubble_fraction(pipeline_stages, micro_batches, chunks_per_rank=1):
    idle = (pipeline_stages - 1) / chunks_per_rank
    return idle / (micro_batches + idle)


plain = bubble_fraction(4, 8)
interleaved = bubble_fraction(4, 8, 2)
assert abs(plain - 3 / 11) < 1e-12
assert abs(interleaved - 3 / 19) < 1e-12
print(f"普通 1F1B: {plain:.1%}, interleaved: {interleaved:.1%}")
```

## 6. 与其他知识点的关系

- [[1F1B调度]] 提供基本的前反向交错与激活缓存模型。
- [[3D parallelism]] 将 PP 与 TP、DP 组合，[[Sequence Parallel]] 会影响边界张量形状。
- [[overlap strategy]] 和 [[alpha-beta性能模型]] 用于分析额外 P2P 通信。

## 7. 常见误区与易错点

- **气泡比例直接除以 $V$**。理想模型中除以 $V$ 的是气泡时间，比例分母也随之改变。
- **层数减半，hidden size 也减半**。层切分通常不改变每层输出的 hidden size，跨 rank 字节数可能增加。
- **显存一定增加 $V$ 倍**。需要区分每个 chunk 的激活大小和同时存活的数量，并考虑重计算。
- **$V=1$ 时没有跨 rank 通信**。此时退化为普通 1F1B，邻接的物理 stage 之间仍需传输。

## 8. 延伸细节

比较配置时，固定模型、global batch、micro-batch 和并行组，分别测量 step 耗时、空闲区间、P2P 字节数、峰值显存和重计算开销。实现入口见 [Megatron Core 调度源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/schedules.py)，具体参数以使用的版本为准。

---

相关: [[整体目录#59. Pipeline 调度|Pipeline调度]] | [[1F1B调度]] | [[Pipeline Parallel]] | [[Megatron Core目录与执行链路]] | [[overlap strategy]] | [[activation memory]] | [[3D parallelism]] | [[gradient checkpointing]] | [[Megatron-LM]] | [[alpha-beta性能模型]]
