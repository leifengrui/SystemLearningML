# gradient checkpointing

> **所属章节**: [[整体目录#4.4 计算量与显存预算|计算量与显存预算]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **别名**: gradient checkpointing / 激活检查点 / activation checkpointing / rematerialization / 重计算
> **难度**: 中（需懂 [[activation memory]] + 前向/反向传播）


## 1. 一句话定义

**Activation checkpointing** 在前向保留选定的段输入，减少保存段内中间激活，在反向时重新计算所需部分。显存和耗时取决于分段、算子、模型和实现。

## 2. 为什么需要它（动机与背景）

### 2.1 activation memory 的爆炸

训练保存部分前向中间结果供反向计算，峰值随 batch、序列长度、网络结构、attention 实现及并行方式变化。具体估算见 [[activation memory]]。

### 2.2 重算换显存的思想

将网络分段并保留边界输入。反向进入某段时从边界重新计算所需中间值。峰值包括保留的边界、当前重算段及其他仍存活的张量。

> [!note] 解答：10 层保留第 1、5、10 层输入如何重算？
> 可把它理解为三段 [1–4]、[5–9]、[10]。前向保留每段输入，反向从后往前在需要时重算对应段。重算张量是临时的，峰值仍需计入当前段中同时存活的激活。
>
> 段越长，边界输入可能越少，但当前重算段的临时峰值和计算开销也会变化。原输入是否本就保留取决于计算图和实现。不能仅用“10 份激活除以 3 份边界”推算总显存倍数。

### 2.3 长序列的刚需

长序列可能带来较大的 attention 中间结果和其他激活。FlashAttention、context parallel、checkpointing 等各自改变显存与计算成本；是否需要组合取决于配置与实测峰值。

### 2.4 与 ZeRO/FA 的叠加

- [[FlashAttention]]：减 attention 内部激活（$s^2$ 项），不改变"存中间"逻辑。
- **gradient checkpointing**：减层间激活（存边界重算）。
- [[ZeRO (DeepSpeed)]]：分片权重/梯度/optimizer state。

三者正交，叠加使用：FA（减 attention）+ ckpt（减层间）+ ZeRO（减参数相关）= 大模型训练全套显存优化。


## 3. 核心概念详解

### 3.1 检查点策略

- **按层分段**：每层作为一段，保存各层边界，重算层内所需激活。
- **每 $k$ 层分段**：保存较少边界，但重算时当前段可能有较大的临时峰值。
- **选择性重算**：按算子、模块或框架策略选择重算范围。效果需要比较对应配置。

### 3.2 重算机制

前向按段保存输入。反向从后往前处理已执行的段，从保留输入重算该段所需中间结果，计算反向后释放。实际重算顺序和提前停止依实现而定。

### 3.3 显存节省

需要区分前向结束时保存的张量与反向中的峰值。被其他计算图引用的张量、参数、梯度和通信 buffer 也可能占用显存。

### 3.4 FLOP 开销

若某理想模型的 backward 约为 forward 的两倍，且完整重算一次 forward，FLOPs 从 $3F$ 增到 $4F$，约增加 $1/3$。实际比例依赖分段、算子和实现。

### 3.5 带宽开销（隐性代价）

重算引入额外计算和内存访问，可能受算力、带宽或调度限制，应结合 trace 测量。

### 3.6 selective recomputation

根据激活大小和重算代价选择计算区域，具体支持的粒度与效果依框架和模型配置。

## 4. 数学原理 / 公式

### 4.1 激活显存

设 $L$ 层切成约 $L/k$ 段，每段 $k$ 层。简化估算下边界占 $(L/k)M_b$，重算段临时峰值约 $kM_a$，因此

$$M_{\rm peak}\approx (L/k)M_b+kM_a.$$

$M_b$ 是每段边界大小，$M_a$ 是当前段每层同时存活激活的近似量。该式仅描述选定激活，不含权重和通信 buffer。

### 4.2 FLOP

以 $F$ 为前向 FLOPs，采用 backward 为 $2F$、完整重算 $F$ 的假设，额外 FLOPs 为 $F/(F+2F)=1/3$。这不是统一的墙钟时间开销。

### 4.3 7B 实例（b=8, s=2048, fp16）

具体值还取决于 hidden size、层数、模型结构、attention 算子和重算策略。应先列清条件，再以 profiler 和显存快照测量峰值。见 [[训练显存估计]]。

### 4.4 长序列（s=8192）

长序列会改变激活形状和 attention 内存需求。FlashAttention、并行切分与 checkpoint 粒度都影响峰值，不能直接沿用另一配置的固定倍数。

### 4.5 每 $k$ 层 checkpoint

理想模型下，边界项约随 $1/k$ 下降，当前重算段的临时项约随 $k$ 增加。$k=L$ 表示整网作为一个 checkpoint 段，仍需重算；无 checkpoint 是不使用重算机制。

## 5. 代码示例（可选

### 5.1 纯 Python 模拟显存 vs FLOP trade

以下仅演示 §4.1 的理想分段模型，单位使用任意一致的字节数。

```python
from math import ceil

def estimated_activation_peak(layers, segment_size, boundary_bytes, temporary_bytes):
    boundaries = ceil(layers / segment_size)
    return boundaries * boundary_bytes + segment_size * temporary_bytes

assert estimated_activation_peak(10, 1, 1, 3) == 13
assert estimated_activation_peak(10, 5, 1, 3) == 17
print(estimated_activation_peak(10, 5, 1, 3))
```

### 5.2 selective recomputation 模拟

选择性策略应根据要重算的算子和保留张量核算。对各候选配置记录峰值内存与完整 step 时间。

## 6. 与其他知识点的关系

- **上游（依赖）**: [[activation memory]]（优化的对象）、前向/反向传播（重算机制）、检查点算法。
- **下游（应用）**: [[FlashAttention]]（叠加减 attention 激活）、[[ZeRO (DeepSpeed)]]/[[Fully Sharded Data Parallel]]（叠加减参数相关）、[[offloading (CPU-NVMe)]]（叠加卸载激活）、长序列/大模型训练（标配）、[[memory bottleneck]]（重算的带宽代价）、[[GPU memory snapshot]]（诊断激活峰值）、sequence parallelism（切分激活）。
- **对比 / 易混**:
  - **gradient checkpointing vs [[ZeRO (DeepSpeed)]]**：前者减 activation（层间中间），后者减权重/gradient/optimizer state（参数相关）。正交，叠加用。
  - **gradient checkpointing vs [[FlashAttention]]**：前者减层间激活（存边界重算），后者减 attention 内部激活（tiling 不存中间）。正交，叠加用。
  - **gradient checkpointing vs [[offloading (CPU-NVMe)]]**：前者重算省显存（用算力），后者卸载省显存（用 CPU 内存/带宽）。trade 算力 vs 带宽。
  - **全 checkpointing vs selective**：粒度不同，峰值和重算成本需按模型及实现比较。


## 7. 常见误区与易错点

- 检查点边界只是峰值的一部分，需测量整个 step 的激活和临时张量。
- 33% FLOPs 是特定假设下的例子，不等于固定的墙钟时间开销。
- dropout 的 RNG、全局状态、设备迁移、副作用和非确定性可能影响重算一致性。PyTorch 默认保存并恢复支持设备的 RNG 状态。

## 8. 延伸细节

### 8.1 Megatron 的 selective recomputation

Megatron 支持选择性重算；可选模块、组合及通信影响取决于版本与配置。检查配置并用峰值和 step 时间比较。

### 8.2 PyTorch 的 checkpoint API

显式指定 use_reentrant=False。非重入版本默认在所需中间值重算完成后停止，重入版本的计算图和 backward 约束不同。RNG 状态默认保存恢复，关闭该选项可能改变 dropout 的结果。 [PyTorch checkpoint 文档](https://docs.pytorch.org/docs/stable/checkpoint.html)

### 8.3 unslo 优化

 Unsloth 等库优化 checkpointing 的重算：手写 kernel、fustion 重算的前向，减重算开销。让 4-bit 量化 + checkpointing 的微调更快。

### 8.4 与 sequence parallelism 叠加

Megatron 的 sequence parallelism：非 attention 部分的激活沿序列切分到各卡。与 checkpointing 叠加：每卡只存 $s/N$ 的检查点，进一步减。长序列训练组合：FA + selective ckpt + sequence parallelism + ZeRO。

### 8.5 checkpointing 与 offloading 的选择

显存不够时：

- **checkpointing**：用算力换显存（重算）。适合算力富余、显存紧。
- **[[offloading (CPU-NVMe)]]**：用 CPU 内存/带宽换显存（卸载）。适合算力也紧、CPU 内存富余。

两者可叠加（checkpoint 后的激活再卸载），但开销累加。按资源瓶颈选。

### 8.6 重算与 memory bottleneck

比较相同模型配置的 step 时间、峰值内存和 kernel trace，再判断重算的算力与带宽成本。

### 8.7 检查点位置的选择

按模块切分和张量生命周期选择边界。分段数量影响保存激活、重算峰值和通信，应通过实际配置评估。

---
相关: [[整体目录#4.4 计算量与显存预算|优化技术]] | [[activation memory]] | [[FlashAttention]] | [[ZeRO (DeepSpeed)]] | [[Fully Sharded Data Parallel]] | [[offloading (CPU-NVMe)]] | [[memory bottleneck]] | [[GPU memory snapshot]] | [[gradient memory]] | [[Data Parallel]] | [[overlap strategy]] | [[nsys (Nsight Systems)|nsys]]
