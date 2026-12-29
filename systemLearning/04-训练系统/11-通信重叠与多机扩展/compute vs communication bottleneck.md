# compute vs communication bottleneck

> **所属章节**: [[整体目录#4.11 通信重叠与多机扩展|通信重叠与多机扩展]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **难度**: 中（需懂算力/带宽 + 瓶颈分析）

## 1. 一句话定义

**compute vs communication bottleneck（计算-通信瓶颈分析）** 是分析分布式训练中**计算时间与通信时间占比**，判断训练是 **compute-bound（计算瓶颈）** 还是 **communication-bound（通信瓶颈）** 的性能分析方法。计算时间 $T_{\text{comp}}$（前向+反向 FLOPS）与通信时间 $T_{\text{comm}}$（[[all-reduce]]/[[AllGather]] 等）的比例决定瓶颈：$T_{\text{comm}}/T_{\text{comp}}$ 高则 comm-bound，低则 compute-bound（两类瓶颈的典型场景见下方 callout）。诊断用 **roofline 模型** + **profiler**（[[torch profiler]]/[[nsys (Nsight Systems)|nsys]]）。选并行策略的依据——compute-bound 偏 [[Data Parallel|DP]]（增计算占比），comm-bound 偏减通信（[[overlap strategy]]/增 batch/优化拓扑）。

> [!note] 两类瓶颈
> - **compute-bound**：计算是瓶颈，$T_{\text{comp}}\gg T_{\text{comm}}$。大 batch/大模型/慢通信优化时常见。提效靠提算力（GPU 数/精度）。
> - **communication-bound**：通信是瓶颈，$T_{\text{comm}}\gg T_{\text{comp}}$。小 batch/跨节点慢互联/TP 过大时常见。提效靠减通信/overlap/提带宽。

## 2. 为什么需要它（动机与背景）

分布式训练效率取决于瓶颈识别：
1. **选并行策略**：compute-bound 偏 DP（增计算），comm-bound 偏 TP/PP（减跨节点通信）或 overlap；
2. **调 batch size**：comm-bound 时增 batch 提计算占比（减通信频率）；
3. **选互联**：comm-bound 需 NVLink/IB（非 PCIe/以太网）；
4. **优化 ROI**：瓶颈在哪优化哪最有效（compute-bound 优化算力白费，需优化通信）；
5. **诊断训练慢**：profiler 查 $T_{\text{comp}}$ vs $T_{\text{comm}}$，定位瓶颈；
6. **3D 配置**：按瓶颈调 DP/TP/PP 比例（TP 节点内 NVLink 减 comm-bound）。

## 3. 核心概念详解

### 3.1 计算时间 $T_{\text{comp}}$

$$
T_{\text{comp}}=\frac{\text{FLOPS}_{\text{total}}}{\text{GPU FLOPS}\cdot N}
$$

- 前向+反向 FLOPS（如 $6P_{\text{total}}\cdot B$ per step）；
- GPU 算力（A100 ~312 TFLOPS FP16）；
- $N$ GPU 并行分摊；
- 大模型/大 batch → $T_{\text{comp}}$ 大。

### 3.2 通信时间 $T_{\text{comm}}$

$$
T_{\text{comm}}=\frac{\text{comm bytes}}{\text{bandwidth}}+\text{latency}
$$

- 通信量（如 all-reduce 梯度，每卡 $\approx 2\frac{N-1}{N}\cdot 2P_{\text{total}}$ 字节，与 $N$ 基本无关）；
- 带宽（NVLink ~600GB/s，IB ~100GB/s）；
- 延迟（ring $O(N)$，tree $O(\log N)$）；
- 小 batch/慢互联/大 $N$ → $T_{\text{comm}}$ 大。

### 3.3 瓶颈判据

$$
\text{ratio}=\frac{T_{\text{comm}}}{T_{\text{comp}}}
$$

- ratio > 1：comm-bound（通信瓶颈）；
- ratio < 1：compute-bound（计算瓶颈）；
- ratio ≈ 1：均衡（理想，但难）。

### 3.4 影响因素

| 因素 | compute-bound | comm-bound |
|---|---|---|
| **batch size** | 大 | 小 |
| **模型大小** | 大（FLOPS 多） | 小 |
| **N（GPU 数）** | 小 | 大（通信增） |
| **互联** | 快（NVLink） | 慢（PCIe/以太网） |
| **并行策略** | DP（计算多） | TP 过大（每层通信） |

### 3.5 各并行策略的瓶颈

| 策略 | 通信 | 瓶颈倾向 |
|---|---|---|
| **DP** | 梯度 all-reduce（每步） | 大 batch compute-bound，小 batch comm-bound |
| **TP** | 激活 all-reduce（每层） | 易 comm-bound（每层通信，需 NVLink） |
| **PP** | stage 间点对点（稀疏） | 气泡 + comm（balanced） |
| **ZeRO-3** | AllGather 权重 + reduce-scatter 梯度 | 通信重，易 comm-bound |

### 3.6 诊断工具

- **[[torch profiler]]**：trace 计算/通信时间占比；
- **[[nsys (Nsight Systems)|nsys]]（Nsight Systems）**：详细 NCCL 调用 trace，查通信占比；
- **roofline 模型**：算 arithmetic intensity（FLOPS/byte），查是否在算力或带宽区；
- **nccl-test**：基准测通信带宽/延迟；
- **GPU 利用率**：< 80% 多半 comm-bound（GPU 等通信）。

## 4. 数学原理 / 公式

### 4.1 计算通信比（arithmetic intensity）

$$
\text{AI}=\frac{\text{FLOPS}}{\text{bytes}}\quad(\text{FLOPS per byte})
$$

- AI 大：compute-bound（每字节算多）；
- AI 小：comm-bound（每字节算少）；
- roofline：AI vs GPU 峰值（算力/带宽）的拐点。

### 4.2 DP 的计算通信比

$$
\text{AI}_{\text{DP}}=\frac{6P\cdot b}{\frac{N-1}{N}\cdot 2P}\approx 3b
$$

（$b$ 为**每卡本地 batch**；$\frac{N-1}{N}\cdot 2P\approx 2P$ 为 FP16 梯度的 all-reduce 每卡发送量）

- DP 每 step 每卡：计算 $6Pb$ FLOPS；通信为 ring all-reduce 梯度，发送量 $\frac{N-1}{N}\cdot 2P\approx 2P$ 字节、收发合计 $\approx 2\frac{N-1}{N}\cdot 2P\approx 4P$ 字节——**与 $N$ 基本无关，不随 $N$ 缩小**（不是 $2P/N$）；
- 只计发送量时 AI $\approx 3b$；计收发双向则 $\approx 1.5b$。两种口径结论一致：**AI 正比于每卡 batch**；
- $b$ 大 → AI 大 → compute-bound；$b$ 小 → comm-bound。$N$ 增时每卡计算 $\propto 1/N$ 变少而 all-reduce 量不变，强扩展（固定全局 batch 加卡）渐 comm-bound。

### 4.3 TP 的计算通信比

$$
\text{AI}_{\text{TP}}=\frac{2Bd^2/N}{2Bd}=\frac{d}{N}
$$

- TP 每 layer：计算 $2Bd^2/N$，通信 $2Bd$（激活 all-reduce）；
- AI = $d/N$；
- $d$ 大（大模型）→ compute-bound；$N$ 大（TP 过大）→ comm-bound。

### 4.4 roofline 模型

$$
\text{performance}=\min(\text{peak FLOPS},\text{AI}\cdot\text{peak bandwidth})
$$

- AI > peak_FLOPS/peak_BW：compute-bound（达算力峰）；
- AI < peak_FLOPS/peak_BW：comm-bound（达带宽峰）；
- 拐点：peak_FLOPS/peak_BW（如 A100 312TFLOPS/2TB/s=156 FLOPS/byte）。

### 4.5 通信占比

$$
\text{comm ratio}=\frac{T_{\text{comm}}}{T_{\text{comp}}+T_{\text{comm}}}
$$

- > 50%：comm-bound；
- < 30%：compute-bound；
- 中间：balanced。

## 5. 代码示例

```python
import torch

# ===== 计算-通信瓶颈分析 =====
def bottleneck_analysis(model_params, batch_size, N_gpus, bandwidth_TBpS, flops_TFLOPS):
    """估算 compute vs comm bottleneck"""
    P = model_params
    B = batch_size
    # DP 通信: 梯度 all-reduce,每卡 ≈2(N-1)/N·2P bytes(FP16 梯度 2P 字节,ring 收发各 (N-1)/N),与 N 基本无关
    comm_bytes = 2 * (N_gpus - 1) / N_gpus * 2 * P
    T_comm = comm_bytes / (bandwidth_TBpS * 1e12)  # 秒
    # 计算: 6PB FLOPS,每卡 6PB/N
    flops = 6 * P * B / N_gpus
    T_comp = flops / (flops_TFLOPS * 1e12)  # 秒
    ratio = T_comm / T_comp
    ai = flops / comm_bytes  # arithmetic intensity
    bottleneck = "comm-bound" if ratio > 1 else "compute-bound"
    print(f"模型 {P/1e9:.1f}B, batch {B}, {N_gpus} GPU, BW {bandwidth_TBpS}TB/s, {flops_TFLOPS}TFLOPS:")
    print(f"  T_comp = {T_comp*1000:.2f}ms, T_comm = {T_comm*1000:.2f}ms")
    print(f"  ratio comm/comp = {ratio:.2f} -> {bottleneck}")
    print(f"  arithmetic intensity = {ai:.1f} FLOPS/byte")
    return bottleneck

# B 为全局 batch(按 token 计)
# 场景1: 大模型大 batch(GPT-3 级), compute-bound
bottleneck_analysis(175e9, 3200000, 1024, 0.1, 312)  # 175B, 全局 3.2M tokens/step
# 场景2: 小 batch, comm-bound
bottleneck_analysis(175e9, 8, 1024, 0.1, 312)
# 场景3: 1B 模型 8 GPU NVLink, 大 batch -> compute-bound
bottleneck_analysis(1e9, 4096, 8, 0.6, 312)  # 全局 4096 tokens(每卡 512)

print("\n规律:")
print("  batch 大 -> compute-bound(DP AI=3B)")
print("  batch 小 -> comm-bound")
print("  TP 过大 -> comm-bound(AI=d/N, N 大降)")
print("  慢互联(PCIe/以太网) -> comm-bound")

# ===== 诊断指标 =====
print("\n诊断指标:")
print("  GPU 利用率 < 80% -> 多半 comm-bound(GPU 等通信)")
print("  profiler T_comm/T_total > 50% -> comm-bound")
print("  nccl-test 实测带宽 < 峰值 70% -> 通信未充分用")
print("  解法: overlap strategy / 增 batch / 提互联 / 调并行策略")
```

> [!tip] 实际工程
> - **GPU 利用率**：`nvidia-smi dmon`，< 80% 多半 comm-bound；
> - **nccl-test**：测 all-reduce 实际带宽；
> - **调优**：comm-bound → overlap/增 batch/NVLink；compute-bound → 增 GPU/精度。

## 6. 与其他知识点的关系

- **上游（依赖）**: [[all-reduce]]/[[AllGather]]/[[reduce-scatter]]（通信开销）、[[NCCL通信拓扑]]（带宽/延迟）、[[Data Parallel]]/[[Tensor Parallel]]/[[Pipeline Parallel]]/[[3D parallelism]]（各策略瓶颈）、GPU 算力/带宽。
- **下游（应用）**: [[overlap strategy]]（comm-bound 解法）、并行策略选择、batch size 调优、互联选型（NVLink/IB）、[[torch profiler]]/[[nsys (Nsight Systems)|nsys]] 诊断。
- **对比 / 易混**:
  - **compute vs communication（本篇）vs [[overlap strategy]]**：前者分析瓶颈（诊断），后者是缓解 comm-bound 的手段（解法）。互补。
  - **compute-bound vs comm-bound**：见 §1 note。两类瓶颈，解法不同。
  - **roofline vs profiler**：roofline 是理论模型（算 AI），profiler 是实测（trace 时间）。结合用。

## 7. 常见误区与易错点

> [!warning] 误区清单
> 1. **"通信总是瓶颈"**：错。大模型/大 batch 常 compute-bound（FLOPS 多）。
> 2. **"batch 越大越好"**：错。comm-bound 时增 batch 减通信频率有效，但显存限 + 收敛可能受影响。
> 3. **"GPU 利用率高就不 comm-bound"**：不一定。TP 每 layer 通信穿插，利用率可能高但 comm 占比仍大。
> 4. **"TP 总比 DP 快"**：错。TP 易 comm-bound（每层通信），DP 大 batch compute-bound 可能更快。
> 5. **"N 越大越快"**：错。N 大通信增，comm-bound 时边际收益递减。
> 6. **"互联不重要"**：错。comm-bound 时 PCIe/以太网成瓶颈，需 NVLink/IB。
> 7. **"optimizer 通信不算"**：错。ZeRO-3 的 AllGather 权重是通信，comm-bound 时占比大。
> 8. **"overlap 完全解决 comm-bound"**：减但非消除。若 $T_{\text{comm}}>T_{\text{comp}}$，overlap 只能隐藏 $T_{\text{comp}}$ 部分，剩余仍瓶颈。

## 8. 延伸细节

### 8.1 roofline 模型详解

- 横轴 arithmetic intensity（FLOPS/byte），纵轴 performance（FLOPS/s）；
- 拐点 = peak_FLOPS / peak_BW；
- AI < 拐点：带宽区（comm-bound），performance = AI × BW；
- AI > 拐点：算力区（compute-bound），performance = peak_FLOPS；
- 用于判断模型在哪个区，选优化方向。

### 8.2 各并行策略的 AI

| 策略 | AI（推导见 §4.2/§4.3） | 备注 |
|---|---|---|
| DP | $3B$ | 分界由 $B$ 定 |
| TP | $d/N$ | $N$ 大 AI 降 |
| PP | 高（通信稀疏） | 但有气泡 |
| ZeRO-3 | 中（权重通信） | — |

（各策略的通信类型与瓶颈倾向见 §3.5。）

### 8.3 comm-bound 的解法

1. **[[overlap strategy]]**：计算与通信重叠，隐藏通信；
2. **增 batch**：DP AI=3B，增 B 提计算占比；
3. **提互联**：NVLink（节点内）/ IB（跨节点），非 PCIe/以太网；
4. **减通信量**：梯度压缩（TopK/量化）、ZeRO 分片；
5. **调并行策略**：comm-bound 时减 TP（每层通信），增 DP（大 batch）或 PP（稀疏通信）；
6. **多 ring**：用多 NVLink 通道提带宽。

### 8.4 compute-bound 的解法

1. **提算力**：增 GPU 数、用更新 GPU（H100 vs A100）；
2. **混合精度**：FP16/BF16/FP8 提算力（[[mixed precision training]]）；
3. **算子优化**：FlashAttention、kernel fusion；
4. **减冗余计算**：gradient checkpointing（换计算省显存，但增计算，compute-bound 时慎用）。

### 8.5 profiler 实测

- **[[torch profiler]]**：`torch.profiler.profile`，trace 计算/通信事件；
- **[[nsys (Nsight Systems)|nsys]]**：`nsys profile`，详细 NCCL 调用 + CUDA kernel；
- **关键指标**：
  - $T_{\text{comp}}$（CUDA kernel 时间）；
  - $T_{\text{comm}}$（NCCL 调用时间）；
  - GPU idle（空等，comm-bound 信号）；
  - 通信占比 $T_{\text{comm}}/(T_{\text{comp}}+T_{\text{comm}})$；
- 详见 [[torch profiler]]/[[nsys (Nsight Systems)|nsys]]（Chapter 10）。

### 8.6 3D parallelism 的瓶颈平衡

- TP 节点内 NVLink（减 TP comm-bound）；
- PP 跨节点 IB（稀疏通信，气泡）；
- DP 跨节点 IB（大 batch 减 comm-bound）；
- 调 DP/TP/PP 比例使各维都不瓶颈；
- 详见 [[3D parallelism]]/[[overlap strategy]]。

### 8.7 RLHF 的瓶颈

- **生成 bound**：rollout 生成是主耗时（auto-regressive，非通信瓶颈，是计算瓶颈的特殊形式）；
- **训练 compute-bound**：learner 前向+反向，大模型 compute-bound；
- **weight sync comm-bound**：$\theta$ 大，sync 通信重；
- 详见 [[sampling throughput]]（Chapter 6）/[[weight sync mechanism]]。

---
相关: [[整体目录#4.11 通信重叠与多机扩展|性能问题]]、[[overlap strategy]]、[[all-reduce]]、[[AllGather]]、[[reduce-scatter]]、[[NCCL通信拓扑]]、[[Data Parallel]]、[[Tensor Parallel]]、[[Pipeline Parallel]]、[[3D parallelism]]、[[Fully Sharded Data Parallel]]、[[torch profiler]]、[[nsys (Nsight Systems)|nsys]]、[[mixed precision training]]、[[sampling throughput]]、[[weight sync mechanism]]
