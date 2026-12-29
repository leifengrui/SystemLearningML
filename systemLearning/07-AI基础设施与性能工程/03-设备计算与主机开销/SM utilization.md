# SM utilization

> **所属章节**: [[整体目录#7.3 设备计算与主机开销|设备计算与主机开销]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: SM occupancy / SM 驻留占用率 / streaming multiprocessor occupancy
> **难度**: 中高（需懂 GPU 硬件 + roofline）


## 1. 一句话定义

**SM occupancy（驻留占用率）**是每个 SM 上驻留的 warp 数相对于该 SM 支持的最大 warp 数的比例。工具中的 SM utilization 也可能指 SM 活跃时间或某条执行流水线的利用率，必须按具体指标定义解读。 [Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

驻留 warp 可以等待内存或依赖，occupancy 较高不保证执行流水线繁忙。GPU utilization、occupancy 与算术吞吐应结合观察。

## 2. 为什么需要它（动机与背景）

### 2.1 GPU 的 SM 结构

GPU 由多个 **SM** 组成（A100 的 SM 数因具体产品型号而异），每个 SM 是独立的计算单元，含若干 CUDA core、tensor core、寄存器、shared memory。每个 SM 可同时驻留多个 **warp**（32 线程组，A100 每 SM 最多 64 warp = 2048 线程）。SM 通过 warp 调度器在驻留 warp 间快速切换，**隐藏延迟**（一个 warp 等内存时换另一个 warp 算）。

### 2.2 occupancy 与隐藏延迟

SM 可在就绪 warp 间切换。更多驻留 warp 可能帮助隐藏延迟，但是否有足够就绪工作、访存并发与指令级并行也决定性能。低 occupancy 有时也能饱和算力或带宽。 [NVIDIA 性能诊断指南](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

### 2.3 occupancy 的限制因素

SM 能驻留多少 warp 受**资源**限制：

- **寄存器**：每线程用 N 寄存器，SM 总寄存器 65536（A100）。线程多用寄存器 → 每 block 线程数受限 → 驻留 block 数受限 → occupancy 降。
- **shared memory**：每 block 用 M 字节，SM 总 shared mem（A100 164KB）。block 多用 smem → 驻留 block 数受限。
- **block 结构**：每 block 线程数决定 warps/block。

这些资源是**零和**——多用寄存器换少驻留 block，trade occupancy 与单线程性能。

### 2.4 与 GPU utilization 的区分

GPU utilization 常表示采样窗口中设备执行 kernel 的时间比例。occupancy 关注每个 SM 的驻留 warp 相对容量，具体还要看理论或实测指标。时间窗口和硬件指标不同，数值不能互换。

## 3. 核心概念详解

### 3.1 warp 与 SM

- **warp**：32 线程组，SM 的调度单位。一个 warp 的 32 线程同步执行同一指令（SIMT）。
- **SM**：含多个 CUDA core/tensor core + 寄存器 + shared memory，可驻留多 warp。具体并发能力取决于 GPU 型号和 kernel 资源占用。

### 3.2 occupancy 计算

理论 occupancy 使用资源允许的驻留 block 数 $b$ 和每 block 的 warp 数 $w=\lceil T/32\rceil$：

$$\text{occupancy}=\frac{b\,w}{W_{\max}}.$$

$b$ 必须同时满足寄存器、共享内存、线程数、warp 数和 block 数限制，还需要考虑硬件分配粒度。运行期间的 achieved occupancy 受负载和运行时行为影响。

### 3.3 occupancy 的限制维度

| 资源 | 限制机制 | 调优方向 |
|---|---|---|
| 寄存器 | 每线程多用寄存器 → 少驻留 block | 减寄存器（`--maxrregcount`）、`launch_bounds` |
| shared memory | 每 block 多用 smem → 少驻留 block | 减 smem、用 tiling 平衡 |
| block 大小 | warps/block 决定粒度 | 128/256 线程常用 |
| 硬件上限 | SM 最大 block/warp 数 | 不可调 |

### 3.4 occupancy 高 ≠ 性能好

增加驻留 warp 可能帮助隐藏延迟，但追求高 occupancy 可能减少可用寄存器，引起 spill。先识别瓶颈并测量，再做调整。

### 3.5 occupancy 与 roofline

Roofline 从算术强度和硬件上限判断潜在瓶颈；occupancy 描述驻留能力。无论计算还是访存任务，足够的并发都可能影响能否接近上限。

## 4. 数学原理 / 公式

### 4.1 occupancy 完整公式

以下忽略硬件资源分配对齐。若每 block 需要 $rT$ 个寄存器、$s$ 字节共享内存，SM 限制为 $R,S$，block、线程和 warp 上限为 $B_{\max},T_{\max},W_{\max}$，则

$$b=\min\left(\left\lfloor\frac{R}{rT}\right\rfloor,\left\lfloor\frac{S}{s}\right\rfloor,B_{\max},\left\lfloor\frac{T_{\max}}{T}\right\rfloor,\left\lfloor\frac{W_{\max}}{\lceil T/32\rceil}\right\rfloor\right).$$

若某资源消耗为 0，该资源不限制驻留数。真实结果使用 CUDA occupancy API 或 Nsight Compute。

### 4.2 延迟隐藏

用驻留 warp 估算延迟隐藏只是近似。可发射的 warp 数还受依赖、流水线、指令级并行和访存行为影响。

### 4.3 occupancy 与 throughput

throughput 无法从 occupancy 单独确定。比较配置时同时记录 kernel 执行时间、活跃 warp、带宽、相关执行流水线利用率及 spill。

## 5. 代码示例（可选

### 5.1 纯 Python 模拟 occupancy 计算

下面忽略寄存器和共享内存分配对齐，只显示 warp 和线程上限如何约束 block 数。

```python
from math import ceil

def occupancy(threads_per_block, block_limit=32, max_threads=2048, max_warps=64):
    warps = ceil(threads_per_block / 32)
    blocks = min(block_limit, max_threads // threads_per_block, max_warps // warps)
    return blocks, blocks * warps / max_warps

assert occupancy(256) == (8, 1.0)
assert occupancy(1024) == (2, 1.0)
print(occupancy(256))
```

实际 kernel 还受寄存器、shared memory 与分配粒度限制。

### 5.2 真实 CUDA API 对照

```python
# from cuda import cudart
# # 或用 ncu (Nsight Compute) 看 achieved_occupancy
# # ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active ./my_kernel
# # 输出 achieved occupancy (运行时实测, 理论 occupancy 的上界)
```


## 6. 与其他知识点的关系

- [[GPU utilization]] 表示设备在采样窗口内的活动时间比例，具体口径依工具定义。
- [[memory bandwidth]]、[[Roofline模型]] 和 [[ncu (Nsight Compute)]] 可与 occupancy 结合定位瓶颈。

## 7. 常见误区与易错点

- 高 occupancy 不能保证高吞吐。驻留 warp 可能在等待数据。
- 理论 occupancy 是资源约束下的上界，achieved occupancy 还取决于运行时负载。
- 控制寄存器数量可能增加 spill。应比较 kernel 时间和其他指标。

## 8. 延伸细节

### 8.1 A100 的 SM 规格

以下以 A100 单个 SM 的上限为例，整卡 SM 数依型号变化。
- 每 SM 最多 64 warp（2048 线程）
- 每 SM 65536 寄存器（256KB）
- 每 SM 192KB shared memory（可配 164KB smem + 余 L1）
- 4 warp 调度器/SM

### 8.2 launch_bounds 调优

`__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` 告诉编译器目标 occupancy，编译器据此分配寄存器（限制寄存器以保证 minBlocksPerSM 驻留）。是 CUDA 调优的核心 hint。

### 8.3 occupancy 与 LLM 推理

模型、batch 和 kernel 决定 prefill/decode 的瓶颈。结合 [[memory bandwidth]]、occupancy 和实际吞吐判断。

### 8.4 warp divergence

同一 warp 的 32 线程若走不同分支（if-else），串行执行各分支 → 有效并行度降。occupancy 数字不变但有效 throughput 降。需结合 divergence 看。

### 8.5 ncu 实测

`ncu`（Nsight Compute）是测 SM utilization 的工具：

```
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active \
    --kernel-name regex:attention ./my_program
```

输出 achieved occupancy。详见 [[nsys (Nsight Systems)|nsys]]（系统级）vs ncu（kernel 级）。

---
相关: [[整体目录#7.3 设备计算与主机开销|GPU性能]] | [[GPU utilization]] | [[memory bandwidth]] | [[compute bottleneck]] | [[memory bottleneck]] | [[kernel launch overhead]] | [[torch profiler]] | [[nsys (Nsight Systems)|nsys]] | [[自注意力|attention]] | [[FlashAttention]]
