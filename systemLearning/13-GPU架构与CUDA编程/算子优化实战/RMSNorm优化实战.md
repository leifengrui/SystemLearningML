# RMSNorm优化实战
> **所属章节**: [[整体目录#47+. 算子优化实战|算子优化实战]]（§47+）
> **所属模块**: [[整体目录#十三、GPU 架构与 CUDA 编程|13-GPU架构与CUDA编程]]
> **别名**: RMSNorm优化 / fused RMSNorm / fused_add_rmsnorm / rmsnorm kernel / RMSNorm 算子优化
> **难度**: 中高（需懂 [[Roofline模型]] + [[GPU内存层级]] + [[Triton kernel开发]]）
> **来源**: CPU 实跑验证（torch 2.8.0，macOS，本机无 GPU，2026-12-28）；Triton 查新（稳定版 3.9.0，2026-10-27 发布）；参考实现引 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) `include/flashinfer/norm.cuh` 与 [flashinfer.norm 文档](https://docs.flashinfer.ai/api/norm.html)（0.7.8）
> **验证状态**: CPU 可跑部分全部实跑并附输出；Triton/GPU 部分标注"需 GPU，未实测"，仅做语法级检查（ast.parse 通过）

## 1. 工程问题：为什么优化 RMSNorm，以及什么时候根本不值得

**RMSNorm**（Root Mean Square Norm）：

$$
y_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \epsilon}} \cdot \gamma_i
$$

一个 reduction（$\sum x^2$，跨 $D$ 维归约）加一串 elementwise（除、乘 $\gamma$）。它是 **pre-norm Transformer 每个 decoder 层出现 2 次**的算子，7B 模型（$L=32$ 层）一个 forward 要跑 64 次。

**为什么它是优化热点——两个完全不同的原因，对应两种负载：**

1. **大张量的中间读写**。按下文 eager 算子序列，忽略小向量，读写量为融合版的 3.5 倍。实际 HBM 流量还受缓存、编译器和算子实现影响。
2. **数量多、单次短（小 batch decode）**。batch=1、$D=4096$ 时一次 RMSNorm 的数据只有 8 KiB，kernel 本体 2-4 μs，而一次 kernel launch 约 3-5 μs（[[kernel launch overhead]]）。64 次/forward 的 launch 开销和 kernel 间隙比计算本身还贵，这时正确解法是**融合 + CUDA Graph**（[[推理 CUDA Graph]]），不是单独调 RMSNorm。

**什么时候根本不值得优化（各给判据）：**

| 情况 | 判据（怎么知道） | 为什么不值得 |
|---|---|---|
| 大 batch 训练，GEMM/attention 主导 | [[torch profiler]]/[[nsys (Nsight Systems)]] 显示 RMSNorm 系 kernel 占 step 时间 <1-2% | Amdahl 上限锁死：占比 1%、加速 3.5×，step 最多快 0.7%（§9 算账） |
| 已经在用融合实现 | 框架/库已走 fused 路径（vLLM 用 FlashInfer/自带 fused RMSNorm、训练用 torch.compile 或 Liger-Kernel） | 已贴近带宽下限时（ncu 带宽利用率 >70%），roofline 斜线段上没有空间，见 §9 反例三 |
| 优化目标是单算子 GB/s 数字 | 算子已打满带宽（§8 证伪条件） | 不减访存总量的优化（向量化重排、occupancy 微调）拿不到墙钟收益 |

> [!tip] 先 profile 再动手
> 判断顺序与 [[ncu (Nsight Compute)]] 的 nsys→ncu 流程一致：先 [[nsys (Nsight Systems)]]/[[torch profiler]] 看 RMSNorm 在真实 step 里占多少（决定值不值得做），再 ncu 看单 kernel 带宽利用率（决定还有没有空间）。单看"我优化了 3.5×"没有意义，要看 step 级收益（§9）。

## 2. 参考实现（PyTorch eager，CPU 可跑）

```python
import torch

def rms_norm_ref(x, gamma, eps=1e-6):
    # x: (N, D)，N=B*S 行；gamma: (D,)
    ms = x.pow(2).mean(-1, keepdim=True)      # reduction
    return x * torch.rsqrt(ms + eps) * gamma  # elementwise 链
```

**CPU 实跑证据（torch 2.8.0，2026-12-28）**：用 `TorchDispatchMode` 记录 eager 的 aten 派发序列（负载 N=4096, D=4096, fp32）：

```
eager fp32 (4096x4096): aten op 派发 6 次:
['aten.pow.Tensor_Scalar', 'aten.mean.dim', 'aten.add.Tensor',
 'aten.rsqrt.default', 'aten.mul.Tensor', 'aten.mul.Tensor']
```

6 次派发 = GPU 上 6 次 kernel launch（小 tensor 的 `add`/`rsqrt` 基本是纯 launch 开销）。每次派发读写哪些张量、共多少字节，逐条列在 §5 的字节账里。

## 3. 优化版本 A：torch.compile 融合（CPU 实跑验证）

融合的原理（为什么减访存、提 $I$、收益公式 $k$ 倍怎么来的）在 [[fused kernel融合算子]] 已完整推导，**不重写**；本篇只做该理论在 RMSNorm 上的实测闭环。CPU 上 [[Inductor]] 会把整个 RMSNorm 编译成一个融合 C++ kernel，是"减少访存遍数"思路的 CPU 等价验证：

```python
@torch.compile
def rms_norm_fused(x, gamma, eps=1e-6):
    ms = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * gamma
```

**CPU 实跑结果（负载 N=4096, D=4096, bf16，torch 2.8.0，中位 30 次）**：

| 指标 | eager | torch.compile（Inductor） | 证据 |
|---|---|---|---|
| kernel 数 | 6 次派发 | **1 个融合 kernel**（`cpp_fused_add_mean_mul_pow_rsqrt_0`，TORCH_LOGS=output_code 实录） | 编译日志 |
| 耗时 | 4.67 ms | 2.45 ms（**1.9×**） | time.perf_counter 中位数 |
| 中间临时 | 2 份 32 MiB（pow 临时 + 乘 rstd 临时） | 归约中间仅 N×4 B=16 KiB | 派发序列/日志 |
| bf16 精度（vs fp32 参考路径） | max 相对误差 1.31e-2 | **3.89e-3（约 3.4× 更准）** | §7 详表 |

两个实跑时踩到的坑（都是 GPU 上同样会遇到的）：

> [!warning] 坑 1：TorchDispatchMode 下 torch.compile 回退 eager
> 第一次验证时在 `TorchDispatchMode` 计数器里跑编译版，派发数仍是 6、零提速——dispatch mode 触发 guard 失败回退 eager。测融合效果必须在干净进程里编译后再计时。

> [!warning] 坑 2：dtype/shape 组合超 recompile 上限
> 形状与 dtype 组合可能触发重编译。组合数与编译次数并不一一对应。下文用较大的缓存上限，检查实际回退时需查看重编译日志。

该 CPU 实验的 1.9× 仅适用于上述配置。GPU 上还需测量内核启动、融合和缓存命中情况。

## 4. 优化版本 B：Triton 手写（需 GPU，未实测）

> [!warning] 本节代码需 GPU 运行，**未实测**。本机无 GPU，仅做 Python 语法级检查（ast.parse 通过）与 API 逐条对照 [[Triton kernel开发]]（`tl.load/tl.store/tl.sum/program_id/cdiv` 均为 Triton 3.9.0 现行 API，查新见 §11）。上 GPU 前须过 §7 数值检查与 §8 基准。

一行一个 program，整行载入、fp32 累加、原地完成归一化与 $\gamma$ 乘，**单 kernel 单遍读、单遍写**：

```python
import torch, triton, triton.language as tl

@triton.jit
def rmsnorm_kernel(x_ptr, g_ptr, y_ptr, stride_row, D, eps,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)                 # 每 program 处理一行（block 级抽象，见 [[Triton kernel开发]]）
    offs = tl.arange(0, BLOCK)
    mask = offs < D                        # 非整块 D 的边界 mask（§6）
    x = tl.load(x_ptr + row * stride_row + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D         # mask 补 0 不影响 sum；分母必须用 D，不是 BLOCK（§6）
    rstd = 1.0 / tl.sqrt(ms + eps)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * g                       # 全在寄存器里，中间结果不落 HBM
    tl.store(y_ptr + row * stride_row + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

def rms_norm_triton(x, gamma, eps=1e-6):
    N, D = x.shape
    if not (x.is_contiguous() and gamma.is_contiguous() and gamma.shape == (D,)):
        raise ValueError("expected contiguous x[N, D] and gamma[D]")
    BLOCK = triton.next_power_of_2(D)      # D=4100 时 4100 个有效位置，4092 个补零
    y = torch.empty_like(x)
    rmsnorm_kernel[(N,)](x, gamma, y, x.stride(0), D, eps, BLOCK=BLOCK, num_warps=8)
    return y
```

要点：

- **累加精度**：`tl.load(...).to(tl.float32)` 后再平方求和。bf16 直接累加的误差实测见 §7（相对误差 1.45e-3 均值，会让归一化尺度漂移）。Triton 不自动升精度，必须显式 cast。
- **`num_warps` 按 D 选**：D=4096（BLOCK=4096，fp32 共 16 KiB/program）配 8 warps；可用 `@triton.autotune` 搜（用法见 [[Triton kernel开发]] §3.5）。
- **大 D** 时测量寄存器压力与溢出。单块方案资源开销过大时，可以分段归约，再重新读取输入做缩放。切换阈值依赖设备和编译结果。
- **fused_add_rmsnorm 变体**（residual 加法一起融，`res += x` 后对 `res` 归一化，输出 norm 结果和新 residual）是 vLLM/SGLang decode 路径的标准形态，官方参考实现在 FlashInfer 的 `include/flashinfer/norm.cuh`（Python API `flashinfer.norm.fused_add_rmsnorm(input, residual, weight, eps)`，就地更新，见 [flashinfer.norm 文档](https://docs.flashinfer.ai/api/norm.html)）。融合收益的通用理论（减 HBM 往返 + 减 launch）同样引 [[fused kernel融合算子]]，不在此重复。
- 2026 年社区仍有该 kernel 的活跃性能迭代（FlashInfer [issue #2771](https://github.com/flashinfer-ai/flashinfer/issues/2771)：vLLM 的 RMSNorm 比 FlashInfer 版快，重读输入模式的 rework），说明"已融合"不等于"到顶"。

## 5. 访存量推导：逐版本字节账

**负载记号**：$N$ 行 × $D$ 列，元素 $s$ 字节。示例负载 $N=4096, D=4096$, bf16（$s=2$ B）→ 输入 $4096\times4096\times2$ B = **32 MiB**。归约中间量（$N\times s$ ≈ 8 KiB）和 $\gamma$（$D\times s$ = 8 KiB）比主量小 3 个数量级，账里忽略但列出。

**eager 逐 kernel 账**（对应 §2 的 6 次派发，bf16）：

| # | op | 读 | 写 | 说明 |
|---|---|---|---|---|
| 1 | `pow(2)` | x：32 MiB | t1：32 MiB | 平方临时落 HBM |
| 2 | `mean(-1)` | t1：32 MiB | ms：8 KiB | 归约 |
| 3 | `add(eps)` | ms | ms | 微小 |
| 4 | `rsqrt` | ms | r | 微小 |
| 5 | `x * r` | x：32 MiB | t3：32 MiB | **x 第二遍读** |
| 6 | `t3 * gamma` | t3：32 MiB | y：32 MiB | **x 系第四遍读取（x×2 + t1 + t3）** |
| | **合计** | **128 MiB** | **96 MiB** | **总计 224 MiB** + 6 次 launch + 2 份 32 MiB 临时显存 |

**融合版**（Triton 单 kernel 或 Inductor 融合）：读 x 一遍 32 MiB + $\gamma$ 8 KiB，写 y 一遍 32 MiB → **总计 64 MiB**，归约中间在寄存器（Triton）或 16 KiB 小 buffer（Inductor，§3 日志实录）。

**削减比：224 MiB ÷ 64 MiB = 3.5×**（分母=融合版总流量，分子=eager 总流量，同一负载）。

**算术强度**。每行 $D$ 次平方、$D-1$ 次归约加及 $2D$ 次逐元素乘法，另有常数次标量操作。忽略小向量和标量项，融合版 bf16 每元素约 4 FLOP、读写 4 B，约 1 FLOP/B。先检查内存带宽，再查归约、同步和启动开销。

**按假设带宽估算耗时**。为便于复算，暂按表中峰值的 80% 和上述逻辑流量计算。

| | A100（HBM 2.0 TB/s，有效 1.6 TB/s） | H100（3.35 TB/s，有效 2.68 TB/s） |
|---|---|---|
| 融合版 64 MiB | 64 MiB ÷ 1.6 TB/s ≈ **42 μs** | ≈ 25 μs |
| eager 224 MiB | ≈ 147 μs | ≈ 88 μs |

42 μs 是 1.6 TB/s 下的估计值。若数据命中缓存或有效带宽高于假设，耗时可以更短。需用设备计数器区分逻辑字节量和实际 HBM 流量。

**训练负载量级**（7B，$L=32$，$D=4096$，bf16，推算非实测）：forward 每 token 的 RMSNorm 总流量 = 2 norm × 32 层 × (读+写 $2\times4096\times2$ B) = 1 MiB/token（融合后）；eager 是 3.5 MiB/token，再加 backward 约翻倍。大 $B\times S$（如 4096 tokens）时全程 RMSNorm 流量 fused ≈ 4 GiB/step 量级，占 HBM 总流量的比例随 batch 增大而上升（权重读 14 GiB 被 batch 摊薄）——这是"训练大 batch 时 norm 值得融合"的量级依据。

## 6. 非整块形状与 mask 处理

三个不同的"非整"维度，处理方式不同：

1. **N（行数）非任何倍数**：无关紧要。grid = (N,)，每 program 一行，没有尾块问题。
2. **列数不能被块宽整除时的处理**。$D=4100$ 按 1024 列分块，前四块共 4096 列，尾块有 4 列有效。若按 8192 列一次处理，有 4092 列补零。使用 `mask = offs < D` 和 `tl.load(..., other=0.0)`。
   - **sum 不受影响**（补的是 0），但 **mean 的分母必须是 D 不是 BLOCK**：用 BLOCK 会把 padding 也算进平均，数值直接错。这是非整块最经典的 bug。
   - CPU 实跑验证（模拟 Triton 分块+补零语义，D=4100, BLOCK=1024，fp32）：

```
D=4100, BLOCK=1024: 分块+mask mean-square vs 全量: max|diff|=2.384e-07
```

（fp32 归约顺序差异的合法舍入差，[[数值一致性测试]] §2.2 的浮点非结合性。）
3. **D 本身变化**（MoE 不同 expert 的 hidden、多模态 projector）：`D` 作为运行时标量参数传入，`BLOCK` 用 `next_power_of_2(D)` 动态定；若走 `@triton.autotune`，`key=['D']` 必须列上，否则换 D 沿用旧配置（[[Triton kernel开发]] 误区 3）。

1024 的整数倍也可能需要 mask。例如 D=5120 时，本例选择 BLOCK=8192，还有 3072 个无效位置。只在能保证所有访问都在界内时才能省掉 mask。

## 7. dtype 与误差检查（CPU 实跑数据）

**口径**：`torch.allclose(a, b, atol, rtol)`，判据 $|a-b|\le \text{atol}+\text{rtol}\cdot|b|$。**库内基准** atol=1e-8/rtol=1e-5 是 PyTorch 默认（fp32 同路径才可能过）；bf16/fp16 输出本身带合法舍入差，须放宽（bf16 ≈ atol 1e-2/rtol 2e-2），量级依据见 [[数值一致性测试]] §4.2。

**实测一：融合 vs eager 的 bf16 精度**（N=4096, D=4096，参考=bf16 输入升 fp32 计算的路径，torch 2.8.0 CPU）：

| 实现 | max 绝对差 | max 相对差 | mean 相对差 |
|---|---|---|---|
| eager bf16 | 0.1105 | 1.31e-2 | 3.09e-3 |
| torch.compile 融合 bf16 | **0.0312** | **3.89e-3** | **1.40e-3** |

输出量级 $|y|\le 12.9$，bf16 在 [8,16) 区间的 ULP=0.0625，eager 的 0.1105 ≈ 2 ULP，融合版 0.0312 < 1 ULP。**融合不只快，还更准**：中间结果全程 fp32/寄存器，少了 2 次 bf16 中间舍入（pow 临时、乘 rstd 临时）。fp32 下融合与 eager 逐位一致（max diff=0，过库内基准 atol=1e-8/rtol=1e-5）。

**实测二：bf16 累加器陷阱**（同一输入，只改累加精度，D=4096）：

```
mean-square: bf16累加 vs fp32累加 相对误差 max=4.003e-03, mean=1.452e-03
```

归约累加器用 bf16 会引入 ~1.5e-3 的**系统性**尺度偏差（偏置非随机，因 bf16 舍入截断小项），乘上 $L$ 层反向传播会累积。所以 Triton 代码里必须 `.to(tl.float32)` 后再平方求和（§4），FlashInfer 的 `norm.cuh` 同样在块内用 float 累加。

**实测三：纯相对误差在近零处爆炸**（回归脚本踩到，N=4096, fp16）：fp16 的纯 max 相对误差达 2.6e-2，超过 2e-2 阈值判 FAIL；改用组合容差 $|a-b|\le 10^{-2}+2\times10^{-2}|b|$ 后 18 个用例全过（违例元素 0）。原因：$|y|\to 0$ 时分母趋零、相对误差发散——**这正是 atol 存在的理由**（[[数值一致性测试]] §4.2），写 dtype 检查时别用纯 rel 当判据。

> [!warning] 误区：拿 fp32 口径去卡 bf16
> bf16 只有 7 位尾数（[[数值类型与精度]]），输出本身 1-2 ULP ≈ 1e-2 量级相对差是 dtype 的物理精度，不是 bug。atol=1e-8/rtol=1e-5 卡 bf16 必然假阳。正确做法：fp32 路径用库内基准严判，bf16/fp16 用组合口径放宽判，两层都跑（§10 脚本即此结构）。

## 8. 设备基准方案（未实测，上 GPU 后照此执行）

口径全部对齐 [[benchmark与regression test]]（CUDA event、预热、多次中位、锁频），此处只列 RMSNorm 特有的部分：

- **计时**：CUDA event（非 wall clock，host launch gap 会污染单 kernel 计时）；`torch.cuda.synchronize()` 后读。
- **warmup** 5-10 次（稳 L2/时钟）后计 50-100 次，取中位数 ± MAD（GPU 时钟波动 5-10%，单次不可信）。
- **锁频**：`nvidia-smi -lgc <min>,<max>` + `-pm 1`（命令与理由见 [[benchmark与regression test]] §3.7）。
- **输入固定**：seed 固定、预分配同一 tensor 复用（避免 allocator 干扰，链 [[CUDA allocator与memory pool]]）、dtype 显式指定（bf16 vs fp32 的字节账差 2×）。
- **带宽口径**。用逻辑读写量除以耗时得到算法有效带宽。若要评估 HBM 利用率，用设备计数器测得的 DRAM 吞吐除以对应峰值。两者在缓存命中时可能相差很大。
- **负载矩阵**：N ∈ {1（decode 形态）, 128, 4096（prefill/训练形态）} × D ∈ {4096, 4100} × {bf16}。decode 形态额外报"6 次 launch 合 1"的墙钟差（用 CUDA Graph 或非 graph 各测一遍）。

**预期观察（可证伪的预测，标注未实测）**：
1. N=4096、D=4096 时，以 1.6 TB/s 估计，fused 和 eager 的访存耗时约 42 μs 和 147 μs。对照实际 DRAM 字节量、带宽及内核间隙解释差异。
2. N=1 时检查主机派发间隙。分别测量开启和关闭 CUDA Graph 的端到端时间，判断减少派发是否有效。

**证伪条件**：
1. fused 耗时 **>** eager 总和 → 融合失败（大概率：归约跨 warp 同步开销 / BLOCK 太大 spill 到 local memory——ncu 看 `launch__occupancy_limit_registers` 与 Warp State 的 `stall_sync`）。
2. 带宽利用率 < 40% → kernel 没喂满 HBM（grid 太小：N=1 时只有 1 个 program，SM 几乎全空——需要一行拆多 program 的版本，FlashInfer issue #2771 讨论的正是这类重排）。
3. step 级没收益但 kernel 级有 → Amdahl/launch 掩盖（§9），不是 kernel 的错。

## 9. 为什么单算子加速未必缩短 step

**Amdahl 定律**。假设其他工作不变，算子占串行耗时比例为 $f$，实测加速比为 $s$，则整步加速为 $1/[(1-f)+f/s]$。下表示例取 $s=3.5$。字节量的比值不能直接限定加速比。

| 场景 | $f$ | $s$ | step 加速 |
|---|---|---|---|
| 大 batch 训练（GEMM/attention 主导） | 1% | 3.5 | 1/(0.99+0.01/3.5) = 1.0072 → **0.7%** |
| 训练，norm 占比偏高 | 3% | 3.5 | 1/(0.97+0.03/3.5) = 1.0219 → **2.2%** |
| 小 batch decode（launch/kernel 主导） | 20% | 3.5 | 1/(0.8+0.2/3.5) = 1.167 → **16.7%** |

三个独立机制，各给反例数字：

1. **Amdahl 吃掉收益**（上表第一行）：单算子 3.5× 很亮眼，step 只快 0.7%——花一天写 kernel 换 0.7%，不如去查通信 overlap。这就是 §1 "先 profile 算占比"的数学根据。
2. **kernel 间隙/launch 开销掩盖收益**：7B 小 batch decode，RMSNorm kernel 2 μs → 0.8 μs（省 1.2 μs），但 32 层 × 2 次 = 64 个 kernel 每个 CPU 侧 launch+调度 ~8 μs，GPU 大部分时间在等 CPU。省下的 GPU 时间（1.2 μs × 64 = 77 μs）落在 CPU 是瓶颈的区间里，**step 时间纹丝不动**。此场景正解是 CUDA Graph 压 launch（[[推理 CUDA Graph]]），graph 之后 kernel 内时间才重新可见。
3. **接近带宽上限**。若已接近可持续带宽，可尝试融合相邻算子减少流量。先确认这些访存位于关键路径，再比较整步时间。

> [!note] 与库内既有结论的关系
> "融合提 $I$" 的通用理论、Amdahl 在整训加速里的用法、launch 开销量级分别在 [[fused kernel融合算子]]、[[MFU与算术强度]]、[[kernel launch overhead]]；本节是把三者压到 RMSNorm 这一个算子上的具体数字版，不重复推导。

## 10. 回归守护（用第 20 章回归测试留住结果）

下面的 CPU 脚本使用 PyTorch 2.8，逐项打印 18 种形状与精度组合的前向误差，遇到非有限值或超差时返回失败。反向误差和设备峰值显存需另测。

```python
# rmsnorm_regression.py — RMSNorm 回归守护（CPU 可跑）
import torch, sys
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64   # 18 个 dtype/shape 组合超默认 recompile 上限 8

def rms_norm_ref(x, gamma, eps=1e-6):
    ms = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * gamma

@torch.compile
def rms_norm_fused(x, gamma, eps=1e-6):      # 被 Guardian 守护的实现（GPU 后换 Triton 版）
    ms = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * gamma

CASES = [(N, D, dt) for N in (1, 128, 4096) for D in (4096, 4100)
         for dt in (torch.float32, torch.bfloat16, torch.float16)]

fail = 0
for N, D, dt in CASES:
    torch.manual_seed(0)
    x = torch.randn(N, D).to(dt); g = (torch.randn(D) + 0.5).to(dt)
    y_ref = rms_norm_ref(x.float(), g.float())     # fp32 参考路径
    y_new = rms_norm_fused(x, g).float()
    diff = (y_new - y_ref).abs()
    tol = (1e-5 + 1e-5 * y_ref.abs()) if dt == torch.float32 else (1e-2 + 2e-2 * y_ref.abs())
    bad = ~torch.isfinite(y_new) | ~torch.isfinite(y_ref) | (diff > tol)
    fail += bool(bad.any())
    print(f"[{'PASS' if not bad.any() else 'FAIL'}] N={N:5d} D={D} {str(dt):20s} "
          f"max|d|={diff.max().item():.3e} 违例元素={int(bad.sum())}")
sys.exit(1 if fail else 0)
```

**CPU 实跑结果（2026-12-28，torch 2.8.0）：18/18 PASS，0 违例元素**。摘录（完整 18 行同构）：

```
[PASS] N=    1 D=4096 torch.float32        max|d|=9.537e-07 违例元素=0
[PASS] N= 4096 D=4100 torch.bfloat16       max|d|=5.551e-02 违例元素=0   # bf16 输出 ULP 级合法差
[PASS] N= 4096 D=4096 torch.float16        max|d|=3.903e-03 违例元素=0
```

守护逻辑：数值上界（组合容差）+ 边界形状（非整块 D、N=1）+ dtype 矩阵 + 固定 seed。日后换 Triton/FlashInfer 实现，同一脚本换掉 `rms_norm_fused` 即可回归数值；GPU 环境再补带宽/耗时基线（§8 口径）与 [[数值一致性测试]] 的跨设备条目。

## 11. 查新记录（2026-12-28）

- **Triton 稳定版**：3.9.0（2026-10-27 发布；3.8.0 2026-08-28、3.7.1 2026-06-17、3.6.0 2026-01-20）。来源：[GitHub Releases](https://github.com/triton-lang/triton/releases)、[PyPI](https://pypi.org/project/triton/)。本篇 Triton 代码用的 `tl.load/store/sum/program_id/arange/cdiv` 是跨 3.x 稳定的核心 API，未用任何 3.8+ 新特性，3.6-3.9 均可编译（推断，未实测）。
- **库内 [[Triton kernel开发]] 时效性核对**（只读未改）：其 API 用法（块级原语、mask、autotune、num_warps/num_stages、swizzle 手写）与 3.9.0 一致，**未发现过时结论**；该笔记未覆盖 2025-2026 新增的 Gluon 编程层（当前 [官方文档](https://triton-lang.org/) 已把 Gluon 列为主要教程线）——是否补录待主编决定，不在本篇职责内。
- **参考实现引官方仓库**：FlashInfer `include/flashinfer/norm.cuh` / [flashinfer.norm](https://docs.flashinfer.ai/api/norm.html)（0.7.8）；性能演进旁证 [issue #2771](https://github.com/flashinfer-ai/flashinfer/issues/2771)。

---

相关: [[整体目录#47+. 算子优化实战|算子优化实战]] | [[Roofline模型]] | [[GPU内存层级]] | [[Triton kernel开发]] | [[fused kernel融合算子]] | [[ncu (Nsight Compute)]] | [[nsys (Nsight Systems)]] | [[kernel launch overhead]] | [[torch.compile]] | [[Inductor]] | [[数值一致性测试]] | [[benchmark与regression test]] | [[CUTLASS与GEMM]] | [[grouped GEMM]] | [[推理 CUDA Graph]] | [[数值类型与精度]] | [[layer norm]]
