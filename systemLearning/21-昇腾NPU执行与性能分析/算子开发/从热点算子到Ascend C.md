# 从热点算子到Ascend C

> **所属章节**: [[整体目录#112. 算子开发|算子开发]]
> **所属模块**: [[整体目录#二十一、昇腾 NPU 执行与性能分析|21-昇腾NPU执行与性能分析]]
> **别名**: Ascend C, 昇腾算子开发, Cube Vector, MTE, TBE, RMSNorm 算子
> **难度**: 高（依赖 [[昇腾服务性能采集与时间线对齐]]、[[Triton kernel开发]]、[[GPU内存层级]]）
> **来源**: CANN/Ascend C 官方编程指南（gitcode/hiascend）、ZJU HPC101 Lab 3.5（fused_add_rmsnorm 算例）、TorchNPU 官方文档（日期：2026-12-28 查新）；本机无 NPU，设备实验均"未实测"，标注哪些是 CPU 可验证的核算

**工程问题：采集已经指认 fused_add_rms_norm（残差加 + RMSNorm）拖慢 decode，在昇腾上怎么把它从"热点"落到一个 Ascend C 算子，并且和 GPU 侧（第 13 章 Triton 同算例）做一次公平比较？**

一句话回答：**先做字节核算确认它是带宽型访存算子，再按 NPU 的存储层级设计分块与三级流水（MTE2 搬入 → Vector 计算 → MTE3 搬出）；与 GPU 比较时必须钉死"同一输入形状、同一精度口径、同一耗时口径"，用"达到各自机器带宽的百分比"而不是原始微秒数下结论——跨硬件拿不同工作量的原始耗时比较没有意义。**

## 1. 从热点到算子的判定链

前置：用 [[昇腾服务性能采集与时间线对齐]] 的算子层导出（`kernel_details.csv` / `op_statistic.csv`）确认三件事：

1. 该算子占 step 时长的比例（占比 = Σdur / step 墙钟，分母写清是哪个窗口、多少 step）；
2. 每个 token 的调用次数（每层 2 次 RMSNorm 类调用 × 层数，对照 [[decoder-only architecture]]）；
3. 排除"调用次数虚高"（如未融合导致 add 和 rmsnorm 各一次）。

选 **fused_add_rms_norm** 作为算例的理由（与 vLLM 的实际算子对应，ZJU HPC101 实验亦用此算例）：
- decode 下按行归约、访存主导（下面字节核算证明）；
- 体小、每层都调，是 host 下发开销的放大器（融合动机见 [[一次decode在昇腾上的执行路径]]）；
- 数学简单到可以在 CPU 上写出逐元素对拍逻辑（伪代码可验证）。

## 2. NPU 的执行单元与存储层级（昇腾算子视角）

### 2.1 AI Core 的三类计算单元

| 单元 | 职责 | RMSNorm 用到吗 |
|---|---|---|
| **Cube** | 矩阵乘单元（fp16 下单次执行完成两个 16×16 矩阵乘，官方口径） | 否（无矩阵乘） |
| **Vector** | SIMD 向量单元，一条指令对多个操作数做同一运算；源/目的数据必须在 UB | 是（归约、逐元素乘加） |
| **Scalar** | 标量单元：循环控制、分支、地址与参数计算、指令发射 | 是（框架性开销） |

版本：Ascend C 官方编程指南"基本架构"（gitcode mirror），日期：2026-12-28。**部署形态**：A2/A3/950PR/950DT 用**分离模式**——Cube 与 Vector 各配 Scalar 调度器，形成 AIC/AIV 两类核，1:N 组合成一个 AI Core；部分推理卡用耦合模式（同核共享 Scalar）。写 Vector 算子时"核数"指 AIV 数，tiling 时应运行时查询而不是写死。

### 2.2 存储层级与搬运引擎（MTE）

官方定义（Ascend C 术语表/编程指南，日期：2026-12-28）：

| 层 | 作用 | 搬运引擎 |
|---|---|---|
| GM（+L2） | 外部内存，一切数据的家 | — |
| L1 | 通用暂存（可缓存 Cube 复用数据） | MTE2: GM→L1/L0A/L0B、GM→UB；MTE1: L1→L0A/L0B |
| L0A/L0B | Cube 输入（左/右矩阵） | MTE1/MTE2 |
| L0C | Cube 输出/累加 | FixPipe: L0C→GM/L1（可带格式转换） |
| **UB（Unified Buffer）** | **Vector/Scalar 的输入输出缓冲** | MTE2: GM→UB；MTE3: UB→GM、L1→GM |

与 GPU 对照（详见 [[GPU内存层级]] [[GPU执行模型]]）：

| 昇腾 | CUDA 侧类比 | 差异 |
|---|---|---|
| UB | 寄存器 + shared memory 的合体角色 | 编程时整块申请（TQue/TBuf），数据 32B 对齐（CUDA 合并访问 128B 量级） |
| Vector 指令（多元素 SIMD） | warp 级 SIMT | 一步显式处理一整段，程序员按"块"思维写 |
| L0A/L0B/L0C | Tensor Core 的 fragment 寄存器 | 对程序员可见程度更高 |
| MTE2/MTE3/MTE1/FixPipe | 异步 cp.async / DMA | 有编号的独立指令队列，可并行 |

> [!note] TBE 与 Ascend C 的关系（按官方文档核实）
> **TBE（Tensor Boost Engine）**是 CANN 早期的算子开发路径：基于 TVM 的 Python DSL、编译器自动做调度；**Ascend C** 是 C++ 原生算子语言，从 CANN 7.0 起成为华为推荐的自定义算子路径，程序员手动管理分块、片上内存、搬运与流水。两者在官方文档中仍并列存在（Ascend C/TBE/单算子 JSON 三条路）；第三方经验称 TBE 开发效率高约 3 倍但性能让 10–15%（非官方数据，仅作权衡参考，待核实）。结论：**追求极限性能、要控制流水线 → Ascend C；快速验证 → TBE 或直接调 aclnn。**

## 3. Ascend C 编程模型

核心抽象（名称均来自官方文档/ZJU 实验，日期：2026-12-28）：

- **TPipe**：管片上缓冲的分配，`TPipe.InitBuffer(...)` 在 kernel 启动前按字节划 UB。
- **TQue<TPosition, BUFFER_NUM>**：带队列语义的缓冲，生命周期 `AllocTensor → EnQue → DeQue → FreeTensor`；`BUFFER_NUM=2` 即**双缓冲**。`EnQue/DeQue` 内部自动插 MTE2→Vector、Vector→MTE3 的同步事件。
- **TBuf<TPosition>**：无同步语义的静态 UB，放常驻数据（如 weight）或 scratch。
- **TPosition**：`VECIN`（输入 UB，接 MTE2）/ `VECOUT`（输出 UB，接 MTE3）/ `VECCALC`（纯计算 UB）。
- **LocalTensor / GlobalTensor**：UB 视图与 GM 视图。
- **DataCopy / DataCopyPad**：GM↔UB 搬运；非 32B 对齐尾块用 `DataCopyPad`（`isPad` + padding 参数），或 `DataCopyExtParams`（blockCount/blockLen/srcStride/dstStride）描述分段。
- Vector 计算 API：`Add/Mul/Div/Sqrt/Rsqrt/Cast/Duplicate`，归约 `WholeReduce/BlockReduce` 等；`GetValue/SetValue` 走 Scalar，慢，只在边界用。
- 同步：TQue 自动插事件；同一流水线内部的 RAW 依赖**不保证**被自动处理，需 `PipeBarrier<PIPE_V>`（或编译器 `--cce-auto-sync`）。

开发工作流（与 Triton 对照）：

| 步骤 | Ascend C | [[Triton kernel开发]] |
|---|---|---|
| 生成骨架 | `msopgen` 按算子信息 JSON 生成 | 手写 `@triton.jit` |
| host 侧 | 算子原型注册 + **tiling 函数**（按 shape/平台算分块参数传给 kernel） | 无（grid 现算） |
| device 侧 | kernel：搬运→计算→回写，自己管流水 | 块级语义，编译器管 smem/同步 |
| 验证 | msOpST 单算子单测（CPU 侧对拍） | PyTorch 参考实现对拍 |
| 性能 | `msprof op`（Task Duration/利用率/带宽）+ `msprof op simulator`（CPU 上模拟流水线/时间线） | `triton.testing.do_bench` / [[ncu (Nsight Compute)]] |

## 4. RMSNorm 算子设计

### 4.1 数学与工作量核算（CPU 可验证）

fused_add_rms_norm 语义（对每行 $i$，hidden 维度 $H$）：

$$r_i = r_i + x_i,\qquad y_i = \frac{r_i}{\sqrt{\tfrac{1}{H}\sum_j r_{i,j}^2 + \varepsilon}}\odot w$$

**decode 算例**：batch=64 个 token、$H=4096$、bf16 输入。每次调用的字节移动（x、residual 读入，residual、y 写出，w 读入）：

$$64\times 4096\times 2\,\text{B}\times 4 + 4096\times 2\,\text{B} = 2\,\text{MiB} + 8\,\text{KiB} = 2{,}105{,}344\,\text{B} \approx 2.01\,\text{MiB}$$

在有效带宽 $B$ 下理论最短时长 $= 2.01\,\text{MiB}/B$。这一步是**算术，CPU 可直接核算验证**；它证明该算子是纯带宽型：FLOPs 仅 $O(\text{tokens}\times H)$ 的乘加与归约，算术强度极低，优化目标就是让搬运流水线打满（对照 [[Roofline模型]]）。

> [!warning] 耗时口径必须写全
> "fused_add_rms_norm 耗时 5 μs"是不完整结论。完整口径：输入形状 [64, 4096] bf16、每次调用、**设备 kernel 时长**（不含 host 下发）、在哪个 CANN/芯片版本上测得。含 host 下发的口径在 decode 小 shape 下可能翻数倍，两种口径不可混用。

### 4.2 设备侧 kernel 伪代码（流水线结构，逻辑可在 CPU 模拟）

```cpp
// 伪代码：仅表达分块与三级流水结构，非可编译代码（未实测，结构对照 ZJU Lab3.5 范式）
// tiling（host 侧算好传入）：每 AIV 处理 rowsPerCore 行；tileRows 行为一个搬运块
extern "C" __global__ __aicore__ void fused_add_rms_norm_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR y, GM_ADDR residual_out,
    TilingData tiling) {
  TPipe pipe;
  TQue<VECIN, 2>  inQueX, inQueRes;   // BUFFER_NUM=2 → 双缓冲
  TQue<VECOUT, 2> outQueY, outQueRes;
  TBuf<VECCALC> meanBuf;              // 归约中间量

  pipe.InitBuffer(inQueX,   tileBytes);   // tileBytes = tileRows*H*sizeof(bf16)
  pipe.InitBuffer(inQueRes, tileBytes);
  pipe.InitBuffer(outQueY,  tileBytes);
  pipe.InitBuffer(outQueRes,tileBytes);

  for (int t = blockIdx * tilesPerCore; t < (blockIdx+1) * tilesPerCore; ++t) {
    // 1. CopyIn（MTE2，与上一块的 Compute/Out 并行）
    LocalTensor<half> lx  = inQueX.AllocTensor();
    LocalTensor<half> lres= inQueRes.AllocTensor();
    DataCopy(lx,   x   + t*tileRows*H, tileLen);
    DataCopy(lres, residual + t*tileRows*H, tileLen);
    inQueX.EnQue(lx); inQueRes.EnQue(lres);

    // 2. Compute（Vector 流水线）
    auto ex = inQueX.DeQue<half>();   // DeQue 自动插 MTE2→V 同步
    auto er = inQueRes.DeQue<half>();
    for (int row = 0; row < tileRows; ++row) {           // 行内归约
      LocalTensor<float> acc = meanBuf.Get<float>();      // 归约中间量升 fp32（精度口径见 §5）
      // 语义：acc = sum(res[row,j]^2)/H；实现用 WholeReduce/BlockReduce + Cast
      // er[row] += ex[row]（Add）；y[row] = er[row]*Rsqrt(acc+eps)*w（Mul/Rsqrt/Mul）
    }
    outQueY.EnQue(...); outQueRes.EnQue(...);            // EnQue 自动插 V→MTE3 同步
    ... FreeTensor / 回写 GM（MTE3） ...
  }
}
```

设计要点：
- **分块**：按行切（行间独立，天然并行）；tile 大小由 UB 容量反推（`tileBytes ≤ UB 可用量`，运行时查询，不写死）。尾块行数不足时用 `DataCopyPad` 或 Scalar 补齐。
- **流水**：CopyIn(MTE2) / Compute(Vector) / CopyOut(MTE3) 三条指令队列并行；`BUFFER_NUM=2` 保证第 $t+1$ 块搬入时第 $t$ 块在算——双缓冲。
- **归约精度**：行内平方和用 fp32 累加（与 GPU 侧 Triton 写法的 `tl.sum(..., axis=1)` 升 fp32 口径对齐——**这正是"精度口径"要钉死的点**）。

### 4.3 验证与量测步骤（未实测，写运行条件与预期）

1. `msopgen` 生成骨架，填 tiling 函数与 kernel；`msOpST` 做单算子数值对拍（CPU 参考实现用 numpy 写，两版输出做逐元素 `allclose`，rtol/atol 与 bf16 精度匹配，如 1e-2/1e-2——CPU 可先验证参考实现本身）。
2. `msprof op --kernel-name=...` 拿 Task Duration、带宽、单元利用率；预期：搬运量接近 §4.1 核算的 2.01 MiB、Vector 利用率低（本算子非计算型）、瓶颈在 MTE。
3. `msprof op simulator --soc-version=Ascend910B4` 在 CPU 上模拟流水线与同步事件，先于上板判断双缓冲是否真的重叠了。
4. 证伪：若上板后 Task Duration 远大于 2.01 MiB/B（B 用同机 `DataCopy` 大块实测的稳定带宽做分母），说明流水没打满（查 tile 太小/队列深度不足/尾块）。

## 5. 与第 13 章 GPU 同算例的公平比较协议

**规则：先钉死四个口径，再比数值；比较的量是"带宽利用率"，不是原始微秒。**

| 口径 | 固定成什么 | 为什么 |
|---|---|---|
| 输入形状 | 同一 shape（如 [64, 4096] bf16，decode 算例）与同一融合语义（fused add + rmsnorm，不是裸 RMSNorm vs 裸 LayerNorm） | 工作量 = 字节移动量，由 shape 决定 |
| 精度 | 计算精度 bf16、归约中间精度 fp32，两侧声明 | 中间精度不同会改变带宽与数值 |
| 耗时口径 | 设备 kernel 时长，不含 host 下发；分母=每次调用（另报每 token） | [[kernel launch overhead]] 两侧 host 开销量级不同，含 host 的数不可比 |
| 机器基线 | 各自机器的可达带宽（大块 DataCopy / cudaMemcpy 实测） | 硬件 HBM 带宽不同（例：A100 80GB SXM 标称 2039 GB/s，规格书口径；910B 的标称带宽**待核实**，以实测为准） |

结论的表达方式示例（模板，**数值未实测**）：*"在 [64,4096] bf16、每调用口径下，Ascend C 版 fused_add_rms_norm 达到本机可达带宽的 X%，Triton 版（[[Triton kernel开发]] 第 13 章算例）达到其本机的 Y%；两者各自的理论下界均为 2.01 MiB/B。"*

> [!warning] 避免拿不同工作量比较（高频错误）
> - NPU 上跑融合版、GPU 上跑未融合版 → 字节移动量差近一倍，"NPU 快/慢"的结论无效。
> - 一个用 bf16、一个用 fp16 甚至 fp32 输入 → 带宽占用直接变。
> - 一个含 host 下发、一个不含 → 小 shape 下 host 项可能反超 kernel 项（见 [[一次decode在昇腾上的执行路径]]）。
> - decode shape [64,4096] 和 prefill shape [8192,4096] 比 → 前者受 host/发射开销占比支配，后者才是纯带宽型，结论不能互推。

## 6. 算子改完了怎么知道服务变快了

单算子快 ≠ 服务快，闭环要回到采集：同一回放负载、同窗口（方法见 [[昇腾服务性能采集与时间线对齐]]），比较该算子在 `op_statistic.csv` 的占比与 ITL 分布。decode 小 shape 下该算子的瓶颈一半在 host 下发——此时正确动作可能不是改 kernel，而是确认 Npugraph_ex 是否已把 add+rmsnorm 融合（vLLM-Ascend 编译期 FX 融合的官方示例恰是此对，版本：v0.15.0rc1 起 Npugraph_ex 默认开，日期：2026-12-28），或走图模式消除下发。

## 7. 误区汇总

> [!warning] 误区
> 1. 拿 RMSNorm 的 msprof 时长跟 GPU 上**另一个算子/另一种精度/另一个 shape** 的耗时比。
> 2. 把 Cube/Vector 当成 GPU 的 SM——AIC/AIV 是分离的两类核（A2/A3/950 上），Vector 算子的并行度由 AIV 数决定。
> 3. 忽略 32B 对齐：尾部非对齐块不用 `DataCopyPad` 会错或慢。
> 4. 认为双缓冲必然加速：队列深度 2 只是给重叠创造条件，tile 太小时搬运启动开销反而占主导（simulator 先验证）。

---
相关: [[昇腾服务性能采集与时间线对齐]] [[一次decode在昇腾上的执行路径]] [[Triton kernel开发]] [[fused kernel融合算子]] [[GPU内存层级]] [[GPU执行模型]] [[Roofline模型]] [[ncu (Nsight Compute)]] [[layer norm]]
