# 一次decode在昇腾上的执行路径

> **所属章节**: [[整体目录#110. 执行路径|执行路径]]
> **所属模块**: [[整体目录#二十一、昇腾 NPU 执行与性能分析|21-昇腾NPU执行与性能分析]]
> **别名**: vLLM-Ascend decode path, torch_npu execution, aclGraph, torchair, host bound
> **难度**: 高（依赖 [[vLLM scheduler]]、[[model runner]]、[[推理 CUDA Graph]]）
> **来源**: vLLM-Ascend 官方文档与 Release Notes（日期：2026-12-28 查新）、CANN/TorchNPU 官方文档、Ascend gitcode 官方编程指南；本机无 NPU，所有设备侧结论均标注证据来源或"未实测"

**工程问题：一次 decode step 从 vLLM 调度器选出批次，到 NPU 上真正算完写回 KV cache，中间哪些环节在主机 CPU 上跑、哪些真正占用设备？为什么 decode 小批次时主机下发开销能吃掉 step 的大头？**

一句话回答：**调度、拼 batch、算子下发（调 CANN aclnn API）都在主机上；只有设备 task（算子二进制在 AI Core 上的执行、HCCL 通信、DMA 搬运）真正占用 NPU。** decode 时每层模型要下发几十个算子，单算子设备执行时间只有微秒级，主机侧逐个走 aclnn 调用的开销与之同量级甚至更大，于是 step 时间由主机"喂得快不快"决定（Host Bound）。图执行（ACLGraph/torchair）就是把这个逐算子下发折叠成一次主机调用。

## 1. 全链路总览

```
vLLM-Ascend 服务（每个 TP rank 一个 worker 进程）
│
├─ [CPU] Scheduler：选 batch（decode step：running 队列 + 新完成的 prefill）
│    └─ 调度约束：KV block 余量、max_num_seqs、prefix cache 命中 → 见 [[vLLM scheduler]] [[KV block manager]]
├─ [CPU] 拼输入：input_ids / positions / slot_mapping（KV 落盘槽位）/ block_table
│    └─ 张量搬运：H2D（host→NPU 内存拷贝，占 PCIe/UB，设备侧 DMA 参与）
├─ [CPU] Model Runner（V2）：逐层 forward
│    ├─ attention backend（如 FlashAttention/FusionAttention 系，昇腾原生实现）
│    └─ 每个 PyTorch 算子调用 → torch_npu → CANN Runtime
│         ├─ [CPU] 查算子元信息、准备 workspace、组 task、入队到 stream（aclrtStream）
│         └─ [NPU] task 被 stream 按序调度到 AI Core / 通信单元执行
└─ [CPU] 采样 + 输出回传（D2H）
```

与 GPU 侧的对应关系：Scheduler/Runner 结构就是 vLLM V1/V2 引擎本身（见 [[请求生命周期]] [[continuous batching的调度实现]]），vLLM-Ascend 换掉的是最底下两层——`device="cuda"`→`"npu"`、CUDA Runtime→CANN Runtime、NCCL→HCCL（见 [[HCCL与昇腾通信栈]]）。图模式复用上游 `cudagraph_mode` 语义，把 CUDA Graph 换成 NPUGraph/torchair GE 图（见 [[推理 CUDA Graph]] 对照）。

> [!note] 版本现状（日期：2026-12-28）
> - vLLM-Ascend 稳定版 **v0.30.0.post2**（2026-12-08 发布，GitHub Releases 标记 Latest），验证栈：CANN 9.2.1 / torch_npu 2.10.0.post7 / Triton Ascend 3.6.0.post2。开发分支 RC 为 **v0.35.0rc1**（2026-12-22）：PyTorch 2.13.0 / torch_npu 2.13.0.post1+dev / CANN 9.3.0。本文以稳定版口径描述，rc 特性单独标注。
> - Model Runner V2 自 v0.32.0rc1 起为默认执行路径，V1 已在 v0.34.0rc1 移除（版本：vLLM-Ascend Release Notes，日期：2026-12-28）。
> - torch_npu 已于 2026-07 统一更名为 **TorchNPU**（社区品牌 Ascend for PyTorch），包名与文档仍常见 `torch_npu` 写法。注意官方文档存在**两条并行版本线**：更名后的 **TorchNPU 26.1.X/26.2.X** 新线（昇腾社区文档当前主推）与更名前的 **torch_npu 2.x** 旧线（vLLM-Ascend 稳定栈钉的 2.10.0.post7 属此线）；两条线的逐版本映射关系未公开核实到（**待核实**），本文引用的 TaskQueue 等机制两条线均收录，具体默认值以所用版本文档为准。
> - 硬件：910B（A2 产品）、910C（A3 产品，如 Atlas 800I A3）、A5（UBX/PCIe）、950PR（2026-Q1 上市、推理）、950DT（训练，v0.35.0rc1 围绕其部署）。

## 2. 逐层拆解

### 2.1 调度批次与模型输入

Scheduler 根据 token 预算和 KV 块余量选择请求。模型执行端准备输入 ID、槽位映射和块表。具体版本可能复用设备上的状态或分批传输元数据。查时间线时分别标出主机准备、拷贝和设备等待，核对实际传输次数。长上下文排查见 [[昇腾长序列推理排障]]。

### 2.2 torch_npu 层：PyTorch 算子怎么变成 CANN 调用

`import torch_npu` 后，PyTorch Dispatcher 上注册了 npu 后端：`x.to("npu")`、`torch.add(...)` 等 ATen 调用被分发到 npu 实现，实现内部调用 CANN 的 **aclnn 算子 API**（形如 `aclnnAdd` 的主机侧 C 接口）。这条链对照 GPU 侧就是 `Dispatcher → ATen → CUDA kernel launch`（见 [[Dispatcher]] [[kernel launch overhead]]）。

关键点：**aclnn 调用返回 ≠ 算子已执行**。它只完成"元信息查询、workspace 准备、task 组装并入队"，是异步的；算子真正执行完要等 stream 上的同步点（`torch.npu.synchronize()` 或事件）。这与 `cudaLaunchKernel` 立即返回、kernel 稍后执行完全同构。

### 2.3 CANN Runtime 层：下发与执行

- 主机侧：每个算子对应若干 device task，入队到 aclrtStream；`TASK_QUEUE_ENABLE` 控制下发并行化——Level 1 把 aclnn 调用挪到二级流水线程并行执行，Level 2 再把 workspace 相关任务也挪过去（版本：TorchNPU 26.x 官方文档 TaskQueue 并行下发，日期：2026-12-28）。这就是昇腾侧对付 Host Bound 的官方手段，对应 GPU 侧少 kernel launch / CUDA Graph 的动机。
- 设备侧：task 由设备调度器按序执行，占用 AI Core（计算）或通信链路（HCCL 集合通信走 HCCS/UB/RoCE，见 [[HCCL与昇腾通信栈]]）。

### 2.4 主机发起 vs 真正占设备

| 类别 | 例子 | 占 NPU 吗 |
|---|---|---|
| 主机发起、不占设备 | Scheduler 选 batch、拼输入、算子元信息查询、task 组装入队、Python/C++ 前向胶水代码 | 否 |
| 主机发起 + 设备执行 | H2D/D2H 拷贝（DMA 占设备侧内存通道） | 部分 |
| 真正占设备 | 算子二进制在 AI Core 执行、HCCL 通信、算子内 GM↔片上搬运 | 是 |

判断口径与 nsys 上看 CUDA API 行 vs kernel 行一致：**profiler 里主机 API 段与设备算子段是两列时间**，step 时间减去设备算子总时长，剩下的就是主机/空洞占比（操作方法见 [[昇腾服务性能采集与时间线对齐]]）。

## 3. 路径一：普通执行（eager）

```text
每层 forward（Python）:
  q = x @ W_q            # torch.matmul → npu 实现 → aclnnMatmul（主机，~几十 μs 级）
                          # → task 入队 → 设备 AI Core 执行（微秒~毫秒）
  attn = flash_attn(...)  # 昇腾 attention backend → 同样逐算子下发
  norm = rms_norm(x)      # ...
  dist.all_reduce(...)    # TP 层后：HCCL 通信算子，同样主机发起、设备执行
```

一次 decode step 跨几十层 transformer，每层十几个算子，全部逐个走"主机 aclnn → 入队 → 设备执行"。当 batch 小、算子设备时长只有几微秒时，**主机下发与设备执行并行度不足，step 时间 = 主机串行下发时间**——这就是 Host Bound 的机制定义（TorchNPU 官方称为 Host Bound 模型：Device 上 task 执行比 Host 下发快）。

验证手段（**未实测**，写明操作与预期）：
1. `torch_npu.profiler` 采一个 decode step（方法见 [[昇腾服务性能采集与时间线对齐]]），看 `step_trace_time.csv` / timeline 中"设备算子总时长 / step 墙钟"比值。比值低（如 <50%）即 Host Bound。
2. 设 `TASK_QUEUE_ENABLE=1/2` 重跑同负载：ITL 改善明显 → 证实下发是瓶颈（证据：对比实验）。
3. 证伪条件：若提高 batch 后设备算子占比上升、step 时间随设备时长线性增长，说明已进入设备 bound，继续压 host 无收益。

## 4. 路径二：图执行

图执行的本质：**把"逐算子的主机下发"在结构上消除**，一次主机调用驱动一整段设备任务序列。昇腾侧有两条成熟路径：

### 4.1 ACLGraph（当前默认）

- 机制：`torch.npu.NPUGraph` 提供 capture/replay 语义，对齐 CUDA Graph：capture 阶段照常执行一次并记录任务序列，replay 时一次主机调用下发整段（版本：vLLM-Ascend v0.9.0rc1 起引入，日期：2026-12-28 官方文档）。
- 上层配套 **Npugraph_ex**（编译期 FX 图优化，默认开启，v0.15.0rc1 起）：在 capture 前做算子融合（官方例：add + rms_norm 融成单 kernel），同时减少图内节点与 host 开销。
- 配置：复用上游 `compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE" | "FULL" | "FULL_DECODE_ONLY" | "PIECEWISE" | "NONE"}`；昇腾特有 `additional_config={"ascend_compilation_config": {"enable_npugraph_ex": ..., "enable_static_kernel": ..., "enable_super_kernel": ...}}`。
- 约束（都是"图为什么回退"的入口，排障见 [[昇腾长序列推理排障]]）：
  - batch 必须 padding 到 capture sizes 列表内的静态形状（与 [[推理 CUDA Graph]] 同一套 vLLM 机制）；
  - capture 需要静态的 KV cache 地址/槽位，attention backend 要满足图约束（如 MLA 每 KV head 的 query head 数须为 {32,64,128}）；
  - capture 资源不足时报 `207008 / EL0009 "Stream resources are insufficient"`。
- 注意：**ACLGraph 与 `TASK_QUEUE_ENABLE=2` 原理冲突，不能同时开**（版本：verl 昇腾性能调优指南，日期：2026-12-28）——图模式本身就消除了逐算子下发，二选一。

### 4.2 torchair（GE 整图路径）

- 机制：torchair 继承 PyTorch Dynamo 模式，把 FX 图转成 **GE（Graph Engine）计算图**，由 GE 编译优化后整图执行：`Dynamo 捕获 → TorchAir 图优化 → GE 编译 → GE 可执行图`（版本：Gitee Ascend/torchair 与 TorchNPU 26.x 官方文档，日期：2026-12-28）。
- 与 ACLGraph 的差别：ACLGraph 是**运行时捕获/重放**（capture 仍跑一遍 eager），torchair 是**编译期整图下沉**（编译产物是 GE 图，运行时执行的不是逐 PyTorch 算子）。
- 版本轨迹：早期 vLLM-Ascend（v0.7~v0.10 时代）在 DeepSeek 系上主推 torchair graph mode（当时与 ACLGraph 并列，Qwen 系走 ACLGraph）；v0.30 稳定版口径下 ACLGraph+Npugraph_ex 是默认图路径，v0.13.0 起两者逻辑统一。**在 v0.30.0.post2 上写新代码应以 ACLGraph 为主线理解，torchair 作为面试补充的"另一条编译路径"。**

### 4.3 两条路径对照表

| 维度 | eager | ACLGraph | torchair GE |
|---|---|---|---|
| 主机下发次数/step | 每算子一次 | 每图一次（replay） | 每图一次 |
| 覆盖范围 | 全部动态 | capture 的静态形状段 | 编译出的整图 |
| 动态 batch | 天然支持 | 需 padding 到 capture sizes | 依赖图缓存/dynamic shape 支持 |
| 失败表现 | 无 | capture 失败→回退 eager | 编译失败→回退 |
| 深入 | — | [[推理 CUDA Graph]]（CUDA 侧同构） | [[torch.compile]]（Dynamo 捕获同构） |

## 5. 误区

> [!warning] 三个高频误区
> 1. **把主机 API 耗时当算子耗时**：profiler 里 aclnn 调用段在主机时间线上，设备算子时长在另一列；decode 小批次时两者差距巨大。
> 2. **"图模式 = 设备更快"**：图模式优化的是主机下发路径（消除 launch 开销 + 融合算子）。若负载本身设备 bound，图模式收益趋近于融合带来的那部分。
> 3. **图静默回退**：batch 超出 capture sizes 或 capture 失败后回退 eager，ITL 会突升但日志可能只有一行 warning——判断方法见 [[昇腾长序列推理排障]]。

## 6. 验证清单（本机无 NPU，均未实测，附证伪条件）

| 实验 | 操作 | 预期观察 | 证伪 |
|---|---|---|---|
| Host Bound 判定 | 固定回放负载，采 10 个 decode step，比设备算子总时长与 step 墙钟 | 小 batch 下主机占比显著 | 大 batch 下主机占比仍高 → 检查调度而非下发 |
| TaskQueue 收益 | 同负载设 `TASK_QUEUE_ENABLE=1` 与默认分别跑 | ITL 分布左移 | 无变化 → 非 host 下发瓶颈 |
| 图模式收益 | `cudagraph_mode` 从 NONE 到 FULL_DECODE_ONLY | 小 batch ITL 明显下降，大 batch 收益小 | 全 batch 无收益 → 设备 bound，收益上限是算子融合 |
| 图回退检测 | 逐步增大 batch 越过 max_cudagraph_capture_size | 越界处 ITL 阶跃 | 无阶跃 → capture 覆盖完整 |

---
相关: [[昇腾服务性能采集与时间线对齐]] [[推理 CUDA Graph]] [[vLLM scheduler]] [[model runner]] [[HCCL与昇腾通信栈]] [[kernel launch overhead]] [[昇腾长序列推理排障]]
