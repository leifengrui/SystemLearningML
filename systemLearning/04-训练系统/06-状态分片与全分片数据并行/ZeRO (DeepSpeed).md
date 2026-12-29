# ZeRO (DeepSpeed)

> **所属章节**: [[整体目录#4.6 状态分片与全分片数据并行|状态分片与全分片数据并行]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **别名**: Zero Redundancy Optimizer / ZeRO-1/2/3

## 1. 一句话定义

**ZeRO** 将数据并行组中的优化器状态、梯度和参数逐级分片，以减少每个 rank 对模型状态的重复存储。

> [!note] 解答：为什么标准 DP 每卡有重复状态？
> 常见 DDP 每张卡各持一份参数和优化器状态，各自处理不同样本，梯度同步后每卡各做相同的参数更新。反向传播期间各卡局部梯度不同，聚合后才作为同一全局梯度使用；激活由各卡输入决定，并非相同副本。ZeRO 利用同步之后的模型状态冗余，让不同 rank 更新不同参数分片，再通过通信准备后续计算。

> [!note] 解答：通信换速度、分片传输与创新
> ZeRO 主要用分片降低显存。ZeRO-1/2 更新后通常需要同步参数，ZeRO-3 还要在计算时收集参数。实际耗时由通信量、collective 算法、重叠、拓扑及实现共同决定；它可能让原来放不下的任务可运行，也可能产生额外等待。ZeRO 将数据并行中的优化器状态、梯度、参数分级分片，并分析通信与内存权衡。

## 2. 为什么需要它（动机与背景）

### 2.1 标准 DP 的冗余

DDP 对每个参数副本维护参数和优化器状态。更大的 DP 规模可以处理更多样本，但不会按 DP 度数自动缩小每卡的模型状态。

### 2.2 ZeRO 消除冗余

设 $D$ 为**数据并行组大小**。ZeRO-1 分片优化器状态，ZeRO-2 再分片规约后的梯度，ZeRO-3 再分片参数。具体分配、通信缓冲与临时重建取决于实现。

### 2.3 通信代价的 trade-off

ZeRO-1/2 需要让更新后的参数副本一致。ZeRO-3 按计算单元收集参数，回收策略影响重复收集次数。通信可能与计算重叠，也可能成为瓶颈。 [DeepSpeed 配置](https://deepspeed.readthedocs.io/en/latest/zero3.html)

### 2.4 ZeRO-3 与 FSDP

ZeRO-3 和 [[Fully Sharded Data Parallel]] 都利用参数、梯度和优化器状态分片。分片粒度、reshard、预取、混合精度和 checkpoint 行为以各自版本与配置为准。

### 2.5 与 TP/PP 的区别

| 方式 | 主要划分 | 每 rank 的计算 |
|---|---|---|
| ZeRO | 数据并行副本的模型状态 | 仍处理该副本的数据 |
| [[Tensor Parallel|TP]] | 层内权重与计算 | 共同计算同一层 |
| [[Pipeline Parallel|PP]] | 网络层 | 处理不同 stage |

三者可组合。ZeRO 使用对应 DP 组的 $D$，计算总卡数需依据实际进程组。

### 2.6 大模型训练的标配

按权重、梯度、优化器状态、激活与通信缓冲逐项估算峰值，再结合硬件测量。选择与 [[gradient checkpointing]]、[[offloading (CPU-NVMe)]] 和模型并行的组合。

## 3. 核心概念详解

### 3.1 三阶段分片

| 阶段 | 优化器状态 | 已规约梯度 | 参数 |
|---|---|---|---|
| 普通 DP | 复制 | 复制 | 复制 |
| ZeRO-1 | 分片 | 复制 | 复制 |
| ZeRO-2 | 分片 | 分片 | 复制 |
| ZeRO-3 | 分片 | 分片 | 分片，计算时按需收集 |

优化器状态的口径可以包括 FP32 master 参数与 Adam $m,v$。明确实际实现后再计数。 [DeepSpeed 阶段定义](https://deepspeed.readthedocs.io/en/latest/zero3.html)

### 3.2 ZeRO-1：optimizer state 分片

每个 rank 持有一部分优化器状态并更新对应的参数分片。更新后通过 all-gather 或广播等实现同步参数副本。梯度规约仍需要通信。

### 3.3 ZeRO-2：+ gradient 分片

每个 rank 保留负责更新的已规约梯度分片。实现可能使用 reduce-scatter 或等效流程，并同步更新后的参数。

### 3.4 ZeRO-3：+ 参数分片

参数平时分片存储，前向、反向计算需要某单元参数时收集，何时释放、预取与重用由配置决定。

### 3.5 通信量对比

ring 模型下，以单个等长消息 $V$ 字节计算每个 rank 的**发送量**，reduce-scatter 与 all-gather 各为 $\frac{D-1}{D}V$，all-reduce 为两者之和 $\frac{2(D-1)}{D}V$。ZeRO-2 的规约与参数同步是两个阶段，各自的消息 dtype 和大小可能不同；不能把单个 reduce-scatter 直接等同一次 all-reduce。

### 3.6 ZeRO 的层次选择

从显存缺口、模型与优化器状态、DP 规模及链路带宽出发，比较峰值内存与 step 时间；不设定通用的阶段选择顺序。

## 4. 数学原理 / 公式

### 4.1 各阶段显存（7B, 8卡, fp16 权重/梯度, fp32 state, FA+ckpt activation）

下面仅算**理想模型状态**。假设 $P$ 个可训练参数，FP16 权重和梯度各 $2P$ 字节，FP32 master 权重、Adam $m,v$ 各 $4P$ 字节，DP 大小 $D$，均匀分片。

| 阶段 | 每 rank 模型状态 | 7B、$D=8$，十进制 GB |
|---|---:|---:|
| DP | $16P$ | 112 |
| ZeRO-1 | $4P+12P/D$ | 38.5 |
| ZeRO-2 | $2P+14P/D$ | 26.25 |
| ZeRO-3 | $16P/D$ | 14 |

ZeRO-1 保留完整权重和梯度，即 $2P+2P$；其余三份 FP32 状态共 $12P$ 分片。ZeRO-2 再把梯度的 $2P$ 分片，ZeRO-3 再把参数的 $2P$ 分片。**表不含激活、临时参数聚合、buffer、碎片和运行时开销**。本标题沿用原检索锚点，FA 和 checkpoint 对模型状态公式无影响；它们影响激活和临时开销。 [ZeRO 论文 §3.1](https://arxiv.org/abs/1910.02054)

### 4.2 通信量

上述 ring 发送量公式描述单次操作。ZeRO-1/2 在理想化相同元素数、相同 dtype 的 reduce-scatter + all-gather 模型下，总发送字节量与一次 ring all-reduce 可相同；单次操作的延迟、dtype、bucket 和实际执行序列仍会改变耗时。

### 4.3 显存/通信 trade

分片减小长期驻留状态，可能增加参数聚合、临时 buffer 和调度开销。峰值内存不是长期状态简单相加。

### 4.4 与 TP 的显存对比

TP 按层切参数与计算，ZeRO 按 DP 组分片模型状态。两者组合时，先确定 TP rank 持有的参数，再对该参数的 DP 状态应用分片比例。

## 5. 代码示例（可选

### 5.1 纯 Python 模拟各阶段显存

```python
def model_state_bytes(parameters, dp_size):
    p = parameters
    d = dp_size
    return {
        "DP": 16 * p,
        "ZeRO-1": 4 * p + 12 * p / d,
        "ZeRO-2": 2 * p + 14 * p / d,
        "ZeRO-3": 16 * p / d,
    }


for stage, size in model_state_bytes(7_000_000_000, 8).items():
    print(f"{stage}: {size / 1e9:.2f} GB")
```

### 5.2 通信量对照

$D=8$、$V=1$ GB 时，ring reduce-scatter 和 all-gather 的单 rank 发送量各为 $0.875$ GB，all-reduce 为 $1.75$ GB。若前者分别处理不同精度的张量，必须分别代入其字节数。

## 6. 与其他知识点的关系

- 状态预算见 [[optimizer state memory]]、[[gradient memory]]、[[训练显存估计]]。
- 实现和模型并行见 [[Fully Sharded Data Parallel]]、[[Megatron distributed optimizer]]、[[EP TP DP CP组合规则]]。

## 7. 常见误区与易错点

- **分片后无通信**：梯度规约、参数同步及按需收集仍需通信。
- **model state 等于总显存**：激活、临时 buffer 和峰值聚合可能很大。
- **通信量相同就是耗时相同**：collective 次数、消息大小、带宽与重叠均影响耗时。

## 8. 延伸细节

### 8.1 ZeRO-Offload

优化器状态和计算等可卸载至 CPU，具体支持范围与配置以版本为准。

### 8.2 ZeRO-Infinity

支持将模型状态卸载到 CPU 和 NVMe，以容量换取数据搬运开销。

### 8.3 ZeRO 与 3D parallel 的组合

先确定 TP/PP 的局部参数及对应 DP 组，再估算 ZeRO；不要把物理卡数直接当 DP 组大小。

### 8.4 ZeRO-3 的 prefetch overlap

提前收集后续计算单元的参数可隐藏部分通信，但临时峰值可能增加，需按配置和 trace 评估。

### 8.5 ZeRO 与混合精度

参数、梯度、master 参数与优化器状态的 dtype 应分别列出，不能仅凭“BF16 训练”推断全部存储格式。

### 8.6 ZeRO 的实现

DeepSpeed 的 partition、bucket、all-gather 和 offload 配置可改变上述理想模型；检查具体版本。 [官方文档](https://deepspeed.readthedocs.io/en/latest/zero3.html)

### 8.7 ZeRO-3 与 activation 的关系

模型状态分片与 activation checkpointing 的节省对象不同，可组合使用；参数聚合的峰值需要另外估算。

### 8.8 ZeRO 的通信瓶颈

定位时记录每个 collective 的 dtype、字节数、频率和重叠情况，再对照拓扑与 step 时间。

---

相关: [[optimizer state memory]] | [[训练显存估计]] | [[Fully Sharded Data Parallel]] | [[offloading (CPU-NVMe)]]
