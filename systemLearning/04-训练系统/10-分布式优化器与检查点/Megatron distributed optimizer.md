# Megatron distributed optimizer

> **所属章节**: [[整体目录#4.10 分布式优化器与检查点|分布式优化器与检查点]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **版本**: 内存表为 Megatron Core 0.17.1；代码索引为 core_v0.15.0。

[官方内存表](https://docs.nvidia.com/megatron-core/developer-guide/0.17.1/user-guide/features/dist_optimizer.html) · [优化器源码](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/optimizer/distrib_optimizer.py)

## 1. 一句话定义

在数据并行组内划分参数的优化器更新责任。梯度规约后各 rank 更新其状态分片，随后同步更新后的模型参数。

## 2. 为什么需要它（动机与背景）

Adam 主参数与矩状态占显存，沿 DP 分配更新责任可减少重复状态。

### 2.1 optimizer state 显存爆

令 N 为本 TP/PP rank 的局部参数量。FP32 主参数、一阶矩和二阶矩合计约 12N 字节。

### 2.2 DDP 每 rank 完整 optimizer state

普通 DDP 通过梯度 all-reduce 更新各副本，常规 optimizer 在每个副本上持有其状态。

### 2.3 ZeRO 的切分思路

DistOpt 与 ZeRO 有类似分片思路，参数驻留与 buffer 分配应依照对应实现核对。

### 2.4 grad reduce-scatter 省 + overlap

完成的 bucket 可提交 reduce-scatter。启用 overlap 时通信可能与后续 backward 重叠，读取前须等待完成。

### 2.5 flat 化的 Megatron 风格

参数与 main gradient 使用连续 buffer，并维护参数到各 bucket offset 的映射。

### 2.6 与 TP/PP 的组合

TP、PP 先划分模型，DistOpt 在对应 DP 组内划分更新责任；专家参数组按实际配置确认。

## 3. 核心概念详解

区分模型参数副本、完整梯度 buffer、已规约的有效梯度和优化器状态分片。

### 3.1 三层显存切分

| 对象 | BF16 参数、FP32 梯度的示例 |
|---|---|
| 参数 | 本模型并行 rank 的完整参数副本 |
| main gradient buffer | 规约前完整分配；规约后仅所属分片有效 |
| 主参数、Adam 矩 | 沿 DP 切分，precision-aware 或 offload 配置另计 |

### 3.2 flat grad buffer

例如 DP=4，buffer 有 16 个 FP32 元素时，每 rank 规约后有 4 个完整结果，buffer 本身仍是 16 个元素。

### 3.3 reduce-scatter 的 async overlap

bucket 准备就绪后可异步提交规约。时序、overlap 和等待点由配置与版本决定。

### 3.4 optimizer step（分片更新）

每个 rank 使用负责的规约结果更新自己的 FP32 主参数和优化器状态，再把结果写入对应模型参数分片。

### 3.5 master weight 与 param 副本

引用的官方示例以 FP32 主参数更新，将结果转换为 BF16 后写回参数 buffer。

### 3.6 与 DDP 的对比

DDP 对梯度 all-reduce；DistOpt 对梯度 reduce-scatter、分片更新后 all-gather 参数。通信字节需按各自 dtype 计算。

### 3.7 与 FSDP 的对比

DistOpt 计算期间保有本地模型并行参数副本。FSDP 可按模块配置参数分片，峰值还受 all-gather、预取和释放时机影响。

### 3.8 与 TP/PP 的正交

先按 TP/PP 得到 N，再按相应 DP 组分配 optimizer 责任，详见 [[EP TP DP CP组合规则]]。

### 3.9 grad accumulation（微批）

梯度累积支持多个 micro-batch 后更新。同步时机依最后一次 backward 标记及配置，见 [[梯度累积与有效batch]]。

### 3.10 实现的 distrib_optimizer.py

参见 [优化器源码](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/optimizer/distrib_optimizer.py) 和 [buffer 源码](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/distributed/param_and_grad_buffer.py)。

## 4. 数学原理 / 公式

以下内存账不包括 activation、通信临时空间、padding、碎片及其他 runtime 开销。

### 4.1 optimizer state 显存

BF16 参数、FP32 main gradient、FP32 主参数与 Adam 两矩的官方 0.17.1 理论值为每参数 $6+12/D$ 字节；非分布式 optimizer 为 18 字节。

### 4.2 grad 显存

FP32 完整 main gradient buffer 为 $4N$ 字节；reduce-scatter 后本 rank 约 $N/D$ 元素有效，并不意味 buffer 自动缩小。

### 4.3 param 显存

BF16 参数副本约 $2N$ 字节。和 gradient buffer 合计 $6N$ 字节；主参数及两矩分片合计约 $12N/D$ 字节。

### 4.4 通信量

ring 理想模型中 reduce-scatter 和 all-gather 各发送约 $(D-1)N/D$ 元素；各自乘通信 dtype 字节数，才能比较总量。

### 4.5 flat 化的 offset

buffer 按 bucket 和 DP 组 padding 后划分责任区间，参数可能跨边界。真实映射见源码 range map。

### 4.6 算力

optimizer 每 rank 更新分片可减少本地更新计算，但端到端性能还取决于通信与负载。

## 5. 代码示例（可选）

下面计算官方 BF16/FP32 假设下的理论模型状态字节。

### 5.1 Megatron D-optimizer 用法

真实训练入口需要 model、optimizer 配置及已初始化的分布式环境，以对应版本接口为准。

### 5.2 flat grad buffer 概念

一百万参数、DP=4 时，理论值为 $10^6(6+12/4)=9\times10^6$ 字节，十进制约 9 MB。

```python
parameter_count = 1_000_000
dp_size = 4
model_state_bytes = parameter_count * (6 + 12 / dp_size)
assert model_state_bytes == 9_000_000
print(model_state_bytes)  # 仅模型状态，单位 byte
```

## 6. 与其他知识点的关系

关联 [[Distributed Data Parallel]]、[[ZeRO (DeepSpeed)]]、[[gradient bucket与通信重叠]]、[[Megatron distributed checkpoint]] 和 [[训练显存估计]]。

## 7. 常见误区与易错点

- 有效的 $N/D$ 梯度片段不等于已分配的 buffer 大小。
- 不同通信 dtype 导致字节数不同。
- overlap 是配置和依赖共同决定的行为。

## 8. 延伸细节

实际排查应核对版本、DP 组、dtype 和 memory snapshot，再与理论账比较。

### 8.1 与 [[gradient bucket与通信重叠]] 的协同

bucket ready 与异步通信详见 [[gradient bucket与通信重叠]]。

### 8.2 CPU offload 的扩展

按实现可配置 optimizer CPU offload，GPU、主机内存和传输分别计量，见 [[offloading (CPU-NVMe)]]。

### 8.3 与 [[FSDP2]] 的趋同

[[FSDP2]] 的参数分片和聚合粒度与 DistOpt 不同，应结合运行配置测量。

### 8.4 内容来源

本篇依据页首固定版本文档与源码做静态核对。
\n---\n相关: [[Megatron distributed checkpoint]] | [[训练显存估计]]\n
