# DTensor

> **所属章节**: [[整体目录#54. DTensor 与 DeviceMesh|DTensor与DeviceMesh]]
> **所属模块**: [[整体目录#十四、PyTorch 内核与编译系统|14-PyTorch内核与编译系统]]
> **别名**: DTensor / Distributed Tensor / 分布式张量 / placement / Shard / Replicate / Partial / local tensor / global tensor / SPMD
> **难度**: 高（需懂 [[DeviceMesh]] + [[Fully Sharded Data Parallel]] + [[3D parallelism]]）


## 1. 一句话定义

**DTensor** 给每个 rank 的本地张量附上全局形状、[[DeviceMesh]] 和布局（placements），使各 rank 能按同一份代码计算逻辑上的全局结果。

## 2. 为什么需要它（动机与背景）

例如 $Y=XW$，想让两张卡分别计算输出的一半列，就让各卡保留完整 $X$，各持 $W$ 的一半列。支持该布局的矩阵乘法可以直接本地计算。若下游也按列消费，连拼回完整 $Y$ 的通信都能省。DTensor 负责传播布局，并在算子要求时安排重分布。

## 3. 核心概念详解

### 3.1 三种 placement

**每个 mesh 维对应一个 placement**。列表中的位置表示沿哪个设备组分布，`Shard(dim)` 的参数才表示切张量的哪一维。

| 布局 | 当前 mesh 维上各 rank 的关系 |
|---|---|
| `Shard(dim)` | 各持张量第 dim 维的一片 |
| `Replicate()` | 持有相同数据，其他 mesh 维仍可能切片 |
| `Partial()` | 各自持有待规约的贡献，默认求和 |

例如二维网格 `(dp, tp)` 上，`[Replicate(), Shard(0)]` 表示 TP 组内切行，DP 组内复制各自的行片。[[FSDP2]] 的二维混合分片也可用此布局表示。

### 3.2 global vs local tensor

- 已有全局张量，用 `distribute_tensor` 按布局分发。各卡已有各自分片，用 `DTensor.from_local` 描述布局，默认不做跨 rank 一致性校验。非等长分片要显式给全局 `shape` 和 `stride`。
- `x.shape` 是全局形状。`x.to_local()` 返回本地数据，可能只是部分和。`x.full_tensor()` 还原整个张量，可能触发通信并增加峰值内存。

### 3.5 resharding

在同一 mesh 上用 `redistribute(placements=...)` 转换布局。下表按一个 mesh 维描述典型操作。

| 原布局 | 目标布局 | 操作 |
|---|---|---|
| Shard | Replicate | [[AllGather]] |
| Replicate | Shard | 本地切片 |
| Partial | Replicate | [[all-reduce]] |
| Partial | Shard | [[reduce-scatter]] |
| Shard | 改切另一维 | all-to-all 或后端等价实现 |

## 4. 数学原理 / 公式

### 4.1 Shard 的切分

沿单个大小为 $d$ 的 mesh 维切长度 $D$，整除时每片长 $D/d$。PyTorch 2.8 的 `Shard` 采用 `torch.chunk` 语义，剩余 rank 可拿到空片。例如长度 5 分给 4 个 rank，片长依次为 2、2、1、0。

### 4.4 matmul 的 placement 推导

设 $X$ 为 $M×K$，$W$ 为 $K×N$，沿同一维设备网格做 $Y=XW$。下表给出无需先重排输入的布局。

| $X$ | $W$ | $Y$ | 每个 rank 的计算 |
|---|---|---|---|
| Replicate | Replicate | Replicate | 全量计算 |
| Shard(0) | Replicate | Shard(0) | 自己的一部分行 |
| Replicate | Shard(1) | Shard(1) | 自己的一部分列 |
| Shard(1) | Shard(0) | Partial | 只累加自己负责的 $K$ 区间 |

最后一行由 $Y_{ij}=\sum_k X_{ik}W_{kj}$ 直接得到。把 $k$ 分给不同 rank，局部乘积相加才是 $Y$。如果下游要复制就 all-reduce，要分片就 reduce-scatter。产生 Partial 本身不要求立即规约。

同一网格维上同时切 $X$ 的行和 $W$ 的列会漏掉交叉块，需要重排。改用二维网格，两个方向分别切行和列，就能覆盖所有块。另注意 `nn.Linear` 存的是 $[N,K]$ 权重，公式中的 $W$ 对应其转置。

## 5. 代码示例（可选）

### 5.1 DTensor 基本用法

PyTorch 2.8、CPU、Gloo。保存为 `demo.py`，运行 `torchrun --standalone --nproc-per-node=2 demo.py`。两个 rank 按内积维各取一半，校验局部结果的布局和全局数值。

```python
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Shard

dist.init_process_group("gloo")
try:
    mesh = init_device_mesh("cpu", (2,))
    rank = dist.get_rank()
    x = torch.arange(8.0).reshape(2, 4)
    w = torch.arange(12.0).reshape(4, 3)
    a = DTensor.from_local(x.chunk(2, 1)[rank].contiguous(), mesh, [Shard(1)])
    b = DTensor.from_local(w.chunk(2, 0)[rank], mesh, [Shard(0)])
    y = a @ b
    assert isinstance(y.placements[0], Partial)
    torch.testing.assert_close(y.full_tensor(), x @ w)
finally:
    dist.destroy_process_group()
```

本机 PyTorch 2.8.0 的两个 CPU/Gloo 进程通过了两项断言。因本机 torchrun 缺少 importlib_metadata，验证时用环境变量指定 rank 和 rendezvous 地址启动两个 Python 进程。

## 6. 与其他知识点的关系

- DP 中按 batch 切 $X$ 和输出梯度 $dY$，$dW=X^T dY$ 的收缩维正是 batch。规约还要考虑 loss 的求和或平均口径。
- [[FSDP2]] 用 DTensor 保存分片参数，并用模块钩子按组调度通信。[[distributed checkpoint]] 按目标布局规划读取，不能把跨拓扑加载简化成一次同 mesh 的重分布。

## 7. 常见误区与易错点

排查算子结果时同时打印 `device_mesh`、`placements`、`shape` 和 `to_local().shape`。不要直接拿两个不同子网格上的输入相乘。二维例子中可在同一 `(dp, tp)` 上指定 $X$ 为 `[Shard(0), Replicate()]`、$W$ 为 `[Replicate(), Shard(1)]`，得到 `[Shard(0), Shard(1)]`。

## 8. 延伸细节

### 8.5 内容来源

[PyTorch 2.8 DTensor 的创建、重分布和布局](https://docs.pytorch.org/docs/2.8/distributed.tensor.html)

---
相关: [[整体目录#54. DTensor 与 DeviceMesh|DTensor与DeviceMesh]] | [[DeviceMesh]] | [[FSDP2]] | [[Fully Sharded Data Parallel]] | [[3D parallelism]] | [[Megatron-LM]] | [[distributed checkpoint]] | [[torch.compile]] | [[TorchDynamo]] | [[Custom C++ CUDA Operator]] | [[AllGather]] | [[reduce-scatter]] | [[all-reduce]] | [[Tensor]] | [[ATen与c10]] | [[Autograd Engine]] | [[ZeRO (DeepSpeed)]]
