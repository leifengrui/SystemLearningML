# DeviceMesh

> **所属章节**: [[整体目录#54. DTensor 与 DeviceMesh|DTensor与DeviceMesh]]
> **所属模块**: [[整体目录#十四、PyTorch 内核与编译系统|14-PyTorch内核与编译系统]]
> **别名**: DeviceMesh / device mesh / mesh / nested mesh / 逻辑拓扑 / DeviceMesh HSDP / mesh 维度
> **难度**: 中高（需懂 [[torch.distributed]] + [[process group]] + [[3D parallelism]]）


## 1. 一句话定义

**DeviceMesh** 用多维 rank 表管理 [[process group]]。选定一个维度，固定当前进程的其他坐标，就能得到它在该维度上的通信伙伴。

## 2. 为什么需要它（动机与背景）

以 `(dp, tp) = (2, 4)` 为例，8 个 rank 按行排列。每行 4 个 rank 共同计算一份模型，每列 2 个 rank 对应相同的 TP 分片。

| DP 坐标 | TP 0 | TP 1 | TP 2 | TP 3 |
|---|---|---|---|---|
| 0 | 0 | 1 | 2 | 3 |
| 1 | 4 | 5 | 6 | 7 |

rank 5 的坐标是 `(1, 1)`。它的 TP 组是 `[4, 5, 6, 7]`，DP 组是 `[1, 5]`。整个网格共有两个 TP 组、四个 DP 组，每个 rank 在两个维度上各参加一组。

## 3. 核心概念详解

### 3.1 mesh 的创建

`init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))` 按形状构造网格。需要特定的 rank 顺序时，向 `DeviceMesh` 构造函数传入显式 rank 数组。所有进程要使用一致的形状、维名和排列，保持建组顺序一致，否则可能挂起。

### 3.2 子通信域（mesh 维）

- `mesh["tp"]` 返回当前 rank 所属的 TP 子网格，按名字切片要先设置维名。
- `mesh.get_group("tp")` 返回进程组，可传给 `dist.all_reduce`。未命名时可用 `mesh.get_group(1)` 取得第二维对应的组。

### 3.3 DTensor 的 sharding 坐标

[[DTensor]] 的布局列表按 mesh 维排列，`Shard` 参数指定张量维。上述网格中，矩阵 $X$ 采用 `[Shard(0), Replicate()]`，矩阵 $W$ 采用 `[Replicate(), Shard(1)]`。做 $XW$ 时，rank 5 负责 $X$ 的后半行和 $W$ 的第二份列，两份输入都放在同一二维网格。

### 3.4 nested mesh（HSDP）

给 [[FSDP2]] 的 `fully_shard` 传入二维 `(replicate, shard)` 网格即可表达混合分片。默认布局为 `[Replicate(), Shard(0)]`，沿行内分片，沿列内复制。若各行对应一台机器，参数聚合就在机内进行。

### 3.5 3D parallelism 的 mesh

将形状扩为 `(pp, dp, tp)` 时，固定 PP 坐标可以取出一个流水线阶段的二维网格。阶段间传哪些激活、每个阶段放哪些层，仍需 [[3D parallelism]] 的具体策略决定。

## 4. 数学原理 / 公式

### 4.2 rank 到 mesh 坐标的映射

若网格形状为 $(d_0,\ldots,d_{k-1})$，全局 rank 从 0 连续按行填入，最后一维变化最快。维度 $i$ 的坐标每经过 $s_i=\prod_{j=i+1}^{k-1}d_j$ 个 rank 增加 1，满 $d_i$ 后归零，因此

$$
c_i=\left\lfloor r/s_i\right\rfloor\bmod d_i.
$$

二维例子中 $s_0=4$、$s_1=1$，所以 $c_0=\lfloor5/4\rfloor=1$，$c_1=5\bmod4=1$。显式重排 rank 后要查表，用 `mesh.get_coordinate()` 取当前坐标。

## 5. 代码示例（可选）

### 5.3 子通信域使用

把上例缩小为 2×2 网格。PyTorch 2.8、CPU、Gloo，保存为 `mesh.py` 后用 `torchrun --standalone --nproc-per-node=4 mesh.py` 启动。每个进程分别对行、列内的 rank 求和。

```python
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

dist.init_process_group("gloo")
try:
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    rank = dist.get_rank()
    row, col = divmod(rank, 2)
    assert mesh.get_coordinate() == [row, col]
    tp_sum, dp_sum = torch.tensor(rank), torch.tensor(rank)
    dist.all_reduce(tp_sum, group=mesh.get_group("tp"))
    dist.all_reduce(dp_sum, group=mesh["dp"].get_group())
    assert tp_sum.item() == [1, 5][row]
    assert dp_sum.item() == [2, 4][col]
finally:
    dist.destroy_process_group()
```

本机 PyTorch 2.8.0 用环境变量指定 rank 和通信地址，启动 4 个 CPU 进程，坐标及两组规约值的断言均通过。未测 GPU 通信路径。

## 6. 与其他知识点的关系

对照 [[Megatron-LM]] 的通信组时，先列出同一个 rank 在各维度上的组成员，再核对参数分片和集合通信。相同组大小可以对应完全不同的 rank 集合。

## 7. 常见误区与易错点

单机也要为示例启动 4 个进程。维名只描述逻辑角色，不会改变 rank 所绑定的设备。排查集合通信挂起时，先确认组内每个进程按相同顺序调用了匹配的集合通信，张量类型与大小也要匹配。

## 8. 延伸细节

### 8.4 mesh 的 hardware-aware 建

PyTorch 2.8 的 `init_device_mesh` 只接收设备类型、网格形状和可选维名。要让 TP 通信留在 NVLink 域内，先核对主机、全局 rank、设备编号和物理连接，再决定 rank 表的排列。实际通信路径由后端和硬件决定，见 [[NCCL通信拓扑]]。

### 8.5 内容来源

[PyTorch 2.8 进程组、init_device_mesh 与 DeviceMesh](https://docs.pytorch.org/docs/2.8/distributed.html#devicemesh) · [PyTorch 2.8 fully_shard 的二维网格](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html)

---
相关: [[整体目录#54. DTensor 与 DeviceMesh|DTensor与DeviceMesh]] | [[DTensor]] | [[FSDP2]] | [[3D parallelism]] | [[torch.distributed]] | [[process group]] | [[NCCL通信拓扑]] | [[Megatron-LM]] | [[distributed checkpoint]] | [[Fully Sharded Data Parallel]] | [[AllGather]] | [[reduce-scatter]] | [[all-reduce]]
