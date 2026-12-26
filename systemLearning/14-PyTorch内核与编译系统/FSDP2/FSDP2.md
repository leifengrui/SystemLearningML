# FSDP2

> **所属章节**: [[整体目录#55. FSDP2|FSDP2]]
> **所属模块**: [[整体目录#十四、PyTorch 内核与编译系统|14-PyTorch内核与编译系统]]
> **别名**: FSDP2 / FSDP v2 / per-parameter sharding / DTensor-based FSDP / fully sharded data parallel v2 / per-param FSDP
> **难度**: 高（需懂 [[DTensor]] + [[Fully Sharded Data Parallel|FSDP1]] + [[ZeRO (DeepSpeed)]]）


## 1. 一句话定义

**FSDP2 按参数存分片，按模块分组通信**。在一维数据并行中，各 rank 平时只持有参数分片。计算前聚合当前组的参数，反向算完通过 [[reduce-scatter]] 直接得到规约后的梯度分片。

## 2. 为什么需要它（动机与背景）

| 对比项 | [[Fully Sharded Data Parallel\|FSDP1]] | FSDP2 |
|---|---|---|
| 入口 | `FullyShardedDataParallel(module)` 包装模块 | `fully_shard(module)` 就地修改模块，注册钩子 |
| 参数组织 | 内部将一组参数展平再切分 | 各参数的分片由 [[DTensor]] 表示，保留原参数名 |
| 分组 | 包装边界 | 从子模块到根模块，每次调用收纳尚未分组的参数 |

只对根调用一次，会把整个模型的参数集中聚合。按 Transformer block 分组能缩小单次聚合的临时内存，也给通信与计算重叠留出空间。分组过细则要支付更多次通信启动开销。

## 3. 核心概念详解

### 3.2 前向的 all-gather

调用 `model(x)` 触发前向钩子，在分片维执行 [[AllGather]]。直接调用 `model.forward(x)` 会绕过标准模块调用路径。PyTorch 2.8 的 `reshard_after_forward` 控制前向结束后保留哪些参数。

| 设置 | 前向后 | 反向前 |
|---|---|---|
| `True` | 释放完整参数，恢复分片 | 重新聚合 |
| `False` | 保留完整参数 | 省一次聚合，增加驻留显存 |
| `None` | 根模块按 False，非根按 True | 只对需要的组重聚合 |
| 分片数的非平凡正因子 | 在更小的组内重新分片 | 只在该组聚合 |

### 3.3 反向的 reduce-scatter

一维 FSDP 直接对完整局部梯度做 reduce-scatter。若先把相同梯度 all-reduce 到所有 rank，再做一次求和型 reduce-scatter，会重复求和。分片后再创建优化器，普通 Adam 的一阶、二阶矩随分片参数建立。单独的步数计数等标量另计。

### 3.6 HSDP（Hybrid Sharded DP）

二维 [[DeviceMesh]] 按 `(replicate, shard)` 排列，对应 `(Replicate(), Shard(0))`。同一行聚合参数并规约切分梯度，同一列再对相应梯度分片做 [[all-reduce]]。例如 4 个节点各 8 卡、每行恰好映射一台机器时，分片组大小为 8，跨机复制组大小为 4。要靠 rank 映射确认拓扑。

## 4. 数学原理 / 公式

### 4.1 显存（shard 后）

设总参数量 $N$，分片组大小 $d$，每个参数的权重、梯度、优化器状态分别占 $b_w,b_g,b_o$ 字节。均分后每卡持有 $N/d$ 个参数对应的状态，常驻量约为

$$
M = (N/d)(b_w+b_g+b_o).
$$

HSDP 上例取 $d=8$。估峰值还要加上完整参数、预取、激活和通信缓冲，见 [[训练显存估计]]。

### 4.2 前向 all-gather 通信

设某组完整权重和完整梯度的传输大小分别为 $W,G$ 字节。忽略填充与协议开销，ring 每轮每卡发一片，共 $d-1$ 轮。一次 all-gather 每卡发送 $(d-1)W/d$，一次 reduce-scatter 发送 $(d-1)G/d$。若前向后完全重分片，反向前再计一次 all-gather。这里按单向发送计，不含复制组通信。

## 5. 代码示例（可选）

### 5.1 FSDP2 基本用法

PyTorch 2.8、两张 CUDA 卡、NCCL，保存为 `train.py` 后用 `torchrun --standalone --nproc-per-node=2 train.py`。已核对接口，未跑 GPU。

```python
import os
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
try:
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    torch.manual_seed(0)  # 各 rank 从同一组权重开始
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4)).cuda()
    fully_shard(model[0], mesh=mesh)
    fully_shard(model, mesh=mesh)  # 剩余参数归根组
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(100 + dist.get_rank())
    x = torch.randn(2, 8, device="cuda")
    model(x).square().mean().backward()
    opt.step()
finally:
    dist.destroy_process_group()
```

### 5.2 HSDP

在上述 32 卡布局下，替换 mesh 初始化为 `init_device_mesh("cuda", (4, 8), mesh_dim_names=("replicate", "shard"))`。各组都传同一 mesh，参数交给 `fully_shard` 管理，无需逐个修改 `p.data`。

### 5.3 FSDP2 + compile

模块编译用 `model.compile()`，不要把返回值赋给 `model`。先用 eager 对齐一步的 loss 和梯度，再看 [[torch.compile]] 的断图日志及通信时间线。

## 6. 与其他知识点的关系

- [[ZeRO (DeepSpeed)]] 的 Stage 3 也分片权重、梯度、优化器状态。与 TP 组合时，FSDP 在数据并行维恢复本地 TP 所需的参数。
- [[distributed checkpoint]] 可把分片状态加载到预先构造的目标布局。跨拓扑恢复需另外核对参数名、优化器状态和数据进度。
- 启用 `CPUOffloadPolicy` 会增加主机与设备间的数据传输，需把传输量和可重叠时间一并测量。

## 7. 常见误区与易错点

显存峰值偏高先查根组包含多少参数、哪些组保留了完整权重、预取是否同时驻留多组。吞吐下降时对照每组大小、集合通信次数和时间线中的空隙，不能从分片数推算加速倍数。

## 8. 延伸细节

### 8.5 内容来源

[PyTorch 2.8 fully_shard 与 FSDPModule](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html) · [FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

---
相关: [[FSDP2]] | [[DTensor]] | [[DeviceMesh]] | [[Fully Sharded Data Parallel]] | [[ZeRO (DeepSpeed)]] | [[distributed checkpoint]] | [[torch.compile]] | [[TorchDynamo]] | [[3D parallelism]] | [[Megatron-LM]] | [[AllGather]] | [[reduce-scatter]] | [[all-reduce]] | [[overlap strategy]] | [[alpha-beta性能模型]] | [[训练显存估计]] | [[optimizer state memory]] | [[offloading (CPU-NVMe)]] | [[Distributed Data Parallel]]
