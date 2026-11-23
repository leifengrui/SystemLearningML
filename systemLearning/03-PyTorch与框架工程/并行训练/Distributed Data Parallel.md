---
aliases: [DDP]
---

# Distributed Data Parallel

> **所属章节**: [[整体目录#11. 并行训练|并行训练]]
> **所属模块**: [[整体目录#三、PyTorch / 深度学习框架工程|03-PyTorch与框架工程]]
> **难度**: 中等（LLM 训练默认起点）

## 1. 一句话定义

**Distributed Data Parallel（DDP）** 是 PyTorch 现代多卡数据并行的标准实现：**一进程一 GPU**，每个 rank 持有**完整模型副本**，各自跑不同 batch 的前向+反向，反向时用 **NCCL all-reduce 把各 rank 梯度求平均**，所有 rank 拿到一致梯度后各自 `optimizer.step()` 更新——从而保持参数始终同步。它是 [[Data Parallel]] 范式的高性能版，也是绝大多数多卡训练（CV、中小模型、LLM 单机）的默认起点。

> [!note] DDP vs DP vs FSDP 一句话
> - **DP**（[[Data Parallel]]）：单进程多线程、主卡聚合梯度，弃用。
> - **DDP**：多进程、all-reduce 梯度、各 rank 持全量参数，**主流**。
> - **FSDP**（[[Fully Sharded Data Parallel]]）：DDP 基础上把**参数/梯度/优化器状态也分片**，省显存，LLM 大模型用。


> [!note] 解答：怎么理解各 rank 持全量参数？92B 模型各卡显存放得下吗？这里的"参数"指什么？
>
> 三个子问题一次讲透，因为它们其实是 DDP 适用边界的核心。
>
> ### 1. "各 rank 持全量参数"是什么意思
>
> DDP 是**数据并行**，不是模型并行。它的设定是：**每张卡（每个 rank）都完整地、独立地持有一份完整的模型**——所有权重、所有 buffer。N 张卡就是 N 份完整的模型副本。各 rank 之间唯一不同的是**各自跑的数据 batch 不同**。
>
> ```
> rank 0:  model_0 = 完整模型(所有权重)  ← 跑 batch_0
> rank 1:  model_1 = 完整模型(所有权重)  ← 跑 batch_1   (与 model_0 权重初始相同)
> ...
> rank N-1: model_{N-1} = 完整模型        ← 跑 batch_{N-1}
> ```
>
> 注意：这 N 份模型权重**初始时相同**（rank 0 广播给其他 rank），训练过程中因为各 rank 用"全体平均梯度"更新，所以**每步更新后权重仍然相同**——这就是 DDP 的"参数同步"。DDP 不切模型，切的是数据。
>
> ### 2. 这里的"参数"指什么
>
> 就是模型的**所有可学习权重 + 不可学但要搬的 buffer**，具体到 LLM：
>
> | 组成 | 是否参与 backward | 单卡显存占用（fp32+AdamW） |
> |---|---|---|
> | **权重 parameters**（embedding、QKV 投影、FFN 的 gate/up/down、LM head 等） | ✅ | $4P$ 字节（$P$=参数数量） |
> | **梯度**（backward 算出来，与权重同 shape） | 临时 | $4P$ |
> | **优化器状态**（AdamW 的 $m,v$ 两个一阶/二阶矩） | 状态 | $8P$ |
> | **buffer**（RoPE 的 inv_freq、register_buffer 注册的） | ❌ 但要存 | 通常很小 |
>
> "92B 模型"指的是**权重参数量 $P = 9.2\times10^{10}$**（约 920 亿个权重元素）。注意这是"参数数量"，不是字节：
>
> - fp32（4 字节/参数）：$92\text{B} \times 4 = 368$ GB 仅权重；
> - bf16（2 字节/参数）：$92\text{B} \times 2 = 184$ GB 仅权重；
> - 训练态还要加梯度 + AdamW 状态：fp32 master 权重 + fp32 的 $m,v$ + bf16 梯度 ≈ 又加 $4P+8P+2P = 14P$，按 fp32 训练总 $\approx 16P$。
>
> ### 3. 92B 模型单卡能装下吗——这是 DDP 的生死线
>
> DDP 的**硬前提**：**单卡显存能装下"完整模型 + 梯度 + 优化器状态 + 激活"**。算一算 92B：
>
> | 项 | fp32 训练态 | bf16 混合精度训练态 |
> |---|---|---|
> | 权重 | 368 GB | 184 GB（bf16）+ 368 GB（fp32 master）= 552 GB |
> | 梯度 | 368 GB | 184 GB（bf16） |
> | AdamW $m,v$ | 736 GB | 736 GB（fp32） |
> | **小计（不含激活）** | **1472 GB** | **1472 GB**（混合精度下也接近） |
> | 单卡 A100/H100 显存 | 80 GB | 80 GB |
>
> **结论：92B 模型单卡 80GB 显存根本装不下训练态，连权重都装不下（184GB > 80GB）**。所以 DDP 在 92B 上**直接不可用**——你在每张卡上 `model = MyLLM().cuda()` 这一步就 OOM 了，根本到不了反向/同步那一步。
>
> 那 DDP 适合多大？经验上**单卡能装下完整训练态**的模型：A100 80GB 上约 **7B~13B 混合精度训练**勉强可行（13B bf16 权重 26GB + AdamW 状态 ~104GB... 其实也吃力，常需 CPU offload 或 ZeRO-1）。**70B 及以上单卡装不下，必须升级到 [[Fully Sharded Data Parallel|FSDP]] 或张量并行（[[Megatron-LM]] 的 TP）**——这正是 FSDP 存在的理由：把"参数/梯度/优化器状态分片到 N 卡"，让单卡显存从 $16P$ 降到 $16P/N$，70B 在 8 卡可训。
>
> ### 4. "各 rank 持全量参数"为什么不是浪费
>
> 看起来 N 张卡各存一份完整模型是"N 倍冗余"。但 DDP 的价值不在省显存，而在**提吞吐**：N 张卡同时跑 N 个不同 batch，等效 batch 放大 N 倍，训练吞吐近线性增长。显存冗余是它的代价，省显存是 FSDP/ZeRO/Megatron 的事。所以：
>
> - **模型单卡装得下 + 要提吞吐** → DDP；
> - **模型单卡装不下** → FSDP（数据并行维分片）/ Megatron TP（模型维切分）/ PP（层间切分）。
>
> ### 速记
>
> - **DDP = 每卡一份完整模型 + 切数据**，参数指全部权重+buffer，N 份是冗余但换吞吐；
> - **92B 单卡装不下**（bf16 权重就 184GB > 80GB），DDP 直接 OOM，必上 FSDP/Megatron；
> - DDP 的适用边界就是"单卡训练态显存"，越过这条线就是 FSDP/TP/PP 的领域，见 [[Fully Sharded Data Parallel]] §2、[[Megatron-LM]] §2。
## 2. 为什么需要它（动机与背景）

[[Data Parallel]] 的主卡瓶颈、GIL、不支持跨机使其不可扩展。DDP 用三个改造解决：

1. **多进程**（一进程一 GPU）→ 绕开 GIL，每个 rank 独立 Python；
2. **all-reduce 梯度**（NCCL ring）→ 无主卡瓶颈，通信量与卡数无关（$\approx 2M$），线性扩展到数百卡；
3. **`torchrun` 启动** → 自动注入 env vars、支持跨机、弹性。

DDP 仍假设**每个 rank 装得下完整模型+优化器状态+梯度+激活**（这是它的适用边界，越过即 FSDP/TP/PP 的领域；显存账与 92B 推导见 §1 解答）。

## 3. 核心概念详解

### 3.1 工作流（DDP）

```
各 rank: model = MyModel().cuda()       # 全量副本
        for batch in loader:            # 各 rank 见不同 batch
            fwd:  logits = model(batch)
            loss  = loss_fn(logits, y)
            bwd:  loss.backward()       # 反向时 DDP 拦截梯度, all-reduce
            opt:  optimizer.step()      # 各 rank 用一致梯度更新 -> 参数保持同步
```

### 3.2 关键 API

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("nccl", init_method="env://")
torch.cuda.set_device(local_rank)
model = MyModel().cuda()
model = DDP(model, device_ids=[local_rank], output_device=local_rank)
# 之后 model(x) 内部自动处理跨 rank 同步
```

- `device_ids=[local_rank]`：单卡 DDP（每进程一卡）；CPU 训练不传或传 `None`。
- `find_unused_parameters`：若有参数本次前向没用上（条件计算），设 True 否则报错；但会拖慢通信，尽量让前向用全参数。
- `broadcast_buffers`：是否每 forward 前 broadcast buffer（如 BN running stats），默认 True。

### 3.3 梯度分桶与 overlap

DDP 把参数按类型/大小分到若干 **bucket**（默认 25MB）。反向时一个 bucket 内所有梯度算完就立即 all-reduce，与下一 bucket 的反向计算 overlap——把通信"藏"在反向时间里。这是 DDP 高性能的核心技巧，对应 [[overlap strategy]]。

### 3.4 梯度同步的正确性

DDP 在反向时对每个梯度做 all-reduce(MEAN)。因为每个 rank 的 batch 不同、梯度不同，平均后得到的是"全 batch 的平均梯度"（数学上等价于用整个 batch 算一次，见 §4）。更新后各 rank 参数一致。

> [!warning] 数据必须不重叠
> 各 rank 的 batch 必须用 `DistributedSampler` 切分不重叠。若两个 rank 拿到相同样本，all-reduce(MEAN) 会重复计数，梯度不对（等于 effective batch 里该样本权重翻倍）。

### 3.5 与 SyncBatchNorm

默认 DDP 下各 rank 的 BN 用自己 batch 统计（异步 BN）。若要"全 batch 的 BN 统计"，用 `torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)` 把 BN 换成跨 rank 同步版本。LLM 用 LayerNorm 不涉及，CV 大 batch 训练常用。

### 3.6 rank 0 职责与保存

DDP 下所有 rank 参数一致，**任意 rank 的 checkpoint 都代表整个模型**。约定 rank 0 存：`if dist.get_rank()==0: torch.save(model.module.state_dict(), ...)`。注意 `.module` 取原模型（DDP 包了一层，类似 DP）。

## 4. 数学原理 / 公式

### 数据并行梯度等价性

设 world_size=$N$，各 rank 持相同参数 $\theta$、不同 batch $B_i$（互不重叠且 $|B_i|=B$）。各 rank 算 $\ell_i=\frac1B\sum_{j\in B_i}\ell_j$，梯度 $g_i=\nabla_\theta\ell_i$。all-reduce(MEAN) 后：

$$
\bar g = \frac1N\sum_{i=0}^{N-1} g_i = \frac1{NB}\sum_{j\in \bigcup B_i}\nabla_\theta\ell_j = \nabla_\theta\left(\frac1{NB}\sum_j \ell_j\right)
$$

即 $\bar g$ 等于用整个大 batch $\bigcup B_i$（共 $NB$ 样本）算一次的平均梯度。各 rank 用 $\bar g$ 更新 → 参数保持一致。这是 DDP 数学正确性的根基。

### 通信量

all-reduce 梯度（共 $M$ 字节）每 rank 通信 $\approx 2M$（ring，见 [[NCCL backend]]）。与卡数 $N$ 无关，故线性扩展。对比 [[Data Parallel]] 的 $(N-1)M$ 且主卡瓶颈。

## 5. 代码示例

```python
# train_ddp.py —— torchrun --nproc_per_node=8 train_ddp.py
import os, torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

def setup():
    dist.init_process_group("nccl", init_method="env://")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def cleanup():
    dist.destroy_process_group()

def main():
    setup()
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])

    model = nn.Linear(1000, 10).cuda()
    model = DDP(model, device_ids=[local_rank])

    dataset = torch.utils.data.TensorDataset(torch.randn(1000,1000), torch.randn(1000,10))
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(3):
        sampler.set_epoch(epoch)            # 必须每 epoch 改种子
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()                # DDP 在此 all-reduce 梯度
            opt.step()
        if rank == 0:
            torch.save(model.module.state_dict(), f"ddp_ep{epoch}.pt")
            print(f"epoch {epoch} loss={loss.item():.4f}")

    cleanup()

if __name__ == "__main__":
    main()
```

## 6. 与其他知识点的关系

- 变长样本的跨 DP 梯度规约与全局 loss 分母见 [[梯度累积与有效batch]]。

- **上游（依赖）**: [[torch.distributed]]、[[NCCL backend]]、[[rank与world size]]、[[nn.Module]]、[[forward与backward]]。
- **下游（应用）**: 单机/多机多卡训练默认方案；LLM 训练中模型装不下时升级到 [[Fully Sharded Data Parallel|FSDP]]；作为 [[3D parallelism]] 的 DP 维度。
- **对比 / 易混**:
  - **DDP vs DP**：见 [[Data Parallel]] §3.3。
  - **DDP vs FSDP**：DDP 全量复制参数（显存 $O(P)$ per rank），FSDP 分片（显存 $O(P/N)$ per rank）；FSDP 通信更多但显存友好。
  - **DDP vs `torch.distributed`**：DDP 是基于 `torch.distributed` 的高层封装，自动管理梯度同步。
  - **DDP 的 DP 维度 vs [[3D parallelism]] 的 DP**：3D 里的 DP 就是 DDP 在某个子组上的应用。

## 7. 常见误区与易错点

> [!warning] 误区清单
> 1. **模型单卡装不下还硬上 DDP** → OOM；大模型用 [[Fully Sharded Data Parallel|FSDP]] 或张量并行。
> 2. **`DistributedSampler` 忘 `set_epoch`** → 每轮数据顺序相同，等于没 shuffle。
> 3. **`find_unused_parameters=True` 默认开** → 其实默认 False；有条件计算（部分参数本次没用）时才开，否则报"expects all params in forward"。
> 4. **保存用 `model.state_dict()`** → 键带 `module.` 前缀；用 `model.module.state_dict()`。
> 5. **DDP 包裹顺序错** → 应在 `.cuda()`/`to(device)` **之后**包 DDP；先包后搬设备行为异常。
> 6. **各 rank batch 重叠** → 梯度重复计数；务必 DistributedSampler 切分。
> 7. **所有 rank 都打印 loss** → 刷屏；`if rank==0` 或 all-gather 后打一份。
> 8. **rank 0 保存时其他 rank 已进入下一步** → 加 `dist.barrier()` 等保存完；否则 checkpoint 文件半成品。
> 9. **LLM 用 DDP 训不动** → 因为 optimizer state 占 $8P$ per rank，70B 单卡装不下，必上 FSDP。
> 10. **DDP 下不同 rank 看到不同 loss** → 正常，因为各 rank 的 batch 不同；梯度才一致，loss 本就随 batch 变。

## 8. 延伸细节

### 8.1 梯度分桶大小

DDP 默认 `bucket_cap_mb=25`。大模型可调大（减少 all-reduce 次数）或调小（更细 overlap）。`static_graph=True` 假设每步参与梯度计算的参数集合固定，可优化调度。

### 8.2 DDP 在 LLM 训练的位置

7B/70B 的选型边界与显存账见 §1 解答；3D 并行里 DP 维度常是最后跨机铺开的维度（节点间带宽够 all-reduce），见 [[3D parallelism]]。

### 8.3 与 `torch.distributed.algorithms` 的关系

PyTorch 在 DDP 之上提供 `torch.distributed.optim`、`_schedule` 等实验 API，支持 ZeRO-1/2 风格的优化器/梯度分片——是 FSDP 的前身。FSDP 是其集大成者。

### 8.4 DDP 的故障与弹性

单 rank 崩溃会让其他 rank 卡在 all-reduce。`torchrun --nnodes=min:max --rdzv_backend=c10d` 支持弹性重排 rank，但训练逻辑要能处理 world_size 变化（重算 effective batch、重置 sampler）。

### 8.5 调试 DDP

- `TORCH_DISTRIBUTED_DEBUG=DETAIL`：在 all-reduce 处校验各 rank 形状/数值，抓"某 rank 前向用了不同参数"。
- `NCCL_DEBUG=INFO`：看通信建环。
- 单卡等价测试：把 DDP 关掉单卡跑，对比 loss/梯度，排除数据/模型 bug 后再查分布式。

---
相关: [[整体目录#11. 并行训练|并行训练]]、[[Data Parallel]]、[[Fully Sharded Data Parallel]]、[[torch.distributed]]、[[NCCL backend]]、[[rank与world size]]、[[overlap strategy]]、[[3D parallelism]]、[[ZeRO (DeepSpeed)|ZeRO]]
