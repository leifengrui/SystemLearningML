# optimizer state memory

> **所属章节**: [[整体目录#4.4 计算量与显存预算|计算量与显存预算]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **别名**: optimizer state / 优化器状态 / Adam states

## 1. 一句话定义

**优化器状态**是优化器跨参数更新保存的数据。例如 Adam 为每个参与更新的参数维护一阶矩 $m$ 和二阶矩 $v$，用来计算下一步更新。它们的 dtype、是否分片和驻留设备取决于实现及配置。

> [!note] 解答：Adam 只有两个状态，为什么有时占权重的四倍？
> 假设每个参数有两个 FP32 状态，每个状态元素 4 字节，而低精度模型权重为 FP16 或 BF16、每元素 2 字节。则 $m,v$ 共 8 字节，权重为 2 字节，状态与权重之比为 $8/2=4$。这只计算 $m,v$，若实现另存 FP32 master 权重，要再加每参数 4 字节。换成 FP32 权重则比值为 2；量化状态、不同 dtype、参数冻结或分片会改变实际结果。

## 2. 为什么需要它（动机与背景）

### 2.1 自适应优化器需历史统计

Adam 的 $m$ 保存梯度的指数移动平均，$v$ 保存梯度平方的指数移动平均。这些数据跨 step 参与更新。

### 2.2 为什么是最大头

在未分片、两个状态均为 FP32 的假设下，$P$ 个参数的 $m,v$ 是 $8P$ 字节。对于 70 亿参数，状态约 56 GB（十进制），FP16 权重约 14 GB。实际显存占比还由激活、master 权重和临时 buffer 决定。

### 2.3 fp32 精度的必要性

梯度平方与多步累积可能对低精度敏感，因此许多实现使用 FP32 状态。低精度和量化状态也存在，需要根据优化器、模型和训练结果验证。

### 2.4 三大组成中的位置

参数供前向计算，梯度记录本次反向的导数，状态用于跨 step 更新。FP32 master 权重是否存在应另计；activation、临时 buffer、通信缓冲和碎片也占显存。

### 2.5 为什么 SGD 显存小但不用

无动量的 SGD 没有与参数同形状的动量状态，SGD with momentum 通常有一份。优化器选择要根据训练任务和收敛表现评估。

### 2.6 ZeRO-1 的分片

[[ZeRO (DeepSpeed)]]-1 将优化器状态划分给 DP 组，理想均匀分片下 $m,v$ 的每 rank 占用由 $8P$ 降至 $8P/D$。更新后的参数同步和梯度规约仍需通信。 [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/en/latest/zero3.html)

## 3. 核心概念详解

### 3.1 Adam 的 m 和 v

以梯度 $g_t$ 为例，Adam 每步计算

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

再作偏差修正并更新参数。实际状态通常在首次更新时按需创建。 [PyTorch Adam 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

### 3.2 各 optimizer 的 state 大小

下表只计与参数同形状的状态。$P=7\times10^9$ 且状态为 FP32。

| 优化器 | 状态份数 | 字节/参数 | 状态大小 |
|---|---:|---:|---:|
| SGD，无 momentum | 0 | 0 | 0 |
| SGD，有 momentum | 1 | 4 | 28 GB |
| Adam/AdamW | 2 | 8 | 56 GB |

step 计数、分片填充、内存对齐及其他实现元数据另计。

### 3.3 与 gradient / 权重的区分

梯度是当前更新的输入，状态保存历史统计，权重是被更新的模型参数。状态需跨 step 保留，但可驻留 CPU、分片或以实现支持的格式保存。

### 3.4 8-bit optimizer

8-bit 优化器可量化部分状态以节省内存，实际占用包括块缩放等元数据，部分小张量可能保留高精度。不要将 $2P$ 字节当成所有实现的精确占用。 [bitsandbytes 文档](https://huggingface.co/docs/bitsandbytes/main/en/optimizers)

### 3.5 ZeRO 的分片层次

ZeRO-1 分片状态，ZeRO-2 再分片规约后的梯度，ZeRO-3 再分片参数。详细公式与通信口径见 [[ZeRO (DeepSpeed)]]。

## 4. 数学原理 / 公式

### 4.1 optimizer state 大小

若有 $P$ 个参与更新的参数，$k$ 份同形状状态，每元素 $b$ 字节，则 $M_{\rm state}=Pkb$。不同张量 dtype 或分片方式不同时，应逐项求和。

### 4.2 Adam（fp32）

$m,v$ 各为 FP32 时 $M=2\cdot4P=8P$ 字节，$P=7$B 时为 56 GB。

### 4.3 与权重的比

FP16 权重为 $2P$ 字节，故 $m,v$ 与权重的比值为 $8P/(2P)=4$。额外 FP32 master 权重不在该比值内。

### 4.4 ZeRO-1 分片后

理想均匀分片时每 rank 的 $m,v$ 为 $8P/D$ 字节。7B 参数和 $D=8$ 得到 7 GB/rank。

### 4.5 8-bit Adam

如果两份状态均以每元素 1 字节存放，其张量本体为 $2P$ 字节，7B 即 14 GB。这是理想下界示例，量化元数据与未量化张量另计。

### 4.6 训练总显存（7B, 8卡, ZeRO-1, FA+ckpt）

在 FP16 权重、FP16 梯度、FP32 master 权重与 $m,v$ 的理想假设下，ZeRO-1 的**模型状态**为 $4P+12P/D$，即 38.5 GB/rank。activation、临时 buffer、参数聚合和碎片另计。FA 与 checkpoint 影响激活部分，不能仅凭模型状态判断显卡容量是否足够。

## 5. 代码示例（可选

### 5.1 纯 Python 模拟 optimizer state 显存

```python
def adam_moment_bytes(parameters, bytes_per_element=4, dp_size=1):
    """两份同形状状态的理想每 rank 占用，不含 master 和元数据。"""
    return parameters * 2 * bytes_per_element / dp_size


parameters = 7_000_000_000
assert adam_moment_bytes(parameters) == 56_000_000_000
assert adam_moment_bytes(parameters, dp_size=8) == 7_000_000_000
print(f"FP32 m/v：{adam_moment_bytes(parameters) / 1e9:.0f} GB")
print(f"DP=8 分片：{adam_moment_bytes(parameters, dp_size=8) / 1e9:.0f} GB/rank")
```

## 6. 与其他知识点的关系

- [[Adam与AdamW]] 解释更新规则，[[gradient memory]] 解释梯度的生成和生命周期。
- [[ZeRO (DeepSpeed)]]、[[offloading (CPU-NVMe)]] 与 [[训练显存估计]] 分别解释分片、卸载与总账。

## 7. 常见误区与易错点

- **状态必须一直在 GPU**。它必须被后续更新正确使用，存储位置由卸载策略决定。
- **FP32 状态固定占权重四倍**。该比值依赖两份 FP32 状态与两字节权重的假设。
- **ZeRO-1 没有通信**。梯度规约和更新后参数同步都涉及通信。

## 8. 延伸细节

### 8.1 AdamW 与 weight decay

AdamW 对权重衰减采用解耦方式。它仍维护 $m,v$，权重衰减本身无需新增一份同形状动量。

### 8.2 Adafactor 的省显存

Adafactor 可对适用的矩阵二阶统计采用行、列分解，内存取决于参数形状与配置。

### 8.3 8-bit optimizer 的实现

检查量化粒度、缩放元数据、保留高精度的张量和优化器实现，再测峰值及收敛。

### 8.4 optimizer state 的卸载

状态可卸载至 CPU/NVMe。需要计入传输、主机内存和更新耗时，具体支持范围随实现变化。

### 8.5 LLM 训练显存预算

先按参数精度列出模型状态，再加激活、通信、临时计算和运行时开销，最后用具体配置测量峰值。

### 8.6 optimizer state 与训练稳定性

状态 dtype、loss scaling、梯度累积和更新精度会影响数值行为，应在实际任务验证。

### 8.7 推理无 optimizer state

纯推理无需执行优化器更新，通常不加载优化器状态。在线训练和混合任务应按自身进程实际加载情况核算。

### 8.8 GPU memory snapshot 中的 optimizer state

可在优化器第一次 step 前后对比 PyTorch 内存快照与参数的 optimizer.state，以确认按需创建及分配位置。 [PyTorch CUDA 内存工具](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

---

相关: [[Adam与AdamW]] | [[gradient memory]] | [[ZeRO (DeepSpeed)]] | [[训练显存估计]]
