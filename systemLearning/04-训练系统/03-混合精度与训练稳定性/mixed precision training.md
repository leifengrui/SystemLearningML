# mixed precision training

> **所属章节**: [[整体目录#4.3 混合精度与训练稳定性|混合精度与训练稳定性]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **难度**: 中级~进阶

## 1. 一句话定义

**混合精度训练**让不同算子和训练状态使用不同精度。读配置时先分清参数存储、算子计算、梯度累加和通信四种 dtype。

## 2. 为什么需要它（动机与背景）

把同一个张量从 fp32 换成 16 位，存储字节数减半。训练峰值还包括优化器状态、临时转换和激活。实际加速取决于硬件、算子形状和瓶颈。

> [!note] 解答：哪里是要用高精度的（必须保 fp32）？
> 优先检查三处。参数更新很小时，低精度舍入可能让权重不变。Adam 的矩估计和长序列求和会积累舍入误差。softmax、归一化和 loss 对指数与统计量敏感。可用 fp32 更新、累加或计算关键统计量，再与 fp32 基线比较。具体精度由算子与优化器决定，输出 dtype 无法说明内部累加精度。

## 3. 核心概念详解

| 路线 | 要关注什么 |
|---|---|
| bf16 autocast | 指数范围接近 fp32，通常不用 [[loss scaling]]。有效位较少，注意小更新 |
| fp16 autocast | 动态范围窄，常用 GradScaler 缓解反向下溢。前向也要查 inf |
| FP8 | 依赖专门的内核与缩放策略，关注格式、缩放粒度和饱和率 |

在 PyTorch 原生 AMP 中，模型可以一直保存 fp32 参数。autocast 为适用的运算选择 dtype，例如 CPU bf16 下的 linear。原地操作、显式传入 dtype 或 `out=` 的操作不走通常的自动转换。前向与 loss 放进上下文，反向放在外面。显式调用 `model.half()` 会改变参数存储。

## 4. 数学原理 / 公式

bf16 有 7 位显式尾数。在 $[1,2)$，相邻值相差 $2^{-7}$。用最近舍入把 $1+10^{-4}$ 写回 bf16，结果仍是 1。保留 fp32 参数做更新，可将多次小更新积累起来。某些框架另存 fp32 master 权重，原生 AMP 的 fp32 参数本身就可承担此角色。

## 5. 代码示例

PyTorch 2.8，CPU。检查参与计算的输出与最终累积的梯度。

```python
import torch

layer = torch.nn.Linear(4, 2)
x = torch.ones(3, 4)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = layer(x)
    loss = y.float().square().mean()
loss.backward()
assert y.dtype == torch.bfloat16
assert layer.weight.dtype == layer.weight.grad.dtype == torch.float32
assert torch.tensor(1 + 1e-4, dtype=torch.bfloat16).item() == 1
```

## 6. 与其他知识点的关系

[[数值类型与精度]] 解释表示范围，[[loss scaling]] 给出裁剪、跳步与梯度累积顺序，[[训练显存估计]] 按实际副本核算峰值。

## 7. 常见误区与易错点

- **打开 autocast 就能减少通信量。** 检查 [[all-reduce]] 输入和通信配置。fp32 梯度仍可能按 fp32 传输。
- **所有激活都减半。** 部分算子保持 fp32，[[gradient checkpointing]] 还会改变哪些激活需要保存。
- **fp32 输入就知道是否用了 TF32。** 在支持的 GPU 上还取决于后端和设置。PyTorch 2.8 的 CUDA matmul 与 cuDNN 卷积有各自的开关。

## 8. 延伸细节

以未分片、已分配梯度与两个 fp32 Adam 矩的稠密模型为例，每参数的常驻字节数可按下表相加。忽略 step 标量、缓存、激活和工作区。

| 实现示例 | 模型参数 | 梯度 | 另存 master | [[Adam与AdamW]] 两个矩 | 合计 |
|---|---:|---:|---:|---:|---:|
| 原生 AMP，fp32 参数 | 4 | 4 | 0 | 8 | 16 |
| bf16 参数与梯度，另存 fp32 master | 2 | 2 | 4 | 8 | 16 |

若还保留 fp32 主梯度，按实际共存时间另计。使用 [[ZeRO (DeepSpeed)|ZeRO]] 或 [[Fully Sharded Data Parallel|FSDP]] 时，逐项确定分片范围。

[PyTorch 2.8 autocast 算子规则](https://docs.pytorch.org/docs/2.8/amp.html) · [CUDA 与 TF32](https://docs.pytorch.org/docs/2.8/notes/cuda.html)

---
相关: [[整体目录#4.3 混合精度与训练稳定性|训练工程基础]]、[[数值类型与精度]]、[[loss scaling]]、[[Adam与AdamW]]、[[backward过程]]
