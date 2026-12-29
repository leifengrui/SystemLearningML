# loss scaling

> **所属章节**: [[整体目录#4.3 混合精度与训练稳定性|混合精度与训练稳定性]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **难度**: 中级

## 1. 一句话定义

在前向算出 loss 后、反向之前乘正数 $S$，让反向传播中的小梯度更容易用 fp16 表示。更新前还原梯度，避免改变学习率和[[梯度裁剪]]阈值。

## 2. 为什么需要它（动机与背景）

fp16 最小正规格化正数是 $2^{-14}$，再小还有 10 位尾数能编码的次正规数，最小到 $2^{-24}$。所以 $10^{-5}$ 仍可表示，但精度降低。某些内核会把次正规数冲零。已经在前向溢出的值，放大 loss 无法修复。

## 3. 核心概念详解

1. 用 autocast 算前向和 loss，退出上下文后调用 `scaler.scale(loss).backward()`。
2. 如需检查或裁剪真梯度，累积完成后对每个 optimizer 调一次 `scaler.unscale_(opt)`，再裁剪。
3. 调用 `scaler.step(opt)`。它会识别已经做过的 unscale，并在发现非有限梯度时跳过该优化器的更新。直接调用 `opt.step()` 会绕过这层保护。
4. 全部优化器处理完再 `scaler.update()`。默认配置下，发现非有限梯度会让 scale 减半，连续 2000 次成功后翻倍。scale 也可能小于 1。

## 4. 数学原理 / 公式

对参数 $\theta$，$S$ 在整个累积窗口中为常数，所以 $\nabla_\theta(SL)=S\nabla_\theta L=Sg$。理想算术下除以 $S$ 恢复原梯度。若各 micro-batch 的 $S$ 不同，累积后就不能用一次除法还原。

### 与 clip 的顺序

若先把 $Sg$ 的范数裁到 $C$，再除以 $S$，真梯度的范数上限就变成 $C/S$。例如 $S=1024,C=1$ 时，原本范数为 0.5 的梯度也会被压到约 0.00098。**先还原再裁剪**。

## 5. 代码示例

PyTorch 2.8，CPU 可运行。这里用 fp32 和人工注入的 inf 检查更新顺序，不模拟 GPU 的 fp16 运算。

```python
import torch

p = torch.nn.Parameter(torch.tensor(1.0))
opt = torch.optim.SGD([p], lr=0.1)
scaler = torch.amp.GradScaler("cpu", init_scale=1024)
for factor in (2.0, float("inf")):
    opt.zero_grad(set_to_none=True)
    loss = p * factor
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p], 1.0)
    scaler.step(opt)
    scaler.update()
    torch.testing.assert_close(p.detach(), torch.tensor(0.9))
assert scaler.get_scale() == 512
```

第一步梯度 2 被裁到约 1，参数从 1 降到约 0.9。第二步检测到 inf，参数不变。CUDA fp16 训练使用 `torch.amp.GradScaler("cuda")`，旧的 `torch.cuda.amp.GradScaler` 已弃用。

## 6. 与其他知识点的关系

[[梯度累积与有效batch]] 先决定每个样本或 token 的权重。损失缩放只改善中间数值的表示，无法代替目标归一化。[[Adam与AdamW]] 应收到还原后的梯度。

## 7. 常见误区与易错点

- bf16 指数范围接近 fp32，通常无需 scaler，但仍会舍入、溢出或出现 NaN。
- 频繁跳步时先检查放大前的 loss 和各层输出，再检查 scale。普通梯度裁剪不能修复已出现的 inf。
- 默认初值 $2^{16}$ 会把可表示的真梯度上界也除以 $2^{16}$。例如某中间梯度必须存成 fp16 时，其放大前的绝对值上界约为 $65504/65536$。

## 8. 延伸细节

[[mixed precision training]] 中的 FP8 张量缩放会按张量或块选择因子，与反向前缩放一个标量 loss 的作用位置不同。分布式训练还要保证各 rank 的缩放与跳步决策一致。

[PyTorch 2.8 AMP](https://docs.pytorch.org/docs/2.8/amp.html) · [裁剪与梯度累积](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html)

---
相关: [[整体目录#4.3 混合精度与训练稳定性|训练工程基础]]、[[mixed precision training]]、[[数值类型与精度]]、[[梯度裁剪]]、[[Adam与AdamW]]
