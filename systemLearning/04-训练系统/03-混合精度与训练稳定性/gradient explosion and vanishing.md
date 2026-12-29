# gradient explosion and vanishing

> **所属章节**: [[整体目录#4.3 混合精度与训练稳定性|混合精度与训练稳定性]]
> **所属模块**: [[整体目录#四、训练系统|04-训练系统]]
> **别名**: 梯度爆炸 / 梯度消失 / vanishing and exploding gradients

## 1. 一句话定义

**梯度消失**是反向传播到部分参数时梯度过小，**梯度爆炸**是梯度过大，使更新不稳定或产生数值溢出。二者都可能在深层网络或长时间展开的 RNN 中出现。

## 2. 为什么需要它（动机与背景）

### 2.1 链式法则的连乘

反向传播将每层的局部 Jacobian 逐层相乘。它们可能持续缩小或放大某些方向。

### 2.2 深层网络的指数效应

层数增加时，缩放因子累积可能使早期层的信号很小或更新异常。

### 2.3 RNN 的消失（经典场景）

RNN 沿时间展开也产生多次连乘。长距离依赖的梯度容易受到影响。

### 2.4 LLM 训练的 loss spike

loss 突增有多种原因，可以结合梯度、数据和学习率排查，见 [[loss spike handling]]。

### 2.5 对策概览

初始化、残差与归一化可以改善训练条件，clip 可以控制大梯度。

## 3. 核心概念详解

### 3.1 连乘的数学

对网络 $x_l=f_l(x_{l-1})$，记 $J_l=\partial x_l/\partial x_{l-1}$，则

$$
\nabla_{x_0} L=J_1^\top J_2^\top\cdots J_L^\top\nabla_{x_L} L.
$$

标量网络的局部导数恒为 0.9 或 1.1 时，反向传播 100 层分别乘以 $0.9^{100}\approx2.66\times10^{-5}$ 和 $1.1^{100}\approx1.38\times10^4$。多维网络涉及矩阵方向和奇异值，不能只用各层平均导数判断最终结果。

### 3.2 激活函数的导数

sigmoid 的导数最大为 0.25，输入绝对值大时更接近零。ReLU 的导数在正区为 1、负区为 0。GELU 的导数随输入变化。激活、权重和输入分布共同决定梯度行为。

### 3.3 初始化的作用

合适初始化有助于控制前向信号和反向梯度的尺度。Xavier 方案常用于对称激活，He 方案常用于 ReLU 类激活，实际方差还受输入、网络结构和初始化形式影响。

### 3.4 residual 连接

对 $x_{l+1}=x_l+F(x_l)$，局部 Jacobian 是 $I+J_F$。恒等分支为梯度提供一条直接路径，但 $J_F$ 可抵消或放大该路径。例如标量 $F(x)=-0.9x$ 时，局部导数是 0.1，连续多层仍会消失。

### 3.5 normalization 的作用

LayerNorm 等方法调节激活尺度，影响梯度传播。它们不能保证梯度范数在所有层都稳定，也不保证激活服从正态分布。

### 3.6 gradient clipping

全局范数裁剪在阈值 $c$ 上限制送入优化器的梯度范数。它不放大小梯度，不能单独解决梯度消失。Adam 等自适应优化器的参数更新还取决于动量和二阶矩，更新量不等于裁剪后的梯度乘学习率。

## 4. 数学原理 / 公式

### 4.1 连乘

上面的矩阵链式法则保留每层顺序。矩阵乘法不满足交换律，所以不能把矩阵简化成无序的标量乘积。

### 4.2 指数增长/衰减

在标量且每层局部导数都为常数 $a$ 的简化模型中，$|\partial L/\partial x_0|=|a|^L|\partial L/\partial x_L|$。这个例子说明连乘趋势，实际模型的每层导数各异。

### 4.3 RNN 的消失

对于 $h_t=\sigma(W h_{t-1})$，$J_t=\operatorname{diag}(\sigma'(z_t))W$。若只看末时刻损失 $L_T$，则 $\nabla_{h_0}L_T=J_1^\top\cdots J_T^\top\nabla_{h_T}L_T$。多个时刻都有损失时，梯度还要加总各时刻的贡献。

### 4.4 He 初始化

ReLU 输入近似对称、权重独立且均值为零时，约一半激活被截断。选取 $\operatorname{Var}(W)\approx 2/n_{\text{in}}$ 可在上述假设下近似保持前向二阶矩。

### 4.5 gradient clip

$$
g_{\text{clipped}}=g\cdot\min\left(1,\frac{c}{\|g\|_2}\right).
$$

若 $\|g\|_2=0$ 则保持零梯度。AMP 使用 loss scaling 时，裁剪前先 unscale。分片梯度需要使用框架提供的全局范数方法，具体顺序取决于分布式实现。 [PyTorch AMP 示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-clipping)

## 5. 代码示例（可选

### 5.1 纯 Python 模拟连乘

```python
def propagated_gradient(local_derivative, depth):
    return local_derivative ** depth

print("收缩:", propagated_gradient(0.9, 100))
print("放大:", propagated_gradient(1.1, 100))
print("残差抵消后的局部导数:", 1 - 0.9)
```

### 5.2 gradient clip 模拟

例如梯度 $[3,4]$ 的范数为 5，阈值为 1 时，裁剪后变成 $[0.6,0.8]$。

## 6. 与其他知识点的关系

- 反向传播见 [[backward过程]]，残差路径见 [[残差连接]]。
- 更新异常及排查见 [[loss spike handling]]、[[clipping strategies]]、[[warmup]]。
- 溢出、下溢和缩放见 [[mixed precision training]]。

## 7. 常见误区与易错点

- **梯度爆炸必须达到 inf。** 数值仍有限但更新已经过大时，也可能导致训练不稳定。
- **残差连接保证梯度不衰减。** 恒等路径可能与残差分支相互抵消。
- **clip 可以解决梯度消失。** 范数低于阈值的梯度不会被 clip 放大。
- **loss spike 必然由梯度爆炸引起。** 数据异常、学习率和数值精度等也可能导致 spike，需要结合监控定位。

## 8. 延伸细节

### 8.1 LLM 训练的稳定性挑战

检查每层梯度与参数更新范数、loss、学习率和非有限值。先核实数据及混合精度配置，再定位异常出现的层和训练步骤。

### 8.2 RNN/LSTM 的消失

LSTM 的 cell state 有门控的直接路径。forget gate 的值在 0 到 1 之间，接近 1 时有利于保留长期信息，但整体梯度仍受其他路径和门控影响。

### 8.3 QK-norm

对 attention 的 Q、K 做归一化可以约束其尺度，缓解部分 logit 过大引发的训练不稳。效果依赖模型和实现。

### 8.4 混合精度与数值稳定

FP16 范围较窄，可能发生上溢或下溢。BF16 有更宽的指数范围，精度仍有限。loss scaling、FP32 累加及优化器状态可帮助控制数值误差。

### 8.5 gradient clipping 的实现

使用 PyTorch 时，普通模型可以调用 `torch.nn.utils.clip_grad_norm_`。FSDP 等分片训练应查看对应版本的全局范数 API，确保各 rank 按一致的全局范数裁剪。

### 8.6 诊断梯度问题

同时看梯度、权重和更新量，不要仅凭单个 loss 值推断根因。对可能存在的 NaN 和 Inf 单独计数。

### 8.7 LLM 的层数与稳定性

深度增加了传播路径的复杂度。残差、初始化、归一化和学习率调度共同影响可训练性。

---

相关: [[整体目录#4.3 混合精度与训练稳定性|数值稳定]] | [[loss spike handling]] | [[clipping strategies]] | [[warmup]] | [[mixed precision training]]
