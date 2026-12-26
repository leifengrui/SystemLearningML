# Diffusion LLM训练目标

> **所属章节**: [[整体目录#103. Diffusion LLM|Diffusion LLM]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 掩码扩散 / masked diffusion / score entropy / SEDD

## 1. 看模型预测什么

给定干净序列 $x$，前向过程生成被破坏的状态 $x_t$，模型学习怎样从它恢复数据。**状态空间、加噪方式和损失函数要分开描述**。

| 路线 | 前向状态与训练信号 |
|---|---|
| [Diffusion-LM](https://arxiv.org/abs/2205.14217) | 在连续向量上加入高斯噪声，学习去噪，还要把向量映回词表 |
| [MDLM](https://arxiv.org/abs/2406.07524)、[LLaDA](https://arxiv.org/abs/2502.09992) | 离散词元被替换成特殊 mask，典型目标是不同掩码率下的加权交叉熵 |
| [SEDD](https://arxiv.org/abs/2310.16834) | 在离散状态间学习概率比，例如相邻状态的 $p_t(y)/p_t(x)$，用 score entropy 训练。转移核也可选吸收态 |

这三行有交叉。吸收态描述加噪过程，score entropy 描述估计目标。把所有方法写成同一种逐词分类损失会丢掉条件。[DiffuLLaMA](https://arxiv.org/abs/2410.17891) 关注如何从自回归模型适配扩散语言模型，其中保留了预测位置的 shift。下面的 LLaDA 示例直接预测被遮住的原位置。

## 2. 拆开 LLaDA 的预训练损失

按[作者训练示例](https://github.com/ML-GSAI/LLaDA/blob/main/GUIDELINES.md) 的定长无填充情形，一批 $B$ 条，每条 $L$ 个位置。每条独立采样 $t_b\sim U[0,1)$，得到遮蔽概率 $p_b=\epsilon+(1-\epsilon)t_b$。在给定 $p_b$ 时，各位置独立抽取遮蔽指示量 $m_{bi}$。

只在 $m_{bi}=1$ 的原位置计算 $\ell_{bi}=-\log p_\theta(x_{bi}\mid x_t)$。位置被抽中的概率为 $p_b$，按 $1/p_b$ 加权后除以总位置数，得到

$$
\widehat{\mathcal L}=\frac{1}{BL}\sum_{b,i}\frac{m_{bi}}{p_b}\ell_{bi}.
$$

为什么没有除以本次遮住的位置数？固定原序列和 $p_b$ 时，按 $m_{bi}$ 分两种情况取期望，未遮住时贡献为零，遮住时出现概率抵消权重，所以 $\mathbb E[m_{bi}\ell_{bi}/p_b]=\mathbb E[\ell_{bi}\mid m_{bi}=1]$。右边仍依赖其余位置的遮蔽情况。换成随机的实际遮蔽数作分母，一般不再是同一个估计量。

## 3. 有提示词的微调

作者的 SFT 示例恢复提示词，保留它们作为可见上下文。每条只对回答区域中被遮住的位置计分，先按该条回答长度归一化，再对样本平均。令 $A_b$ 为对应回答位置集合，$L_b=|A_b|>0$，则

$$
\widehat{\mathcal L}_{\rm SFT}=\frac1B\sum_b\frac1{L_b}\sum_{i\in A_b}\frac{m_{bi}}{p_b}\ell_{bi}.
$$

对齐实现时核对 EOS、有效长度和填充策略。一个位置参与注意力、可被遮蔽、计入损失分母是三件不同的事。不要直接套用 [[autoregressive decoding]] 的 next-token shift。

## 4. CPU 算例

Python 3。设本次只遮住了两个位置，它们的交叉熵都为 2，原长度为 4，抽样概率为四分之一。一个位置也没抽到的样本贡献为零，不会出现除以零的问题。

```python
def estimated_loss(masked_losses, length, probability):
    assert length > 0 and 0 < probability <= 1
    return sum(masked_losses) / probability / length

assert estimated_loss([2, 2], 4, 0.25) == 4
assert estimated_loss([], 4, 0.25) == 0
```

本例的实际遮蔽位置均值为 2，与加权估计值 4 不同。训练时可以单次抽噪声水平，推理时需要多少次前向则由 [[iterative与parallel decoding]] 的采样规则决定。

---
相关: [[整体目录#103. Diffusion LLM|Diffusion LLM]] | [[iterative与parallel decoding]] | [[Diffusion LLM缓存与调度]] | [[autoregressive decoding]] | [[采样策略]] | score matching | [[自注意力]] | [[位置编码]] | [[speculative decoding]]
