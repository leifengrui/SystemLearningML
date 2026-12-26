# Mamba

> **所属章节**: [[整体目录#104. 新型架构适配|新型架构适配]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名**: Mamba / selective SSM / 选择性状态空间模型 / 线性时间序列模型 / S6

## 1. 一个 token 怎么更新历史

**Mamba** 用选择性状态空间模型（selective SSM）将前缀压缩到定长状态。它仍能按 [[autoregressive decoding]] 逐 token 生成。对同一条序列，固定大小的是每层当前状态，训练激活、历史快照和混合模型的 [[KV cache]] 要另计。

把 Mamba-1 的一个内部通道单独拿出来。$x_t$ 是因果卷积和激活后的输入，$h_t$ 有 $N$ 个分量。时间步长 $\Delta_t$、写入向量 $B_t$ 和读取向量 $C_t$ 由输入决定。连续系统的对角系数 $A$ 是学习参数，离散系数才随 $\Delta_t$ 变化。

[作者实现 v2.2.4 的 step](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba_simple.py#L205-L234) 在无融合算子的分支中执行

$$
a_t=\exp(\Delta_t A),\quad b_t=\Delta_t B_t x_t,\qquad
h_t=a_t\odot h_{t-1}+b_t,\quad y_t=C_t^\top h_t+D x_t.
$$

$D x_t$ 是跳连。读出后还有门控与输出投影。$A$ 为负、$\Delta_t$ 为正时，时间步长越大，旧状态权重越小。模型仍可通过 $B_t$ 控制写入量。

### 离散化和实现的区别

对连续方程 $h'=Ah+Bx$，若一个时间步内输入和参数保持不变，积分得到旧状态项 $e^{\Delta A}h$ 和写入项 $(\int_0^\Delta e^{sA}\,ds)Bx$。标量 $A\ne 0$ 时，积分为 $(e^{\Delta A}-1)/A$。在零点附近展开指数，首项为 $\Delta$，对应上面实现的写入系数。

## 2. 为什么可以并行训练

若 $a,\bar B,C$ 固定，且初始状态为零，展开递推后，滞后 $k$ 步的输入权重是 $C^\top\operatorname{diag}(a)^k\bar B$，只依赖 $k$，可写成固定卷积。选择性 SSM 的参数依赖内容，不能直接共用这条固定卷积核。

但每步仍是仿射变换 $f_t(h)=a_t\odot h+b_t$。依次代入两步可得

$$
(f_2\circ f_1)(h)=(a_2\odot a_1)\odot h+(a_2\odot b_1+b_2).
$$

函数复合满足结合律，允许分块并做并行前缀扫描。顺序仍然重要，不能交换两块。训练和 prefill 可以并行处理已知输入，生成时下一项仍依赖采样结果。

Python 3 标量算例，验证保留边界状态才能接续前缀。

```python
def step(h, ab):
    a, b = ab
    return a * h + b

first, second = (0.5, 2), (0.25, 1)
a1, b1 = first
a2, b2 = second
merged = (a2 * a1, a2 * b1 + b2)
assert step(step(4, first), second) == step(4, merged) == 2
assert step(0, second) == 1  # 丢失前缀时输出不同
```

## 3. 从 S4 到 Mamba-2

- [HiPPO](https://arxiv.org/abs/2008.07669) 用在线多项式投影刻画历史。[S4](https://arxiv.org/abs/2111.00396) 利用结构化状态矩阵高效实现长序列卷积。
- [Mamba](https://arxiv.org/abs/2312.00752) 引入输入相关的选择机制。[参考实现](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba_simple.py#L96-L102) 初始化每通道的 `A_log` 为 $\log(1,\dots,N)$，再用 $A=-\exp(A_{\log})$ 得到负对角系数。
- [Mamba-2](https://arxiv.org/abs/2405.21060) 用结构化状态空间对偶（SSD）连接特定 SSM 与结构化注意力，可将块内运算组织为矩阵乘法，跨块传递状态。一般 softmax 注意力没有因此变成定长状态递推。论文的 2–8 倍加速针对核心层，整机吞吐另测。

## 4. 推理时保留多少数据

固定宽度和状态维度，扫描 $T$ 个 token 的状态更新量为 $O(T)$，接下来的单步更新量对 $T$ 为 $O(1)$。完整前缀不会逐项保留。评估长上下文时，可固定输入长度，增加要求精确找回的键值对数，分开记录召回率、延迟和缓存占用。

解码时每层至少要考虑 **SSM 状态与因果卷积历史**。两者形状见 [[Transformer与新型架构适配]]。若模型还含全局注意力，随长度增长的部分见 [[Hybrid架构]]。

---
相关: [[整体目录#104. 新型架构适配|新型架构适配]] | [[Hybrid架构]] | [[Transformer与新型架构适配]] | [[自注意力]] | [[位置编码]] | [[RoPE]] | [[KV cache]] | [[FlashAttention]] | [[MoE]] | [[autoregressive decoding]]
