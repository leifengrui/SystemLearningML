# 梯度累积与有效batch

> **所属章节**：[[整体目录#3. 训练工程基础|训练工程基础]]
> **所属模块**：[[整体目录#一、机器学习 / 深度学习基础|01-ML深度学习基础]]
> **所属小节**：§3

## 1. 一句话定义

梯度累积在**参数保持固定**的情况下，对多个 micro-batch 做反向，等梯度聚齐后再执行一次优化。等效于多大的 batch 取决于损失按样本、序列还是有效 token 归一化。

## 2. 为什么需要它（动机与背景）

显存限制的是一次前反向能容纳的序列和激活数量。积累多次梯度可以在相同的 micro-batch 显存下增加一次更新覆盖的数据。对变长序列，两个 micro-batch 即使有相同条数，也可能有不同数量的有效监督 token。

## 3. 核心概念详解

每个累积窗口开始时清梯度。每个 micro-batch 都在同一参数上计算梯度，反向结果加到梯度缓冲中，窗口结束再统一更新。若启用全局梯度范数裁剪，在累积和梯度同步完成后、更新前裁剪一次。每块各自裁剪会改变其相对权重。固定一批变长回答的单步参数对照见 [[token-level与sequence-level objective#8. 梯度对齐后，参数是否也对齐？|裁剪时点实验]]。

| 损失单位 | 同一个窗口的分母 | 例子 |
|---|---|---|
| 独立样本 | 参与损失的样本数 | 图像分类 |
| 每序列等权 | 有效序列数，每条序列先按自身规则算损失 | 先对每个回答取均值，再对回答取均值 |
| 每 token 等权 | 全窗口中 mask 为真的有效 token 数 | 按有效 token 求均值的语言模型训练 |

吞吐统计里的处理 token 可以包含未计入 loss 的 token。有效 batch 用**目标函数实际消费的单位**计数。

## 4. 数学原理 / 公式

设 micro-batch $j$ 的有效 token 数为 $N_j$，损失和为 $S_j=\sum_{t\in j}\ell_t$。窗口的 token 均值可以写成

$$
L=\frac{\sum_j S_j}{\sum_j N_j}
 = \sum_j \frac{N_j}{\sum_k N_k}\frac{S_j}{N_j},
$$

其中和式里的局部均值仅对 $N_j>0$ 的批次定义。第二步把每个分子乘除同一个 $N_j$，所以每个局部均值的权重与其有效 token 数成正比。各批有效 token 数相同时可以直接均分局部均值。数量不等时，均分通常会改变梯度。

对默认按 $D$ 个 rank **平均**梯度的 DDP，若 rank $r$ 的有效损失和为 $S_r$，全局有效 token 数为 $N$，让每个 rank 对 $D S_r/N$ 反向，规约后得到

$$
\frac{1}{D}\sum_{r=1}^D \nabla\left(\frac{D S_r}{N}\right)
= \nabla\left(\frac{\sum_r S_r}{N}\right).
$$

这里 $N$ 是由 mask 计算、跨 DP 汇总的常数，必要时先汇总整个累积窗口的 token 计数。实现已负责归一化时，要沿调用链核对分母和规约语义，避免重复除以累积步数或 DP size。 [PyTorch DDP 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

## 5. 代码示例（可选）

标准库示例。在线性损失 $L=\theta\sum_t x_t/N$ 中，下面各数字直接表示 token 对 $\theta$ 的梯度贡献。第一批 1 个 token，第二批 3 个 token。

```python
from math import isclose

micro_batches = [[1.0], [3.0, 3.0, 3.0]]
token_count = sum(map(len, micro_batches))
token_weighted = sum(sum(batch) for batch in micro_batches) / token_count
equal_micro_weight = sum(sum(batch) / len(batch) for batch in micro_batches) / len(micro_batches)

assert isclose(token_weighted, 2.5)
assert isclose(equal_micro_weight, 2.0)

# 两个 DP rank 分别处理上述两批，并在规约时对梯度取平均。
dp_size = len(micro_batches)
local_gradients = [dp_size * sum(batch) / token_count for batch in micro_batches]
assert isclose(sum(local_gradients) / dp_size, token_weighted)
```

## 6. 与其他知识点的关系

- 批次术语见 [[batch与mini-batch]]，框架配置和 PPO 更新步见 [[扩展阅读  verl中的batch|verl 中的 batch 粒度]]。
- 规约见 [[Distributed Data Parallel]]，DP、CP 和 TP 的 rank 计数见 [[EP TP DP CP组合规则]]。
- 变长序列见 [[sequence packing与动态采样]]，序列与 token 两种损失目标见 [[token-level与sequence-level objective]]。

## 7. 常见误区与易错点

- **总是用局部 mean 再除以累积次数。** 先对齐全窗口的目标和分母，尤其要处理长度不均和最后一个短窗口。
- **把所有卡都当数据副本。** TP、PP、CP 中多个 rank 可能参与同一份数据的计算。样本数按独立 DP 副本计。
- **让空 rank 单独跳过反向。** 多 rank 需要保持相同的 collective 顺序。局部零有效 token 应按框架约定贡献零梯度，全局分母为 0 时建议各 rank 一致跳过更新，并检查框架是否真的跳过了优化器。
- **把等效梯度当成逐位复现。** BatchNorm 统计、随机性和浮点求和顺序都可能随切分改变。

## 8. 延伸细节

排查有效 batch 是否符合预期，记录每个 optimizer step 的样本数、有效 token 数和实际累积次数。比较两种切法时固定参数和样本，先比较归一化后的梯度，再比较 optimizer 更新。

---

相关：[[batch与mini-batch]] · [[Distributed Data Parallel]] · [[token-level与sequence-level objective]]
