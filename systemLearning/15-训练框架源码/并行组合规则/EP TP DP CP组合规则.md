# EP TP DP CP组合规则

> **所属章节**：[[整体目录#62. 并行组合规则|并行组合规则]]
> **所属模块**：[[整体目录#十五、训练框架源码|15-训练框架源码]]
> **所属小节**：§62

## 1. 一句话定义

Megatron Core 用两套 rank 分组描述同一批设备。稠密路径按 **TP × CP × DP × PP** 划分，MoE 专家路径按 **ETP × EP × EDP × PP** 划分。这里 ETP 是专家张量并行，EDP 是专家参数的数据并行。下文以 `core_v0.15.0` 的 Transformer decoder 初始化为例。

## 2. 为什么需要它（动机与背景）

读配置时，先弄清每个维度切什么。正向有激活、序列和 token 路由的通信，反向有对应的梯度传输与规约。两段代码都能用同一批 rank，但共享普通参数的 rank 组和共享某个专家参数的 rank 组可能不同。

## 3. 核心概念详解

| 方式 | 切分对象 | rank 上保留的局部工作 | 典型通信 |
|---|---|---|---|
| [[Data Parallel|DP]] | 样本 | 一组模型分片处理自己的样本 | 同一稠密参数分片的梯度规约，组可包含 CP |
| [[Tensor Parallel|TP]] | 层内权重与张量 | 共同处理同批 token 的一部分矩阵计算 | all-reduce 或 all-gather、reduce-scatter |
| [[Pipeline Parallel|PP]] | 层 | 各 stage 顺序处理 micro-batch | stage 之间点对点传递激活与梯度 |
| [[Context Parallel|CP]] | 每条序列的上下文 | 本 rank 负责局部 Q 对应的 attention 输出 | 不同序列块之间交换 K/V。Ring 实现可逐块轮转 |
| [[Sequence Parallel|SP]] | TP 组内部分算子的激活 | LayerNorm、Dropout 等使用局部序列块 | 在需要完整序列的 TP 计算前 all-gather，之后 reduce-scatter |
| [[专家并行|EP]] | MoE 专家 | 持有部分专家，计算 router 分来的 token | token dispatch 与 combine，典型实现用 all-to-all |
| ETP | 单个专家的权重 | 分摊同一专家的矩阵计算 | 专家张量并行通信 |
| EDP | 同一专家分片的副本 | 各副本处理抵达本地的 token | 同一专家分片副本间的梯度规约 |

同一 stage 内，每个 rank 有一套稠密坐标，也有一套专家坐标。源码分别创建 `decoder_rank_generator` 和 `expert_decoder_rank_generator`，并检查两者的 PP 组一致。SP 复用 TP 组。CP 把同一条序列的上下文拆给多个 rank，稠密权重在 CP 组内复制，因此稠密梯度归约还要覆盖这些上下文分片的贡献。 [Megatron Core v0.15.0 分组源码](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/parallel_state.py#L633-L737) · [Context Parallel 说明](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/user-guide/features/context_parallel.html)

## 4. 数学原理 / 公式

设总 rank 数为 $W$。稠密路径的每个数据副本包含 $TP\cdot CP\cdot PP$ 个 rank，因此 $DP=W/(TP\cdot CP\cdot PP)$。MoE 路径每组专家覆盖 $ETP\cdot EP\cdot PP$ 个 rank，因此 $EDP=W/(ETP\cdot EP\cdot PP)$。两式的被除数都是同一个 $W$。

$$
W=TP\cdot CP\cdot DP\cdot PP=ETP\cdot EP\cdot EDP\cdot PP
$$

例如 $W=32,\ TP=2,\ CP=2,\ PP=2,\ ETP=2,\ EP=4$。稠密侧 $DP=32/(2\cdot2\cdot2)=4$，专家侧 $EDP=32/(2\cdot4\cdot2)=2$。若每个 DP 副本每次处理 2 个序列、累积 8 个 micro-batch，则一次参数更新覆盖 $4\cdot2\cdot8=64$ 个序列。同一序列上的 CP、TP 分片与同一 micro-batch 经过的 PP stage 都只计一次。变长样本的有效 token 归一化见 [[梯度累积与有效batch]]。

## 5. 代码示例（可选）

CPU 上检查整除与 batch 计数。框架初始化还会检查 PP 组一致性等约束。

```python
def parallel_sizes(world_size, tp, cp, pp, etp, ep):
    dense_group = tp * cp * pp
    expert_group = etp * ep * pp
    if world_size % dense_group or world_size % expert_group:
        raise ValueError("总 rank 数必须是两套布局各自分组规模的倍数")
    return world_size // dense_group, world_size // expert_group


dp, edp = parallel_sizes(world_size=32, tp=2, cp=2, pp=2, etp=2, ep=4)
assert (dp, edp) == (4, 2)
assert dp * 2 * 8 == 64
print(f"DP={dp}, EDP={edp}")
```

## 6. 与其他知识点的关系

- 基础模型见 [[3D parallelism]]，其中 CP 取 1 时，稠密侧公式退化为经典 TP × PP × DP。
- MoE token 重排见 [[MoE token dispatcher]]，专家线性层合并计算见 [[grouped GEMM]]。
- 参数和优化器归约分别落在相应组内，见 [[Megatron distributed optimizer]] 和 [[process group]]。

## 7. 常见误区与易错点

- 配置了 EP 就把总卡数算成 TP × CP × DP × PP × EP。公式中如果 DP 已经是稠密组规模，EP 已由同一批 rank 上的另一套坐标吸收。
- 把 SP 当成额外的 rank 乘数。Megatron 的 SP 在 TP 组内切激活。
- 用 world size 当数据副本数算 batch。用于样本计数的是稠密 DP，每条序列跨多个 CP/TP rank 仍只算一条。

## 8. 延伸细节

实际排查时，对一个 rank 分别打印 PP、TP、CP、dense DP、带 CP 的 dense DP、EP、ETP 和 EDP 组成员。性能分析需要把 profiler 中的 collective 对应到通信组，再按组内字节数和链路定位；单凭一张 rank 布局图推不出跨节点流量或重叠收益。

## 9. 多机扩展视角

上表的 $W$ 公式在多机下有明确的拓扑读法：$TP\cdot CP$ 受 NVSwitch domain 限制优先填满单机，PP 跨机吸收层数，$DP=W/(TP\cdot CP\cdot PP)$ 是跨机的主要扩展维；专家侧 $EDP=W/(ETP\cdot EP\cdot PP)$ 同理，EP 天然跨机。

扩卡是否划算要分两种口径算账：**固定全局工作量**时每 rank 计算随 $W$ 缩小，但 DP 梯度规约（每 rank 约 $2qg$ 字节，与 $D$ 基本无关）和流水线气泡时间是常数项，扩展效率随 $W$ 衰减；**固定每卡工作量**时 step 时间近似不变，吞吐近似线性。两种口径的通信/时延账、按显存与拓扑选 TP/PP/DP/CP/EP 的决策路径、以及各方案的推翻判据（TP 跨机、PP 气泡超阈值、EP all-to-all 倾斜尾部等），展开见 [[多机扩展效率与并行选择]]。

---

相关：[[整体目录#62. 并行组合规则|并行组合规则]] · [[专家并行]] · [[Context Parallel]] · [[Sequence Parallel]] · [[多机扩展效率与并行选择]]
