# Megatron distributed checkpoint

> **所属章节**: [[整体目录#63. distributed checkpoint|distributed checkpoint]]
> **所属模块**: [[整体目录#十五、训练框架源码|15-训练框架源码]]
> **版本**: 以下以 Megatron Core core_v0.15.0 源码为例，具体格式与恢复支持随版本和配置变化。

[序列化入口](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/dist_checkpointing/serialization.py) · [训练保存加载](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/training/checkpointing.py) · [优化器状态格式](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.0/megatron/core/optimizer/distrib_optimizer.py)

## 1. 一句话定义

分布式 checkpoint 使用分片元数据描述全局张量与本地数据，支持按目标布局加载。optimizer 是否可跨拓扑恢复依赖状态格式与版本。

## 2. 为什么需要它（动机与背景）

模型和训练状态分布在多个 rank，需要可验证的存储布局与加载映射。

### 2.1 单进程汇总的显存爆

集中汇总可能造成内存和 IO 瓶颈。是否汇总仍取决于选择的保存策略。

### 2.2 并行配置的切换

sharded state dict 描述目标分片；可支持的重分片范围需结合模型与 optimizer 状态格式验证。

### 2.3 optimizer state 与 scheduler

断点续训通常需模型、optimizer、scheduler、迭代步、RNG 和数据进度，具体保存项由训练入口和数据管道决定。

### 2.4 每 rank 独立落盘

保存可能涉及 rank 协同、公共状态和分片状态，不能概括成每 rank 写一个独立文件。

### 2.5 Megatron 自研格式

legacy 与分布式格式的布局不同，分别检查配置和实际产物。

## 3. 核心概念详解

以下按该版本的 legacy 与 dist_checkpointing 路径讨论。

### 3.1 目录结构

| 项目 | legacy | dist_checkpointing |
|---|---|---|
| 入口 | 训练 checkpointing | 分片 state dict 和保存策略 |
| 布局 | 含 mp_rank 的路径 | common 状态、分片数据和元数据 |
| 恢复 | 取决于并行配置和实现 | 按目标 sharded state dict 加载 |

### 3.2 文件命名

0.15.0 的 legacy 名称包含 tensor rank，并在启用 PP/EP 时附加对应 rank。mp_rank 不是 DP 与 EP 的合并编号。

### 3.3 每 rank 存的内容

模型和 optimizer 张量可含 shard、复制项及公共状态；数据进度是否保存需查应用。

### 3.4 saver 流程

构造带 ShardedTensor / ShardedObject 的 state dict 后交给 dist_checkpointing.save，由保存策略处理。

### 3.5 loader 流程

加载方构造当前布局的 sharded state dict，传给 dist_checkpointing.load，由后端按映射读取。

### 3.6 跨配置 re-shard

一维 4 片改 2 片可合并相邻区间；真实加载依据全局 shape、offset、复制信息及 optimizer 格式。

### 3.7 meta 信息

该版本序列化入口写 common.pt 与 metadata.json。具体分片文件布局取决于策略。

### 3.8 flatten param（Megatron-LM）与 per-param（FSDP2）

训练 optimizer 可用 flat buffer，checkpoint 的逻辑分片也可按模型参数或 buffer 空间表达。

### 3.9 与 DCP 的对齐

dist_checkpointing 提供分片 state dict 与策略抽象，兼容性依具体 backend 与版本。

## 4. 数学原理 / 公式

以下是单个一维张量的理想计算，真实 checkpoint 还包含复制、padding 和元数据。

### 4.1 每 rank 存储量

长度 N 均匀分成 D 片时每片逻辑元素数 N/D。实际写盘量取决于副本选择、dtype 和 backend。

### 4.2 跨配置 re-shard 的拼接

旧片 [0,N/4)、[N/4,N/2) 可合并为目标 [0,N/2)，前提是全局索引及分片维度一致。

### 4.3 通信开销

保存和加载可能涉及元数据校验、协调和数据汇集。0.15.0 的部分 optimizer 格式在 DP rank 0 汇聚。

### 4.4 显存

峰值受状态格式、临时聚合、异步快照与 backend 影响，应按配置实测。

## 5. 代码示例（可选）

以下用区间解释保存与重分片，不依赖 GPU。

### 5.1 Megatron saver

训练循环组织保存；函数参数及包含状态以对应版本入口为准。

### 5.2 Megatron loader

恢复前检查格式、版本和模型配置，恢复后检查 optimizer、scheduler、RNG 与数据进度。

### 5.3 Megatron Core DCP 接口

例如旧分片 [0,1]、[2,3]、[4,5]、[6,7] 可重组为 [0,1,2,3]、[4,5,6,7]。此算例只展示一维张量的布局变化。

```python
old_shards = [[0, 1], [2, 3], [4, 5], [6, 7]]
values = [item for shard in old_shards for item in shard]
new_shards = [values[:4], values[4:]]
assert new_shards == [[0, 1, 2, 3], [4, 5, 6, 7]]
```

## 6. 与其他知识点的关系

关联 [[distributed checkpoint]]、[[state_dict分片]]、[[Megatron distributed optimizer]]、[[HF与Megatron checkpoint转换]] 和 [[gradient checkpointing]]。

## 7. 常见误区与易错点

- 模型权重恢复成功不保证 optimizer、RNG 和数据进度也已恢复。
- legacy 文件名不能代表 torch_dist 的数据布局。
- 拓扑变更后需在目标配置验证完整恢复。

## 8. 延伸细节

记录模型并行配置、optimizer 分片格式、backend、版本和 dtype。

### 8.1 flatten param 的细节

该版本提供 fully_reshardable、dp_reshardable 等格式，支持范围不同；fully_reshardable 保存时会在 DP rank 0 汇聚。

### 8.2 异步 IO 与 checkpoint 阠塞

异步保存可返回待完成请求，调用方需等待并确认 checkpoint 完整后用于恢复。

### 8.3 与 [[HF与Megatron checkpoint转换]] 的衔接

转换 HF 时需检查参数名、shape、TP/PP 分片和 dtype，见 [[HF与Megatron checkpoint转换]]。

### 8.4 内容来源

依据页首固定版本源码静态核查。尚未实测跨拓扑恢复或 IO 性能。
\n---\n相关: [[distributed checkpoint]] | [[Megatron distributed optimizer]]\n