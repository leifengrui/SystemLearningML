# 系统学习 ML

这是一个用 Obsidian 组织的机器学习、深度学习和 AI 基础设施知识库。21 章从张量、Transformer 和强化学习基础，延伸到分布式训练、推理引擎、RL 训推系统、集群数据、工程可靠性和昇腾 NPU。

## 开始阅读

在 Obsidian 中选择 `systemLearning/` 作为库目录，从[整体目录](systemLearning/整体目录.md)进入。GitHub 上可以直接浏览各章的 Markdown 文件。

| 入口 | 用途 |
|---|---|
| [从网格世界到异步 RL](systemLearning/04-强化学习基础/强化学习实践/从网格世界到异步RL.md) | 从手算价值和优势，到排查训练等待 |
| [强化学习 CPU 实验](systemLearning/04-强化学习基础/强化学习实践/强化学习CPU实验.md) 和 [GRPO 组采样与梯度实验](systemLearning/17-RL训推一体框架/GRPO体系/GRPO组采样与梯度实验.md) | 本地练习 Q-Learning、PPO 和一题多答 |
| [AsyncFlow 一题多答与训练排障](systemLearning/17-RL训推一体框架/数据流转与TQ/AsyncFlow一题多答与训练排障.md) | 追踪哪些回答已经可用、哪个消费者还在等 |
| [训推加速工程师学习路径](systemLearning/10-性能分析与优化/bottleneck分析/训推加速工程师学习路径.md) | 按工程问题选框架和实验 |
| [PD 与 RL 流水线性能排查](systemLearning/10-性能分析与优化/bottleneck分析/PD与RL流水线性能排查.md) | 回放训练等待，定位首 token 延迟 |
| [一次 decode 在昇腾上的执行路径](systemLearning/21-昇腾NPU执行与性能分析/执行路径/一次decode在昇腾上的执行路径.md) | 跟一次 vLLM-Ascend 请求到设备任务，NPU 侧的采集与排障入口 |
| [verl V1 架构与训练流程](systemLearning/17-RL训推一体框架/trainer与rollout/verl%20V1架构与训练流程.md) | 从 v0.10.0 的入口追到权重发布 |
| [整体目录](systemLearning/整体目录.md) | 按章节和小节浏览主题 |
| [路径地图](systemLearning/路径地图.md) | 按主题词查找笔记的目录和文件名 |
| [QA](systemLearning/QA.md) | 回看已回答的用户批注 |
| [AGENTS.md](AGENTS.md) | 笔记模板、索引维护及批注处理规则 |

## 阅读路径

| 目标 | 从这里开始 |
|---|---|
| 机器学习与模型基础 | 第 1–5 章，张量与自动微分 → Transformer → PyTorch → 强化学习与对齐 |
| 分布式训练 | 第 3 章 PyTorch 分布式 → 第 7 章通信与并行 → 第 11 章显存 → 第 15 章 Megatron |
| 推理系统 | 第 2 章自回归解码与 KV cache → 第 8 章推理优化 → 第 16 章引擎源码 |
| RL 训推 | 第 4 章 PPO → 第 5 章对齐 → 第 6 章角色与数据流 → 第 17 章 RL 训推 |

[整体目录](systemLearning/整体目录.md)的阅读路径提供逐笔记双链。

在 Obsidian 中，`Cmd/Ctrl + O` 快速打开笔记，`Cmd/Ctrl + Shift + F` 搜索全库。

## 补充笔记

先在路径地图里确认主题归属，优先扩充已有笔记。新增主题时同步登记整体目录和路径地图。在任意正文笔记中用 `【user】` 开头提问，答复落在对应笔记里，QA 记录答案的位置。
