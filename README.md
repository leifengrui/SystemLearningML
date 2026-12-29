# 系统学习 ML

从一个请求、一次参数更新或一组 RL 样本出发，学习训练与推理系统加速。在 Obsidian 打开 `systemLearning/` 后进入 [整体目录](systemLearning/整体目录.md)。在 GitHub 可直接浏览下表的文件夹。

| 篇目 | 要解决的问题 |
|---|---|
| [01-前置基础](systemLearning/01-前置基础/) | 读懂形状、精度、梯度与设备执行 |
| [02-模型与学习算法](systemLearning/02-模型与学习算法/) | 从模型结构推出计算和存储需求 |
| [03-算子与编译](systemLearning/03-算子与编译/) | 定位热点，检查算子、图编译和数值误差 |
| [04-训练系统](systemLearning/04-训练系统/) | 跟踪一次参数更新，解释显存与扩展效率 |
| [05-推理系统](systemLearning/05-推理系统/) | 拆解一次请求，衡量首字、解码和达标吞吐 |
| [06-强化学习与后训练](systemLearning/06-强化学习与后训练/) | 从学习目标追到样本、权重和质量验收 |
| [07-AI基础设施与性能工程](systemLearning/07-AI基础设施与性能工程/) | 跨进程、网络与存储归因，设计可复现实验 |

## 学习导航

[知识体系全景图](systemLearning/00-学习导航/知识体系全景图.md) · [训练加速学习路线](systemLearning/00-学习导航/训练加速学习路线.md) · [推理加速学习路线](systemLearning/00-学习导航/推理加速学习路线.md) · [RL Infra 学习路线](systemLearning/00-学习导航/RL%20Infra%20学习路线.md) · [算子开发学习路线](systemLearning/00-学习导航/算子开发学习路线.md) · [昇腾专题导读](systemLearning/00-学习导航/昇腾专题导读.md) · [性能排障索引](systemLearning/00-学习导航/性能排障索引.md) · [框架源码阅读地图](systemLearning/00-学习导航/框架源码阅读地图.md) · [常用公式与速查表](systemLearning/00-学习导航/常用公式与速查表.md) · [旧章对照](systemLearning/00-学习导航/旧章对照.md)

## 常用入口

| 入口 | 用途 |
|---|---|
| [训推加速实测验收](systemLearning/07-AI基础设施与性能工程/01-性能归因与实验设计/训推加速实测验收.md) | 用同一负载比较推理、训练、异步 RL 和算子融合 |
| [从网格世界到异步 RL](systemLearning/06-强化学习与后训练/01-决策过程与价值估计/从网格世界到异步RL.md) | 从手算价值和优势，到排查训练等待 |
| [强化学习 CPU 实验](systemLearning/06-强化学习与后训练/01-决策过程与价值估计/强化学习CPU实验.md) 和 [GRPO 组采样与梯度实验](systemLearning/06-强化学习与后训练/05-组内优势与策略优化/GRPO组采样与梯度实验.md) | 本地练习 Q-Learning、PPO 和一题多答 |
| [AsyncFlow 一题多答与训练排障](systemLearning/06-强化学习与后训练/09-训练主控与执行引擎/AsyncFlow一题多答与训练排障.md) | 追踪哪些回答已经可用、哪个消费者还在等 |
| [训推加速工程师学习路径](systemLearning/07-AI基础设施与性能工程/01-性能归因与实验设计/训推加速工程师学习路径.md) | 按工程问题选框架和实验 |
| [PD 与 RL 流水线性能排查](systemLearning/07-AI基础设施与性能工程/01-性能归因与实验设计/PD与RL流水线性能排查.md) | 回放训练等待，定位首 token 延迟 |
| [一次 decode 在昇腾上的执行路径](systemLearning/05-推理系统/06-多卡推理与昇腾排障/一次decode在昇腾上的执行路径.md) | 跟一次 vLLM-Ascend 请求到设备任务，NPU 侧的采集与排障入口 |
| [verl V1 架构与训练流程](systemLearning/06-强化学习与后训练/09-训练主控与执行引擎/verl%20V1架构与训练流程.md) | 从 v0.10.0 的入口追到权重发布 |
| [整体目录](systemLearning/整体目录.md) | 按章节和小节浏览主题 |
| [路径地图](systemLearning/路径地图.md) | 按主题词查找笔记的目录和文件名 |
| [QA](systemLearning/QA.md) | 回看已回答的用户批注 |
| [AGENTS.md](AGENTS.md) | 笔记模板、索引维护及批注处理规则 |

## 补充笔记

先在路径地图里确认主题归属，优先扩充已有笔记。新增主题时同步登记整体目录和路径地图。在任意正文笔记中用 `【user】` 开头提问，答复落在对应笔记里，QA 记录答案的位置。
