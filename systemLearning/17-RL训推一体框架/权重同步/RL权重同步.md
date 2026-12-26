# RL权重同步

> **所属章节**: [[整体目录#82. 权重同步|权重同步]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名** RL weight sync / 策略发布


## 1. 训练更新、发布、可见是三个事件

Actor 完成若干次优化器更新后，训练端选定一份一致的权重快照。推理端接收参数、装入模型、处理旧缓存和在途请求，之后才用新版本生成。**一次 `update_weights` 调用返回时做完了哪几步，取决于具体后端。**

## 2. 从 verl v0.10.0 读一次调用

沿 [CheckpointEngineManager.update_weights](https://github.com/verl-project/verl/blob/v0.10.0/verl/checkpoint_engine/base.py#L639-L668) 找实际分支。

| 分支 | 如何推进 | 查哪个完成事件 |
|---|---|---|
| `naive` | 直接等待 actor worker 组调用，worker 负责恢复必要资源并交给 rollout | worker 调用返回 |
| vLLM 原生传输 | 管理器走专用的 [WeightTransferEngine 路径](https://github.com/verl-project/verl/blob/v0.10.0/verl/checkpoint_engine/base.py#L687-L724) | 查专用路径的发送、接收和恢复生成 |
| 其他管理器后端 | 等待上一版提交，发起本次任务，得到 [WeightUpdateTicket](https://github.com/verl-project/verl/blob/v0.10.0/verl/checkpoint_engine/base.py#L418-L427) | 支持 `support_publish_weights` 时此处等训练侧发布，否则等 rollout 提交 |

在最后一种路径上，`wait_published()` 等训练侧发布这版参数，`wait_committed()` 等推理端交接任务结束。上一版未提交，下一次更新入口就可能被阻塞。后端允许提前返回也不保证整个 trainer 会提前进入下一阶段，继续找调用方的等待点和最后一次收尾。见 [提交和安装流程](https://github.com/verl-project/verl/blob/v0.10.0/verl/checkpoint_engine/base.py#L727-L795)。

**时间线算例**。若第 0 秒发起，第 2 秒发布，第 7 秒提交，第 5 秒就请求下一次更新，那么提前返回的调用用时 2 秒，下一次入口仍会等上一版 2 秒。比对性能时，单看第一次调用会漏掉后台工作及后续等待。

## 3. 张量怎样交接

[ActorRolloutRefWorker.update_weights](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/engine_workers.py#L810-L904) 根据后端传出执行引擎或逐张量参数。可从一个参数名开始，追踪训练端拥有者、导出形状与 dtype、目标 TP 切分维度、目标 rank 和加载完成。

例如一个按输出行切分的 $8\times4$ 权重，训练 TP=2 时每个 rank 持有 4 行。推理 TP=4 时每个 rank 需要 2 行。源 rank 0 可以把前 4 行分别发给目标 0、1，源 rank 1 负责目标 2、3。此例无需在每个进程还原整层。若切分轴、融合 QKV 排布或量化格式变化，需另做重排。[[weight sync mechanism]] 给出传输量与带宽下限。

## 4. 用四类记录复核一次发布

### 4.1 字节量

区分模型逻辑大小、导出的分片大小和瓶颈链路字节量。核对是否重复发送 DP 副本、是否只传适配器、基座版本是否匹配。CUDA IPC 共享句柄后仍需查加载和同步成本。

### 4.2 版本跨度

每 4 次优化器更新发布一次，只限定计划发布间隔。若请求在版本 10 生成，排队到版本 13 才消费，按发布序号已差 3 版。跨版本续跑的轨迹应记录每段生成版本，不能拿最后版本代表整条轨迹。限流、拒绝、等待和丢弃规则见 [[verl V1样本队列与版本追踪]]。

### 4.3 缓存与在途请求

旧权重产生的 KV 通常不能直接交给新权重继续使用。核对是否清空缓存、按版本隔离或重算前缀。检查中断请求是否重复、遗漏或混入错误的 token mask。失败副本在确认版本前应避免接收要求新版的请求。

### 4.4 墙钟

分别标出等待上次提交、导出、传输、加载、恢复及首次成功生成。按每个版本找最晚完成的必要副本。后台传输和训练重叠时，比较端到端时间及通信争用，不直接相加各 rank 计时。

### 4.5 概率与分布

固定前缀和动作，连续两次更新使该动作的 logprob 先升 0.1 再降 0.1，最终概率比仍为 1。版本差无法单独决定比率大小。先在同版上对齐 tokenizer、mask、位置、采样变换与模型精度，再比较跨版本概率及 [[importance sampling与off-policy correction]] 的权重分布。

---
相关: [[weight sync mechanism]] · [[V1 async trainer]] · [[rollout train reference logprob一致性]] · [[PD与RL流水线性能排查]]
