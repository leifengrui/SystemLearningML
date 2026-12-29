# TransferQueue源码导读

> **所属章节**: [[整体目录#6.9 训练主控与执行引擎|训练主控与执行引擎]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **版本范围** verl v0.10.0 的 [requirements.txt](https://github.com/verl-project/verl/blob/v0.10.0/requirements.txt#L28) 固定 TransferQueue 0.1.12，[pyproject.toml](https://github.com/verl-project/verl/blob/v0.10.0/pyproject.toml#L35) 则允许更高版本。下文按 0.1.12 源码和 SimpleStorage 路径说明，上线先核实实际安装版本。

**Ray 管进程、资源和远程调用，TransferQueue（TQ）按分区、样本和字段保存与传输数据，verl 的 ReplayBuffer 决定取哪组样本。** 这三层的等待条件不同。看到 `ray.get` 时，先查返回的是提交确认、批元数据，还是完整张量。

## 1. 沿一次 rollout 找数据

假设训练分区 `train` 里，prompt A 的第一个 session 写入轨迹 `A_0_0`。把这条轨迹看作一行，`input_ids`、`response_mask`、`rm_scores`、`advantages` 是可能分阶段出现的列。

| 代码入口 | 这一步实际做什么 |
|---|---|
| [V1 TaskRunner](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py#L149-L169) | 将 `transfer_queue.enable` 设为 True 后调用 `tq.init`。只看默认 YAML 的 False 会误判 |
| [TQ 初始化](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/interface.py#L119-L246) | 创建或连接命名的 [Ray 控制器 actor](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/controller.py#L1107-L1115)，取得控制器地址与存储配置 |
| [AgentLoopManagerTQ](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L248-L262) | 把 prompt 批切成若干份，经 Ray 发给 worker。这里确实有 `ray.get`，它等各个远程方法返回 |
| [AgentLoopWorkerTQ](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L90-L110) | 远程方法为每条 prompt 启动后台任务后返回。此时生成可能尚未完成。会话随后通过 [async_kv_batch_put](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L182-L234) 写轨迹字段和 tag |
| [ReplayBuffer](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L386-L409) | 按选中的 prompt UID 收集轨迹键，返回 [KVBatchMeta](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/metadata.py#L916-L948)，包含 keys、tags、分区、可选字段和批级信息 |
| [Trainer 计算优势](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1894-L1955) | 显式取回 reward、mask、logprob 等列，转成 padded 数据计算，再把 advantages、returns 等写回 TQ。此处 trainer 仍会读取真实数据 |
| [Actor 更新](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L2015-L2023) | trainer 调用 worker group。调用方用元数据描述批次，worker 侧通过桥接层读数据，计算并返回训练指标 |

要查“3 个会话是否齐了、何时过滤和释放”，读 [[verl V1样本队列与版本追踪]]。TQ 库自带的 GRPO sampler 与 V1 这里调用的 ReplayBuffer 属于不同入口。

## 2. 元数据在哪里变成 TensorDict

1. [BatchData.chunk](https://github.com/verl-project/verl/blob/v0.10.0/verl/protocol.py#L1243-L1250) 可以先把用户键形式的 `KVBatchMeta` 转成带存储索引的 `BatchMeta` 再切分，减少各 rank 重复向控制器查键。转换时仅在指定 [meta.fields](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/transferqueue_utils.py#L302-L317) 时主动筛列。
2. [worker 注册器](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/base/decorator.py#L520-L535) 为函数包上 `tqbridge`。遇到元数据参数时，[读路径](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/transferqueue_utils.py#L160-L181) 用 `async_get_data` 取实际张量，再把批级配置补进 TensorDict。
3. [调用后](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/transferqueue_utils.py#L375-L420) 根据返回值是否带批维、当前 rank 是否需要收集来决定是否回写。不能假设所有结果都写进 TQ。

**为什么不让 driver 把全部输出 ray.get 回来再分发？** 若生产者和消费者分处不同节点，先拉到 driver 可能多一次跨节点传输，还会让 driver 同时持有整批对象。纯 Ray 也可直接传 [ObjectRef 给下游任务](https://docs.ray.io/en/latest/ray-core/patterns/unnecessary-ray-get.html)。TQ 额外提供按样本键和字段增量读写、查询就绪状态与清理的统一接口。实际是否节省内存取决于选列、拷贝和物化位置。

## 3. TQ 内部的控制与存储

- **查键**。[控制器](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/controller.py#L1841-L1914) 在分区内解析业务键与全局索引，跟踪字段元数据。`kv_list` 可用于查看键与 tag，不需要先把全部轨迹读回。
- **写入**。[async_kv_batch_put](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/interface.py#L1002-L1066) 校验键唯一性和批大小，再创建或获取元数据，附加 tag，写入字段。若存储写入后控制器登记失败，不能假定已自动回滚。
- **读取**。[async_kv_batch_get](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/interface.py#L1160-L1193) 检查键与所选字段。缺行或字段未就绪时会抛错，异步调用本身不保证一直等到字段就绪。V1 组就绪的轮询在 ReplayBuffer。
- **搬运**。SimpleStorage 按索引[分组路由](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/storage/managers/simple_storage_manager.py#L291-L309)，通过 ZMQ 并行请求不同存储单元并[合并结果](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/storage/managers/simple_storage_manager.py#L816-L928)。慢分片会拖住整批。若切换为 [RayStorageClient](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/storage/clients/ray_storage_client.py#L67-L118)，后端自身就会用 `ray.put/get`。不能把一种后端的数据路径套给所有配置。
- **清理**。[kv_clear](https://github.com/Ascend/TransferQueue/blob/v0.1.12/transfer_queue/interface.py#L1279-L1315) 可清指定字段或整行。逻辑清理后，其他进程已取回的张量、正在使用的对象引用或分配器缓存仍可能驻留。

## 4. 卡住或内存涨时先量哪一段

| 现象 | 用同一批 UID 核对 | 可区分的原因 |
|---|---|---|
| 提交没有返回 | Ray actor 是否已调度，远程方法是否开始，worker 是否在等初始化 | 资源不足、actor 排队或初始化阻塞。此时先看 [[Ray调试手段]] |
| 已提交，取样一直等 | pending、running、finished、failure 数量，最老入队步，过滤与补采次数 | 长尾 session、同分组反复补采、wait 版本门槛 |
| 取到键却读不到字段 | 分区、键、所选字段、对应生产者的 put 是否成功 | 写错分区、字段未生成、提前清理、元数据登记异常 |
| 单批 get 时间长 | 分别计时查元数据、读分片、结果组装、padding 与拷到设备，记录每个分片的字节和耗时 | 控制器压力、长序列集中在一个单元、网络或本地拷贝 |
| 主机内存增长 | 对比在途行数、未清理的轨迹、每行字节、driver 与存储进程内存、Ray 对象存储及 spill | 队列积压、重复物化、持有引用。只看 Ray 对象存储会漏掉 SimpleStorage 的内存 |

[verl 的示例配置](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/transfer_queue/transfer_queue.yaml#L6-L30) 中 SimpleStorage 的 `total_storage_size` 以样本数计，`null` 关闭容量检查。假设每秒写入 120 行、仅清理 100 行，平均每行实际驻留 2 MiB，则 60 秒后额外积压 $(120-100)\times60=1200$ 行，约 2400 MiB。该估算忽略临时拷贝和变长波动。先查净增长出在哪个阶段，再决定是否限流、缩短保留时间或增加存储单元。

**验证范围**。以上为两个固定 tag 的静态调用链。没有运行 Ray 集群、存储后端或吞吐压测。[[AsyncFlow论文全文中文翻译]] 介绍分离控制与数据流的设计背景，具体调度和版本规则以对应实现为准。

## 5. 同样叫 TQ，谁决定可以取数

| 实现 | 组和字段的判定位置 | 排查时先问 |
|---|---|---|
| 本文的 verl V1 与独立 TQ | ReplayBuffer 按 prompt、会话及状态选组，控制器和存储按键与字段交付数据 | 选中了哪些 UID，取回了哪些字段，何时清理 |
| [[AsyncFlow一题多答与训练排障]] 中的公开 recipe | 自带 [Manager](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_mgr.py#L335-L380) 根据消费者的必需列、已领取行、版本条件和 `get_n_samples` 选择索引 | 是哪一个消费者在等，它要求几行、需不需要整组、实际返回了几行 |

两者都要分开记录“已经选中、已经读回、已经训练、已经清理”。例如把已领取行数报成训练吞吐，会把分片抓取失败、训练前等待及后续重试都算入成功量。

---
相关: [[verl V1架构与训练流程]]、[[V1 async trainer]]、[[verl V1 Worker与执行引擎]]、[[RL角色拓扑]]、[[synchronous与asynchronous rollout]]、[[DAPO动态采样与AsyncFlow实现对照]]
