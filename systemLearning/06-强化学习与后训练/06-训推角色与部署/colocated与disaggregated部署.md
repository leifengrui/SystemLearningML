# colocated与disaggregated部署

> **所属章节**: [[整体目录#6.6 训推角色与部署|训推角色与部署]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **别名**: colocate / disaggregate / 训推共置 / 训推分池 / 3D-HybridEngine

判断 actor 训练和 rollout 生成是否共置，先列出两者使用的**物理 GPU 集合**。再看时间轴，确认何时生成、何时更新权重、何时开始使用新版本。

| 同一台 8 卡机器 | 部署关系 | 需要检查 |
|---|---|---|
| 两者轮流使用 0–7 号卡 | 共置（colocated） | 切换时能释放多少显存，权重是否要重分片 |
| 训练用 0–3，生成用 4–7 | 分离（disaggregated） | 两池各自吞吐、传权路径、是否争用同一网卡 |
| 训练用 0–3，生成常驻 4–7，空闲时再借 0–3 | 混合 | 借卡带来的有效样本能否抵消暂停、迁移和恢复成本 |

同一组卡也可以横跨多台机器。查部署时按节点和 GPU UUID 对齐各进程，容器内的 `cuda:0` 可能对应不同物理卡。对 reference、critic、reward 同样逐对判断，见 [[RL角色拓扑]]。推理内部的 [[PD分离]] 划分的是 prefill 与 decode 两个阶段。

## 共置为什么仍要传权重

训练常把参数分片保存在多个 rank 上。生成时若缩小张量并行度，每个 rank 就需要更多权重。即便设备完全相同，仍可能需要收集分片、转换布局或把权重加载到独立推理进程。CUDA IPC 可以让同机进程访问设备内存，不能消除这些工作。

[HybridFlow `5 图 7](https://arxiv.org/pdf/2409.19256#page=8) 给出一个四卡例子。3D-HybridEngine 在同一组卡上顺序执行 actor 训练与生成，复用已有分片来减少冗余。

- 训练用 `PP=1, TP=2, DP=2`，两个数据并行副本各由两张卡分担权重。
- 生成用 `PP=1, TP=1`，每个训练副本内的两张卡通过 AllGather 补齐分片，得到两个可独立处理 prompt 的生成副本，共四个。切回训练时各卡保留原来负责的分片。

这里的通信范围取决于并行组映射。若组内设备跨机，收集分片仍可能走网络。论文中的分片复用也不能推广到所有共置实现。

## verl v0.10.0 的三种时序

[`trainer.v1.trainer_mode`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/config/ppo_trainer.yaml#L276-L310) 默认是 `sync`。从 [WorkerGroup 创建](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L324-L339) 能查出哪些角色同属一个资源池。还要跟到副本和训练循环，才能看出谁在用卡。

| 模式 | 取到一批后 | 步末 |
|---|---|---|
| [`sync`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_sync.py#L31-L44) | 让共置副本休眠，再进入训练 | 调用 `update_weights` |
| [`colocate_async`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_colocate_async.py#L30-L50) | 可提前投放请求。取够后中止未完成请求、暂停生成并让副本休眠 | 更新权重，再恢复生成 |
| [`separate_async`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L56-L78) | 独立 rollout 池可在训练期间继续生成 | 向[独立副本更新权重](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L399-L407)，后端须支持分池 |

`colocate_async` 的异步体现在请求调度上。同卡训练与生成是否同时计算，要看 GPU 时间线。分池也可以等整批完成和同步结束再继续。

`separate_async` 默认只用独立生成池。若开启 `trainer.v1.separate_async.hybrid_rollout.enable_switch`，可让训练卡临时参与生成，收回时[撤出路由、终止请求并休眠](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L425-L442)。[配置检查](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L82-L110) 中 `actor_rollout_ref.hybrid_engine=false` 会禁用该切换，开启切换也与该版 rollout 的 PD 分离冲突。

### 每步发布仍可能用到旧样本

假定副本用版本 7 完成生成，样本排队到训练版本 10 才被取走。即使中间每个版本都成功发布，训练时它仍落后 3 版。同步间隔只能描述发布频率，限制样本年龄还要靠准入、等待或淘汰策略。

排查时把同一 uid 的[投放步、生成起止版本](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L218-L223)和训练消费步对齐。verl 的[采样跨度](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/replay_buffer.py#L524-L559)按投放步计算，含首尾两步。另查[权重更新等待条件](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L655-L669)，部分后端发布后即可返回，副本完成安装可能更晚。详见 [[V1 async trainer]]。

## 三笔账决定是否拆池

**1. 每张卡的显存峰值。** 对每张卡分别估算生成、训练、切换三个阶段，同一时刻只计一次共享内存。

$$
M_{\mathrm{peak},g}=\max_t\left(M_{\mathrm{resident},g}(t)+M_{\mathrm{active},g}(t)+M_{\mathrm{temporary},g}(t)\right)
$$

例如常驻分片和状态 36 GiB，生成额外 28 GiB，训练额外 34 GiB，两阶段互斥时峰值暂估 70 GiB。若切换时生成侧 28 GiB 尚未释放，又申请了 18 GiB 的权重接收缓冲，峰值升到 **82 GiB**。只看生成和训练稳态会漏掉这次 OOM。

**2. 传输下限。** 70B 参数按 BF16 全量传输约 $70\times10^9\times2=140$ GB。假设这 140 GB 都要穿过一条单向 400 Gbit/s 的瓶颈链路，理论上限是 50 GB/s，单次至少 **2.8 秒**。有效载荷带宽若为 40 GB/s，纯传输就要 3.5 秒。多网卡并行、分片复用或只传适配器时，按每条路径实际字节数重新算。端到端还要计入未被掩盖的打包、等待和加载时间，见 [[trainer与rollout引擎组合]]。

**3. 每批耗时和卡时成本。** 设每批有效样本量相同，两种方案的生成都需 8 秒，训练都需 6 秒。忽略流水线填充和排空，额外时间只算未被重叠的部分。

| 假设 | 稳态每批时间 | 每批占用 |
|---|---:|---:|
| 8 卡共置串行，切换与传权共 1 秒 | $8+6+1=15$ 秒 | 120 GPU·秒 |
| 8 卡训练加 8 卡生成，充分重叠，另需 3 秒同步 | $\max(8,6)+3=11$ 秒 | 176 GPU·秒 |

分池在这个例子中每批快 4 秒，却多占 56 GPU·秒。实际选型要固定模型、长度分布、有效样本口径和质量目标，同时报告有效 token/s、每百万有效 token 的 GPU 小时、传权耗时和样本版本差分布。以上均为算例，未做硬件实测。

相关笔记见 [[verl V1 Worker与执行引擎]]、[[synchronous与asynchronous rollout]]、[[weight sync mechanism]]。
