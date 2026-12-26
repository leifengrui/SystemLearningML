# verl V1 Worker与执行引擎

> **所属章节** [[整体目录#81. trainer + rollout|trainer与rollout]]
> **所属模块** [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **范围** verl v0.10.0（`769b3e6`），按默认 AgentLoopManagerTQ、`sync`、单轮生成和 FSDP 路径静态追踪。未启动 Ray 或 GPU 作业。

沿 [[verl V1架构与训练流程]] 追到 `self.actor_rollout_wg.update_actor(batch)` 时，先分清四个对象。**Trainer 决定何时更新，WorkerGroup 把任务分到各 rank，Worker 在本进程组织训练，Engine 执行模型计算与优化。** 生成请求则交给 rollout server。

## 1. 角色、进程和引擎怎么对应

| 对象 | 持有什么、负责什么 |
|---|---|
| [TaskRunnerV1](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/main_ppo.py#L114-L171) | 本身是 Ray actor。在其进程内初始化 TransferQueue、按 `trainer.v1.trainer_mode` 实例化 Trainer，再把 LLM 客户端、奖励计算句柄等交给 AgentLoopManager |
| [RayWorkerGroup](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/ray/base.py#L739-L772) | 持有一组远端 worker 的句柄。`spawn` 可在同一批句柄上按角色前缀绑定方法，所以两个逻辑组可能指向同一批进程 |
| [ActorRolloutRefWorker](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L492-L516) | 依据角色组合创建 `self.actor`、`self.ref` 或 `self.rollout`。这里的 actor 指待训练策略，Ray actor 泛指有状态的远程对象 |
| [TrainingWorker](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L174-L190) | 持有训练引擎。`EngineRegistry.new` 按模型类型与训练策略选择实现，并登记数据并行编号和哪些 rank 返回结果 |
| [LLMServerManager](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/llm_server.py#L485-L515) | 初始化一组生成副本并登记服务入口。一个副本可跨多卡，生成服务数量不能用训练 DP 数推算 |
| [AgentLoopWorkerTQ](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L105-L155) | 按 prompt 启动多个 session，编排生成、工具调用和后处理。模型解码交给 LLM 客户端选择的服务 |

### 哪些角色可以省掉

- **Ref**。`algorithm.use_kl_in_reward` 或 `actor_rollout_ref.actor.use_kl_loss` 开启时才需要参考策略。在 `ref_in_actor` 的 LoRA 路径中，[关闭 adapter 再计算参考概率](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L1846-L1861)。`old_log_probs` 是 PPO 更新用的旧策略概率，另有[重算与复用 rollout 概率两条路径](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L1785-L1810)。
- **Critic**。显式 `critic.enable` 优先，否则 GAE 默认开启。普通 GRPO 可省去价值模型。**Teacher** 按蒸馏配置启用。**奖励模型**可选，规则打分也能提供训练奖励。见[角色判定](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/utils.py#L75-L107)和[奖励与教师初始化](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L362-L384)。

### “共置”具体指什么

[同一资源池的角色](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L327-L360)可由 [WorkerDict](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/ray/base.py#L1009-L1050) 在每个 rank 的 Ray 进程内组合，例如策略与价值模型各有对象和优化器。推理副本还有另一层部署关系。[`init_hybrid`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/replica.py#L147-L183) 复用训练 worker 的句柄切片并启动服务，`init_colocated` 可以共享 placement group 而另起进程。仅凭“共置”不能判断所有组件共用一个 PID，也不能推出训推一定同时执行。

[`separate_async`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L82-L102) 有独立推理资源。只有启用混合切换时才另外在训练卡上创建生成副本，`hybrid_engine=False` 会禁用切换。此时训练组即便仍叫 `actor_rollout_wg`，实际角色也可能是 [`Role.Actor`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L876-L896)。

## 2. 生成结果怎么到训练端

1. **派发**。[Manager 按 worker 切 prompt](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L248-L262)，`ray.get` 等各 worker 的派发函数返回。worker 已为每个 prompt 建立后台任务，返回时生成可能尚未结束。
2. **请求生成**。每个 prompt 通常按 `rollout.n` 启动 session。[单轮 AgentLoop](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/experimental/agent_loop/single_turn_agent_loop.py#L38-L86) 调用 [LLMServerClient.generate](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/llm_server.py#L99-L168)，客户端申请服务句柄，调用 `server.generate.remote` 取回 `TokenOutput`，最后释放请求占用。
3. **写样本**。[后处理](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L182-L232) 以 `{uid}_{session_id}_{index}` 为键将输出写入 TransferQueue。`index` 区分同一 session 内的多个输出。这里把 `response_mask` 赋给 `loss_mask`，并写入长度、生成版本等标签。所有兄弟 session 结束后才将 prompt 标为 `finished` 或 `failure`。
4. **取批**。[ReplayBuffer](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/replay_buffer.py#L386-L409) 按 prompt 选组，再取这些组对应的输出键和标签，返回 `KVBatchMeta`。[Trainer._step_once](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L630-L680) 按需补奖励，平衡批次，准备旧策略概率、可选的参考概率和值估计，再算优势。若使用 critic 则先更新它，达到 `critic_warmup` 门槛后才更新 actor。

## 3. 追一次 update_actor 的调用和返回

| 位置 | 输入与实际动作 |
|---|---|
| [PPOTrainer._update_actor](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L1980-L2023) | 向 `KVBatchMeta.extra_info` 写入全局 mini-batch 大小、epochs、温度等，再调用 `actor_rollout_wg.update_actor(batch)` |
| [注册与分派](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/base/decorator.py#L269-L318) | 按 `actor` mesh 的 DP 大小切分。`BatchData.chunk` [先把 KVBatchMeta 转成 BatchMeta](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/protocol.py#L1237-L1250)。[相同 DP 编号的模型并行 rank](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/base/decorator.py#L188-L228) 拿到同一份元数据分片 |
| [Worker 入口的 tqbridge](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/utils/transferqueue_utils.py#L379-L419) | `@register` [自动插入桥接层](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/base/decorator.py#L519-L535)。它从 TQ [读取张量，再将 extra_info 各项写入 TensorDict](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/utils/transferqueue_utils.py#L160-L181)，所以 Trainer 传的是元数据，远端方法声明的输入却是 `TensorDict` |
| [ActorRolloutRefWorker.update_actor](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L785-L792) | 在该进程内调用 `self.actor.train_mini_batch(data)`。`self.actor` 是已经[绑定损失函数的 TrainingWorker](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L687-L708)，这里没有再发起一次跨组 RPC |
| [TrainingWorker](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L293-L379) | 全局 mini-batch 大小除以训练 DP 数，按 epochs 迭代，每个 mini-batch 调一次 [`self.engine.train_batch`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L404-L425)。最后一个 mini-batch 才设置学习率调度标记 |
| [BaseEngine.train_batch](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/base.py#L113-L132) | 清梯度，前反向，尝试一次优化器更新。[FSDP](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/fsdp/transformer_impl.py#L685-L738) 在切 micro-batch 前对 `loss_mask.sum()` 做 DP 求和。有效损失 token 数与含 prompt 的输入长度统计用途不同 |

**返回方向**。有输出的模型并行 rank 将多次训练指标放进无样本批维的 CPU TensorDict，其他 rank 可返回 `None`。这次结果只有 metrics，不增加逐条训练样本字段。[WorkerGroup](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/single_controller/ray/base.py#L51-L62) 等待并收集结果。Trainer 将指标加上 `actor/` 前缀，把 MFU 改记到 `perf/mfu/actor`，归约后写进传入的 `metrics`，而 `_update_actor` 自身返回原批次元数据。

## 4. 一次调用会更新几次

假设 `sync`、无填充、无额外输出，每条 prompt 生成 4 条回答。一次取 32 条 prompt 得 128 行。若 `ppo_mini_batch_size=8`，则全局每次取 $8\times4=32$ 行。训练 DP 为 4，每个 DP rank 分到 32 行，每个局部 mini-batch 取 8 行。

- 一轮遍历做 $32/8=4$ 次优化器更新尝试，`ppo_epochs=2` 时合计 8 次。若每卡固定 micro-batch 为 2 行，每次更新前需处理 $8/2=4$ 份。非有限梯度可能造成跳步。
- 在上述 Worker 路径中，学习率调度只在最后一次迭代触发。[同步模式](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_sync.py#L24-L44) 采样结束后让生成副本休眠，在 [`on_step_end`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L519-L529) 再发布权重。看到 8 次优化器调用不能推断已同步 8 次。
- 对异步模式，再查 [`parameter_sync_step`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L595-L625)。一个外层 step 可以触发多次 `_step_once`。若每个 session 有多个输出，先核对实际输出行数与 padding，再计算 mini-batch 数。

排查停顿时，先比对同一 uid 的 session 是否全结束，再看各 rank 是否收到同一 DP 分片和预期 micro-batch 数。若训练指标已返回而生成版本未变，转查 [[RL权重同步]] 的发布路径。

---
相关: [[verl V1架构与训练流程]]、[[V1 async trainer]]、[[trainer与rollout引擎组合]]、[[RL角色拓扑]]、[[token-level与sequence-level objective]]
