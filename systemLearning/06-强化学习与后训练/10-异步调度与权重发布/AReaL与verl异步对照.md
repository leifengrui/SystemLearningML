# AReaL与verl异步对照

> **所属章节**: [[整体目录#6.10 异步调度与权重发布|异步调度与权重发布]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

同样把阈值设为 2，AReaL 会给生成端多留两批的提交空间，verl V1 的 `drop` 会淘汰跨度超过两个全局步的已结束组。**一个限制累计派出的任务量，一个检查具体 prompt 的年龄。两个数字不能直接互换。**

以下追踪 AReaL `10cecc02` 的 `RLTrainer` 和 verl `v0.10.0` 的 `separate_async` 内置采样器。先假设一个 prompt 对应一个任务组，每组四条完整回答，无过滤、失败或补齐。

## AReaL 怎样决定能否再发一个任务

[GSM8K 配置](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/examples/math/gsm8k_grpo.yaml#L21-L48) 采用 SGLang 采样、FSDP 训练，`rollout.consumer_batch_size` 引用 [训练 batch 大小 256](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/examples/math/gsm8k_grpo.yaml#L132-L136)。[训练器](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1014-L1039) 将 `gconfig.n_samples=4` 作为 `group_size` 传给 `prepare_batch`。一批 256 组可得到 1,024 条回答，调度器按组记账。

1. **入队与派发。** [执行器](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/workflow_executor.py#L430-L435) 检查未暂停、输入队列未满且 `get_capacity() > 0`。任务可以已入队但尚未占用运行名额。
2. **收结果。** [固定批模式](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/workflow_executor.py#L840-L897) 等够接受的任务，拒绝后继续收。`dynamic_bs` 开启时，拒绝也计入尝试次数，返回的有效组可能更少。
3. **训练与换权重。** 独立资源上的在途任务有机会与 PPO 更新重叠。[共置或卸载分支](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1046-L1059) 可能先暂停推理、释放显存。训练器在[更新权重前暂停 rollout](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1292-L1309)，调用 `actor.update_weights` 后才[设置各端版本](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L708-L719)为 `global_step + 1`，[非末步恢复](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1432-L1440)。

令 `C` 为并发上限，`B` 为消费批大小，`s` 为 `max_head_offpolicyness`，`v` 为当前版本，`a` 为累计接受数，`r` 为在途数。[容量与计数回调](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/staleness_manager.py#L79-L166) 可简化为下面的正整数配置算例。

```python
def capacity(a, r, v, C=6, B=4, s=1):
    return min(C - r, (s + v + 1) * B - a - r)

assert capacity(6, 2, 0) == 0   # 可并发 4 个，但版本配额已用完
assert capacity(7, 1, 0) == 0   # 一个被接受，a+r 不变
assert capacity(6, 1, 0) == 1   # 从原状态改为拒绝一个
assert capacity(6, 2, 1) == 4   # 从原状态发布新版本
```

训练取走四组不会把 `a` 减四。回到 GSM8K，`v=0, s=2` 时 `a+r` 上限为 768，`r` 仍受 `max_concurrent_rollouts=256` 限制。单个慢任务可能跨版本，若要逐 token 处理，另查 [`mask_stale_tokens` 如何传入 PPO](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1227-L1233)。

### AReaL 的 v1 与 v2 怎么辨认

[`actor._version` 与 `rollout._version` 必须相同](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L2322-L2329)。两条路径都用 `StalenessManager`，切换时要复查[权重传输分支](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L534-L607)。

| 路径 | 调度入口 | 权重更新 |
|---|---|---|
| v1 | [RolloutController](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/controller/rollout_controller.py#L393-L415) 创建 BatchTaskDispatcher | 按 `actor.weight_update_mode` 分支，示例[使用 xccl](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/examples/math/gsm8k_grpo.yaml#L80-L88) |
| v2 | [推理服务控制器](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/v2/inference_service/controller/controller.py#L285-L304) 创建 WorkflowExecutor | 这里按 `use_lora` 选路，LoRA 走磁盘，其他走 AWEX |

## verl V1 怎样决定能否取走一组

[默认模式是 sync](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/config/ppo_trainer.yaml#L276-L310)。切到 `trainer.v1.trainer_mode=separate_async`，需要独立 rollout 资源以及[兼容的权重后端](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L56-L78)。以 `data.train_batch_size=256`、`actor_rollout_ref.actor.ppo_mini_batch_size=64`、`trainer.v1.separate_async.parameter_sync_step=4` 为例。

1. **先投再取。** [预热](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L244-L249) 默认额外投一批。[每步开始](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L1665-L1678) 再投 256 个 prompt。独立推理池可继续处理未完成请求，训练侧[分四次各取 64 组执行 PPO](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L595-L642)。若 `rollout.n=4`，每次对应 256 条回答。
2. **按组判断。** [Agent Loop](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L105-L148) 管理该 prompt 的多个 session。ReplayBuffer 从 [TransferQueue 的 prompt 标签](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/replay_buffer.py#L211-L230) 读出投放步，按 `span = 当前全局步 - 投放步 + 1` 判定。回答另有[生成起止版本字段](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/agent_loop_tq.py#L218-L223)，可用来查一次生成是否跨权重更新。
3. **步末同步。** 四次局部更新共用一个全局步。[步末调用](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L399-L407) `update_weights(global_steps)`。检查[后端返回条件](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L655-L669)，支持提前发布时等到 `published` 即可返回，其他分支等到 `committed`。记录发布耗时与副本实际生效时间时要分开。

[`trainer.v1.sampler` 默认阈值 8、策略 drop](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/config/ppo_trainer.yaml#L330-L349)。改为阈值 2，跟踪第 7 步投放的一组，假设其他组已经够训练。

| 当前步 | 跨度 | `drop`，该组已结束 | `wait`，该组仍 pending 或 running |
|---|---:|---|---|
| 7 | 1 | 年龄合格 | 该组不阻塞取批 |
| 8 | 2 | 年龄合格 | 阻塞取批 |
| 9 | 3 | 淘汰并请求补组 | 正常情况下上一步已被它挡住 |

[边界判断](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/replay_buffer.py#L524-L559) 中 `drop` 用 `>`，`wait` 用 `>=`。阈值为 `null` 会关闭这两项检查，[失败或过滤造成的淘汰和补组](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/replay_buffer.py#L575-L591)仍可发生。

## 训练停住时先看哪里

- **AReaL 有排队任务但不发。** 同时记录 `v, accepted, running`，分开算并发余量和版本余量。后者为零时，先查换权重和版本发布进度，扩大并发无法解锁。
- **verl 已有足够完成组却不取。** 先数过滤后可采样的 prompt，再找 `wait` 下最老的在途 uid。若只在换权重时卡住，沿 [[trainer与rollout引擎组合]] 检查通信和提交阶段。
- **要证明训练与生成重叠。** 对齐同一时间轴的生成请求、训练 GPU kernel 和权重切换区间。本文据源码说明调度条件，未实测硬件吞吐。完整流程见 [[V1 async trainer]] 与 [[synchronous与asynchronous rollout]]。
