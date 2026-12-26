# verl V1架构与训练流程

> **所属章节** [[整体目录#81. trainer + rollout|trainer 与 rollout]]
> **所属模块** [[整体目录#十七、RL 训推一体框架|17-RL 训推一体框架]]
> **基准** [verl v0.10.0 发布页](https://github.com/verl-project/verl/releases/tag/v0.10.0)，Git 标签指向 `769b3e6`。该标签的 [版本文件](https://github.com/verl-project/verl/blob/v0.10.0/verl/version/version) 仍写 `0.10.0.dev`。下文按标签读源码，最后一节单列主分支变化。

**Trainer 决定何时拿哪批数据、调用哪些角色和发布哪版权重。Worker 在分布式进程里执行任务。** 先跟一条 prompt 看它在哪生成、在哪等、在哪参与更新，再看第二批能否提前开始。

## 1. 谁调用谁

```mermaid
flowchart TD
    D["main_ppo.main / run_ppo"] -->|Ray RPC| R["TaskRunnerV1.run"]
    R --> T["PPOTrainer 子类"]
    T -->|提交 prompt| A["AgentLoopManagerTQ"]
    A --> W["AgentLoopWorkerTQ"]
    W -->|请求生成| S["rollout server"]
    S -->|输出 token| W
    W -->|写轨迹和组状态| Q[("TransferQueue")]
    T -->|按组取样| B["ReplayBuffer"]
    B -->|查就绪状态| Q
    T -->|分派批次元数据| G["RayWorkerGroup"]
    G --> E["Worker → 训练 Engine"]
    E <-->|读写所需字段| Q
    T <-->|优势等计算| Q
    E -->|导出参数| C["CheckpointEngineManager 协调发布"]
    C -->|更新权重| S
```

图中是调用与数据依赖。一个方框不一定占一个进程或一张卡。Ray actor 是有状态的远程对象，RL actor 是被优化的策略。一个策略可以由一组 Ray actor 协同训练。

- [main_ppo.py](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py#L114-L203) 校验配置，`run_ppo` 启动远端 `TaskRunnerV1`。`run` 按 `trainer.v1.trainer_mode` 选择子类，启用并初始化 TQ，执行 `trainer.init()`，创建 AgentLoopManager，再进入 `fit`。结束时关闭资源。[配置](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/ppo_trainer.yaml#L270-L293) 中 `use_v1` 仅为兼容项，这个入口固定走 V1。
- [初始化](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L229-L247) 准备训练 worker、推理副本、权重同步和奖励组件。可选的 reference 计算参考策略概率，critic 估值，teacher 提供蒸馏信号。具体进程与张量边界见 [[verl V1 Worker与执行引擎]]。
- [角色开关](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/utils.py#L75-L107) 中，使用 reward KL 或 actor KL loss 会需要 reference。`critic.enable` 显式配置优先，否则 GAE 默认启用 critic。规则奖励可省去神经奖励模型。先用 GRPO、规则奖励、关闭两种 KL 的例子读主链，再加 PPO 的价值网络。

## 2. 一条 prompt 怎样变成一次更新

假设单轮生成，`rollout.n=4`。题目 U 生成四个回答，正确性分别为 1、0、1、0。

1. **发出任务**。[提交端](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1637-L1678) 登记 UID 和提交步。[Manager](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L248-L262) 调用 `ray.get` 等 worker 的派发方法返回。[Worker](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L89-L154) 创建后台协程，随后为 U 并发启动四个 session。此时派发返回，回答可以尚未生成。
2. **等待可训练数据**。回答写入 TQ，同组 session 都结束后才发布组终态。U 若全部成功且满足过滤、版本条件，计作一个可采组。若训练还需要 15 组，单独完成 U 仍不能开始这一批。详见 [[verl V1样本队列与版本追踪]]。
3. **组织训练字段**。读 [_step_once](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L630-L680)。按需补算共置奖励，做 DP 负载均衡，准备 `old_log_probs`，按需计算 `ref_log_prob` 和 `values`。Trainer 取回必要字段计算优势与回报并写回。示例减去组均值 0.5 后为 $[0.5,-0.5,0.5,-0.5]$，标准化和 mask 另算。
4. **更新参数**。按需先更新 critic，达到 `critic_warmup` 条件后才更新 actor。[更新入口](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1980-L2024) 给 worker group 传递 mini-batch 大小、epoch 等信息。worker 组织本地前反向，返回训练指标。训练参数此时可能已变，推理副本要到发布后才拿到新权重。
5. **结束外层 step**。[_fit](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L504-L564) 在需要时先存恢复用 checkpoint，再通过 `on_step_end` 发布权重，按配置验证、统计和导出，最后清理该批已经消费的 key。存盘频率与权重发布频率可以不同。

## 3. 看一个 step 里到底发生多少次更新

设 `train_batch_size=64`、`ppo_mini_batch_size=16`、`rollout.n=4`、`ppo_epochs=1`，每个 UID 恰有 4 条成功轨迹，无补行、过滤、跳步或 critic 预热。总计 256 条轨迹，每个优化窗口 64 条。

| 模式 | Trainer 从队列取样 | Worker 侧 actor 优化 | 稳态发布 |
|---|---|---|---|
| `sync` | 一次取 64 组 | 一批切成 4 个窗口 | 步末 1 次 |
| `colocate_async` | 一次取 64 组，未完成的其他任务可暂停后续跑 | 同上 | 步末 1 次并恢复生成 |
| `separate_async`，`parameter_sync_step=4` | 4 次各取 16 组 | 每次 1 个窗口 | 第 4 次结束后发布 1 次 |

若 DP=8，每个窗口每个副本 8 行，静态 micro-batch=2，则每个副本每窗做 4 次前反向。**这一个外层 step 内，每副本 16 次前反向，actor 优化 4 次，发布 1 次。** 只改 `ppo_epochs` 到 2，优化尝试变成 8 次，发布仍为 1 次。分离模式还有独立推理资源与同步后端要求，见 [构造检查](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L56-L78) 和 [控制器取样循环](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L595-L628)。

## 4. “异步”要沿三处等待点判断

| 观察到的现象 | 还要看什么 |
|---|---|
| 请求通过协程并发发出 | `ReplayBuffer.sample` 在等多少个可用 UID，是否还在等过期组或自定义数据源 |
| 训练已开始，仍有未完成的请求 | 同卡推理副本是否睡眠，独立池是否仍在产生 token。暂停后续跑与同时计算是两种时序 |
| rollout 仍持有旧权重 | 查 prompt 提交步、生成用的实际版本范围、当前训练锚点和最后一次成功发布。不能只比较 optimizer 步号 |

分离模式同一发布周期中可能多次更新。选择重算 old logprob 且触发次数大于 1 时，[实现](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L202-L230) 会保存周期开始时的 actor 快照，后续触发临时恢复它计算 old logprob，再恢复正在训练的权重。bypass 路径复用 rollout logprob。参考模型的 logprob 另有用途，见 [[rollout train reference logprob一致性]]。

## 5. 版本变化与排障

- **切批实现在变**。本标签按 `ppo_mini_batch_size × rollout.n` 传递轨迹窗口。主分支 `8fcf000b` 增加 `fixed_trajectory` 和 `fixed_sample` 的区分，变长组示例见 [[扩展阅读  verl中的batch]]。不要把主分支配置复制进发布版。
- **loss 出现 NaN**。先看整个更新窗口的有效 token 数。对全零 mask 直接调用 [v0.10.0 的 agg_loss](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/core_algos.py#L1170-L1176)，`token-mean` 分支会出现 0/0。主分支加入分母下限。该差异已在 CPU 函数级复核，未证明完整训练一定能走到空窗口。
- **训练卡空闲**。把 `gen`、`old_log_prob`、`update_actor`、`update_weights` 拆开。若 `gen` 长，先查可采组与等待条件。若 `update_weights` 长，再追参数导出、跨卡传输和推理端载入。控制器计时还需结合设备时间线核实。

---

相关: [[V1 async trainer]] · [[RL角色拓扑]] · [[TransferQueue源码导读]] · [[RL权重同步]] · [[AReaL与verl异步对照]]
