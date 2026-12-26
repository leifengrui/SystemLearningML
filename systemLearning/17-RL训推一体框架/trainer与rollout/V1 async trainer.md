# V1 async trainer

> **所属章节**: [[整体目录#81. trainer + rollout|trainer与rollout]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名** verl V1 异步 PPO / colocate_async / separate_async / partial rollout

## 1. 同一批卡能否边生成边训练

按 [verl v0.10.0](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py#L147-L162) 的 `main_ppo` 读。它用 `trainer.v1.trainer_mode` 选择控制器。默认 `sync`，即使推理服务的 `actor_rollout_ref.rollout.mode` 是 `async`，训练控制器仍可以是同步的。

| 模式 | 第一次何时能训练 | 更新 actor 时谁能继续生成 |
|---|---|---|
| [sync](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_sync.py#L24-L44) | 收齐整批可训练题组，休眠同卡 rollout 副本 | 同卡副本不能。启用同步动态采样时还有排空在途请求的步骤 |
| [colocate_async](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_colocate_async.py#L19-L50) | 预投额外题组，够整批就取。中断剩余请求、暂停并休眠同卡副本 | 同卡副本不能。收益来自可跨步续跑长尾，先训练已完成的组 |
| [separate_async](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L55-L119) | 常规路径够一个 mini-batch 就能取。自定义数据源、借卡回收和陈旧度控制可增加等待 | 独立 rollout 池可继续生成。训练卡默认不建推理副本，启用借卡后同一批卡仍分时使用 |

## 2. 沿一个 global step 看时间线

### 2.1 一次取多少

令 $B$ 为 `data.train_batch_size`，$M$ 为 `actor_rollout_ref.actor.ppo_mini_batch_size`，均按 prompt 组计，$n$ 为每题生成的回答数。以 $B=64,M=16,n=4$、每轮一个 PPO epoch、没有失败或填充为例。

- 前两种模式由 controller 一次取 64 组，actor 侧每个 mini-batch 处理 $16\times4=64$ 条回答，共四批。
- 分离模式要求 $B=K M$，其中 $K$ 为 `parameter_sync_step`。controller 做 $K=4$ 次触发，每次取 16 组。四次共 $64\times4=256$ 条回答，只在全局步末发起一次权重更新。

[触发循环](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L595-L642) · [actor 侧换算](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1980-L1985)。触发次数、optimizer 步数、梯度累积次数、发布次数应分别统计。

### 2.2 哪些时间可以重叠

```text
时间向右，示意常规内置数据源，横向长度不代表耗时

sync 同卡       生成并等齐 64 组 → sleep → 整批处理与更新 → 同步权重
colocate 同卡   预投后先取 64 组 → 中断其余并 sleep → 更新 → 同步 → 续跑

separate 独立池  生成组 1…16 ─── 继续生成后续组 ───────── 继续生成 ── 权重切换
separate 训练池  等 16 组 ───── 更新 1 → 等缺口 → 更新 2 → 更新 3 → 更新 4 → 发布
```

在 [`_step_once`](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L630-L680) 内，控制器依次调用取组、可选同卡打分、均衡、old logprob、可选 reference 与 critic 前向、优势计算、可选 critic 更新和 actor 更新。各 worker 内部可并行，独立池也能生成下一批。TransferQueue 提供字段传输，并不能证明所有阶段已并行调度。见 [[verl V1 Worker与执行引擎]]。

### 2.3 明明有 16 组，为什么还在等

- **自定义数据源**。[`prepare_step`](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1665-L1679) 先投一批。异步且 `data.custom_dataloader` 非空时，先等够全部 $B$ 组，避免源提前耗尽时只做半个更新周期。
- **训练卡借给生成**。仅当启用 `separate_async.hybrid_rollout.enable_switch` 并处于 rollout 状态时，回收门槛是 $\min(B,\max(M,\mathrm{round}(rB)))$。初始 $r=0.4$，上例要有 26 组。达到门槛后摘除副本、中断请求并释放显存，后续每次仍取 16 组。[回收条件](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L260-L317) · [切换动作](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L425-L442)。
- **取样条件**。看有效完整组数，过滤组和失败组需要补采。`wait` 策略还可因过旧的在途请求阻塞，见下节。

步末是否再次借卡取决于下一步的组数缺口、是否最后一步、预计节省的等待时间和切换成本。估计不足时也可能先借卡。[决策与计时](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L348-L415)。`hybrid_engine=False` 会覆盖借卡开关，当前实现也拒绝借卡与 rollout PD 分离同时开启。

### 2.4 partial rollout

[异步客户端](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/llm_server.py#L282-L368) 收到中断后保留已有 token 和对应的可用 logprob，扣掉已生成长度，把前缀带回负载均衡器重试。恢复生成可能需要重新 prefill，也可能换了权重。半条回答保留在生成路径上，训练端仍按组取终态数据。

## 3. 三个时钟要分开

1. **题组提交步 $p$**。提交时把 [`global_steps` 写入 prompt 元数据](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1637-L1653)。训练步 $g$ 取样时，内置异步 sampler 用 $g-p+1$ 计算跨度。阈值 $H=8$ 时，`drop` 在终态组跨度 **大于** 8 时整组逐出并补采。`wait` 对 pending 或 running 组在跨度 **达到** 8 时就阻止取样。`null` 禁用这两种陈旧度控制。[比较符与补采](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L517-L591)。
2. **轨迹实际生成版本**。设记录的起止版本为 $a,b$，轨迹跨度为 $b-a+1$，最新段与最旧段的滞后分别为 $(g-1)-b$、$(g-1)-a$。跨度包含可能跳过的版本。例 $g=10,p=3,a=4,b=8$，题组跨度为 8，轨迹跨度为 5，两端滞后为 1 和 5。不要拿日志中的 5 判断该组是否触发 `drop`。[实际指标公式](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L2127-L2152) · [[verl V1样本队列与版本追踪]]。
3. **训练策略与发布**。分离模式重算 old logprob 时，四次触发共用步初的 $\pi_\text{old}$。首次保存快照，之后先保存当前权重，恢复步初权重计算，再恢复当前权重。$K>1$ 时总计 $K$ 次保存、$2(K-1)$ 次恢复。$K=1$ 直接跳过快照。`algorithm.rollout_correction.bypass_mode=True` 改用 rollout logprob。[实现](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L202-L229) · [[Decoupled PPO]]。

[权重同步管理器](https://github.com/verl-project/verl/blob/v0.10.0/verl/checkpoint_engine/base.py#L627-L669) 先等上一票提交完成。耦合后端等本次 commit，支持 `support_publish_weights` 的后端可在 publish 后返回，让副本更新在后台完成。[验证前和训练结束时](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_separate_async.py#L242-L259) 要等待权重真正生效。确认并行度时同时观察生成、更新、publish、commit 四类时间戳。

## 4. 启动前核对默认值

[生成配置](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/_generated_ppo_trainer.yaml#L987-L1010) 和 [模式配置](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/ppo_trainer.yaml#L270-L349) 给出以下默认值。实际作业需要对照展开后的配置和运行时覆盖。

| 设置 | 默认与运行时含义 |
|---|---|
| `train_batch_size / ppo_mini_batch_size / rollout.n` | 1024 / 256 / 1，前两项是组数 |
| `data.gen_batch_size` | YAML 为 null。[标准数据加载器](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/dataset/dataloader.py#L50-L64) 在异步、动态过滤或同步失败补采时强制单题读取。它控制读取粒度，controller 仍可拼成整批提交 |
| 两种异步的 `num_warmup_batches` | 各为 1。预投生成任务，断点恢复时扣除已有题组，见 [预热实现](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L692-L733) |
| `parameter_sync_step` | 分离模式为 4，另两种模式回退到 1 |
| `hybrid_rollout` | `enable_switch=false`，开关开启后默认自适应调整阈值 |
| `sampler` | `max_off_policy_threshold=8`、`max_off_policy_strategy=drop`、`poll_interval=2.0` 秒 |

分离模式还需给 [rollout](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/rollout/rollout.yaml#L7-L14) 分配正的节点数和每节点 GPU 数，默认节点数为 0。[checkpoint_engine.backend](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/rollout/rollout.yaml#L295-L303) 默认 `naive`，分离模式拒绝它与 `vllm_ipc`。若要使用奖励模型，须启用独立资源池。

## 5. 如何读性能结果

[官方对照实验](https://github.com/verl-project/verl/blob/v0.10.0/docs/advance/v1_async_trainer.md#L276-L292) 使用 Qwen3.5-35B-A3B、Megatron、vLLM、DAPO-Math-17k，固定四个节点，前 150 步耗时分别为 22.79、14.72、14.10 小时。三种模式资源划分和平均回答长度有差异。这里是官方特定实验与源码静态核对，未实跑训练。

复盘时看 `timing_s/gen` 包围的取样与 hook 时间，再拆 `switch_wait`、`switch_to_trainer`、`update_actor`、`update_weights`。若训练卡在补生成，`switch_wait` 不能计作空闲。先验证单步时序，再回到 [[verl V1架构与训练流程]] 看整体角色。

---
相关: [[trainer与rollout引擎组合]] | [[synchronous与asynchronous rollout]] | [[RL权重同步]] | [[asynchronous training]] | [[colocated与disaggregated部署]] | [[importance sampling与off-policy correction]] | [[rollout train reference logprob一致性]] | [[训练推理不一致TIM技术综述]] | [[TIS]] | [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
