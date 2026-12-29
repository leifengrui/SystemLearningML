# RL worker故障恢复

> **所属章节**: [[整体目录#6.15 质量验收与故障恢复|质量验收与故障恢复]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **别名**: RL worker recovery / RL 故障恢复 / RL checkpoint / replay buffer / 断点续训 / RL 容错 / multi-role checkpoint / rollout state recovery / 弹性 RL 训练 / RL training resilience
> **难度**: 高（需懂 [[RL角色拓扑]]、[[colocated与disaggregated部署]]、[[synchronous与asynchronous rollout]]、[[asynchronous training]]、[[distributed checkpoint]]、[[elastic training]]、[[Ray与分布式调度]]、[[rollout worker]]、[[RL权重同步]]、[[多轮Agent rollout与tool calling]]、[[sandbox与轨迹回放]]）



## 1. 一句话定义

RL 训练恢复要让模型、优化器与数据处理进度在故障后重新形成一致状态。需要持久化哪些组件，取决于训练是否异步、是否复用轨迹、环境能否回放及框架的恢复契约。恢复语义分三类：**精确续接**（状态齐备且执行确定）、**允许重采或重复处理**（在途数据丢弃重发、旧数据近似续训）、**外部状态无法恢复**（多轮 env、tool call 副作用），见 §3 开头分类表。

> [!warning] 恢复边界
> 下文关于必须持久化 replay buffer、恢复 seed 即保证复现和框架自动恢复全部 RL 状态的绝对说法需要逐实现核验。RNG 状态、数据顺序、并发与外部环境都可能影响复现；丢弃并重采在途数据也可以是设计选择。

### 故障恢复验证

在可控测试中先固定配置和 checkpoint，再在生成中、数据入队后、优化器更新前后分别注入故障。记录恢复点和每个 trajectory 的 ID、策略版本、消费状态，比较重启前后的模型、优化器、scheduler、RNG、数据位置和已消费样本集合。对多轮环境核对其状态是否能重建或需要重采。分别报告精确续接、允许重采或重复处理的范围，以及不能恢复的外部状态。涉及框架格式与分片限制见 [[Megatron distributed checkpoint]]。

## 2. 为什么需要它（动机与背景）

### 2.1 RL 训练比 SFT 更易故障

在线 RL 在训练之外还要生成轨迹，可能需要校验器、工具环境或跨节点的推理服务。每个环节都可能超时、重试或丢失状态。实际故障率取决于资源规模、作业时长和服务可靠性，无法仅凭算法名判断。

| 场景 | 可能的中断 | 恢复时要额外问什么 |
|---|---|---|
| 静态语料的监督训练 | 训练进程或数据读取失败 | 从哪个数据位置继续，优化器完成了哪一步 |
| 在线采样与训练分池 | 某个生成副本先失败 | 该副本是否持有缺失的最后一条回答，其他题能否先训练 |
| 多轮工具调用 | 服务超时，客户端不知道是否执行成功 | 外部动作能否重试，能否重建当时的观察 |

### 2.2 RL 恢复比 SFT 难：要恢复的不止权重

静态数据集通常允许重读，但精确续训仍需对齐训练状态、数据游标与随机数状态。

RL 的数据是**在线采的**（rollout 实时采 trajectory），故障时要恢复**一整套有状态上下文**：

- **rollout 进度**：采到哪个 prompt、采了几条、哪条 trajectory 采到哪步（多轮）——丢了不知从哪续采；
- **replay buffer**：已采未训 / 已训可复用的 trajectory——丢了要重采（极贵）；
- **optimizer state**：Adam 的 $m,v$ 动量——丢了重启 optimizer 损失收敛性；
- **critic state**（PPO）：value 网络权重 + 其 optimizer——丢了 value 估计重头来；
- **scheduler 队列**：哪些 prompt 待采、哪些 trajectory 待训、batch 怎么组——丢了调度乱；
- **版本与概率记录**。哪些参数实际生成了各段 token，更新分母从哪里来，恢复后能否重建有效样本的版本筛选条件。
- **sandbox/env 状态**（多轮）：trajectory 的 env 状态——丢了 observation 回放断（[[sandbox与轨迹回放]]）。

这些组件**不必都精确恢复**——按恢复契约分三类处理（见 §3 开头分类表）：可序列化的存 ckpt 精确续接；在途 rollout 重采；多轮 env / tool 副作用属外部状态，只能重采该条或降级。故 RL ckpt 通常比 SFT 多存状态，但多存哪些、哪些接受近似，由契约决定（见 §3.1 表）。

### 2.3 trajectory 贵：是否重采取决于恢复契约

多轮轨迹可能包含昂贵的工具调用。先按 [[synchronous与asynchronous rollout]] 的时间线估算重采成本，再决定保存哪些数据。恢复时对齐模型、优化器、数据游标和已消费组 ID。已完成的组须核对策略版本、必要字段与消费状态，在途组须处理重复提交和外部副作用。使用内存队列不保证作业重启后可重放，应实测故障后哪些数据还能读取。

### 2.4 异步训练的容错张力

当生成和训练解耦，若有其他符合版本、字段和组条件的样本，而且故障隔离策略允许，训练可以暂时继续。若失效的是训练集合通信中的一个 rank，或故障导致必要的一列无人生产，缓冲区很快就无法支持推进。[[synchronous与asynchronous rollout]] 与 [[asynchronous training]] 讨论可重叠的工作。能否恢复还取决于失败检测、进程重建和一致的检查点。


## 3. 核心概念详解

恢复不是单一行为，按可恢复程度分三类，各框架/配置落在不同组合：

| 恢复类别 | 适用条件 | 典型表现 |
|---|---|---|
| **精确续接** | 组件状态可序列化且执行确定：model/optimizer/scheduler、RNG、数据进度（dataloader/queue 位置） | 数据顺序与更新序列可复现；单进程 + 确定性 kernel 近似 bitwise，分布式/引擎并发下为语义级一致 |
| **允许重采或重复处理** | 训练契约允许重新采样，或接受经过验证的旧轨迹 | 标记重试与消费状态，量化样本重复、漏训和分布变化 |
| **外部状态无法恢复** | 状态在 ckpt 之外：多轮对话上下文、sandbox env、tool call 副作用 | 该 trajectory 重采，或 graceful 降级（崩步返 ERROR observation 续，见 §8.2） |

### 3.1 RL checkpoint：要存什么

RL ckpt 比 SFT 多存一整套 RL 状态。组件清单与恢复语义（verl 0.10.0.dev 源码为参照，其他实现见 §8.1）：

| 状态 | SFT 存? | RL 存? | 恢复语义 |
|---|---|---|---|
| **actor 权重** $\theta$ | ✓ | ✓ | 精确续接（策略网络） |
| **optimizer state**（$m,v$） | ✓ | ✓ | 精确续接（Adam 动量，丢了收敛性受损） |
| **lr scheduler state** | ✓ | ✓ | 精确续接 |
| **step / global iteration** | ✓ | ✓ | 精确续接 |
| **rng state** | 建议 | 视实现 | verl FSDP/Megatron ckpt 均存（extra_state/rng_state），但只覆盖训练侧，rollout 引擎采样不受其约束（见 §3.4） |
| **ref 权重** $\theta_{ref}$ | ✗ | 可不存 | 冻结权重，可从初始 ckpt 重载（verl 只存 actor/critic） |
| **critic 权重** + optimizer（PPO） | ✗ | ✓ | 精确续接（value 网络） |
| **reward model 权重**（若在线训 RM） | ✗ | 视情况 | RM 更新 |
| **replay buffer / 已采轨迹** | ✗ | 视框架 | on-policy 同步重采；异步/复用式持久化（verl async 存 TransferQueue） |
| **数据进度**（dataloader 位置） | 视契约 | 视契约 | 精确续接要恢复数据位置。verl 存 `data.pt`，epoch 边界有特殊处理 |
| **调度与在途请求** | 视契约 | 视框架 | 记录已提交和已消费的差集。无法恢复生成状态时，按请求身份重发或丢弃 |
| **版本和概率来源**（异步） | 通常不涉及 | 视轨迹复用方式 | 记录采样版本、重算锚点及必要的 logprob，区分版本过滤与概率比 |
| **sandbox/env 状态**（多轮） | ✗ | 常不可恢复 | 外部状态：重采该条或降级（见 §8.2） |

**原则**：RL ckpt = SFT ckpt（model/optimizer/scheduler/RNG/数据进度）+ RL 特有状态（critic/轨迹与调度/版本标记）。ref 可重载、env 常不可恢复——未持久化的组件落入"允许重采"或"外部状态"类，代价是重做该部分，而非必然训练不一致。

### 3.2 SFT ckpt vs RL ckpt 对比

| 维度 | SFT checkpoint | RL checkpoint |
|---|---|---|
| **model** | 训练模型 | 策略及实际参与更新的其他模型，冻结副本可按版本重载 |
| **optimizer** | 随训练参数保存 | 每个独立训练的角色按需保存，规则奖励没有优化器 |
| **数据** | 静态数据集（重读） | 视契约：on-policy 重采；异步/复用式存轨迹（verl async TransferQueue） |
| **进度** | batch offset | 数据进度（dataloader）+ queue + 版本标记 |
| **外部状态** | 无 | sandbox/env（多轮）、verifier 状态 |
| **恢复后** | 续读下一 batch | 按契约：数据进度精确续接、在途 rollout 重采、env 状态降级/重采 |
| **大小** | 70B 参数仅 BF16 权重已约 140 GB，优化器另计 | 按实际保存的各角色分片与轨迹字节计，避免重复计入可重载副本 |
| **故障代价** | 重读数据（便宜） | 重做未 ckpt 的 rollout+train（贵）；持久化已采数据可省已完成部分 |

### 3.3 replay buffer：数据复用与容错

replay buffer 存**已采的 trajectory**（含 prompt、response/多轮 steps、reward、`old_log_prob`、θ 版本号）。在 RL 容错中三重作用：

1. **故障后重放重训**（仅适用于持久化 buffer 的实现）：已完成 trajectory 不重采、直接送 trainer 重训——省 rollout 开销。verl async 模式的 TransferQueue 即此契约：已完成轨迹原样恢复、pending/running prompt 重发并清掉旧的部分轨迹（`verl/trainer/ppo/v1/trainer_base.py` `_reissue_inflight_prompts`），恢复预热按已恢复的 prompt 组去重补齐（`_add_async_warmup_batches`）；
2. **多轮复用**。若算法允许，一批轨迹可用于多个优化轮次。以 [[GRPO]] 为例，复用时要跟踪策略偏离和损失计算口径。
3. **异步数据池**。生成端写入，训练端读取。持久化使故障后重建成为可能，还要让两端对齐哪些数据已经消费。

buffer 的内容（每条 trajectory 记录）：

```python
buffer_entry = {
    "prompt": "...",
    "trajectory": {"steps": [...]},   # 单轮: response; 多轮: 多步 (见 [[多轮Agent rollout与tool calling]])
    "reward": 1.0,
    "old_log_prob": [...],             # 更新锚点的逐 token 对数概率
    "ref_log_prob": [...],             # 若采用 reference KL
    "theta_version": 5,                # 实际采样版本，跨版续跑需逐段记录
    "advantage": 0.3,                  # 组相对优势或价值估计得到的优势
    "response_mask": [...],            # 只保留参与损失的回答位置
}
```

恢复时对齐**消费状态**和模型保存点。若模型回退到更早的版本，单独保留最新的“已消费”标记可能漏掉被回滚的更新。反过来，若只恢复最新模型而使用更旧的消费记录，可能重复训练。组内优势可以按原配置和完整组重算，也可以在验证来源后直接使用保存值。

### 3.4 断点续训：resume + RNG + 队列 + staleness

从 ckpt resume 不是简单读权重续训，要按恢复契约逐项处理：

1. **model/optimizer/scheduler**：读 ckpt 恢复 $\theta$、Adam $m,v$、lr——可精确恢复；
2. **RNG state**：恢复训练侧随机数状态。单进程 + 确定性 kernel 下续训近似 bitwise 复现；rollout 由独立引擎（vLLM/SGLang）并发完成时，RNG 不约束引擎的采样序列与 batching 顺序，续训只是语义级一致（数据分布近似）。verl FSDP/Megatron ckpt 均含 rng（`fsdp_checkpoint_manager.py` extra_state / `megatron_checkpoint_manager.py` `get_rng_state`）；
3. **数据进度**：恢复 dataloader/queue 位置，续采从断点；丢了则样本重复/跳过，靠消费状态去重兜底；
4. **在途 rollout 请求**：未完成的 generation 无法恢复，丢弃重发（verl async resume 重发 pending/running prompt、清除旧部分轨迹）；
5. **版本筛选与概率比**。需要复用旧轨迹时，检查逐段版本和锚点概率是否能对齐，见 §4.3。
6. **sandbox/env 状态**（多轮）：属外部状态，常不可恢复——该条重采或 graceful 降级（[[sandbox与轨迹回放]]）。

未恢复的组件按类别处理：数据进度丢 → 样本重复/跳过（去重控制）；在途请求丢 → 重采；env 状态丢 → 重采该条或降级。只有全部组件精确恢复且执行确定，才是精确续接；否则是允许近似的续训。

### 3.5 弹性：节点故障剔除重启

节点故障（GPU 挂、OOM、网络断）时，弹性训练动态伸缩：

- **torchrun `--rdzv`（rendezvous）**：PyTorch 原生弹性，节点故障后剩余节点重新 rendezvous、重排 world_size、续训。详见 [[elastic training]]。
- **Ray actor 重启**：Ray（[[Ray与分布式调度]]）actor 可配 `max_restarts` 自动重启，但默认 0（不重启）；verl 0.10.0.dev 未设置 max_restarts（源码全库无引用），worker 故障走**作业级重启** + `resume_mode`（auto/resume_path）从最近 ckpt 恢复。OpenRLHF 是否启用待核实。
- **剔除故障节点**：故障节点从集群剔除，剩余节点重排 DP/TP rank 续训（world_size 缩）；
- **新增节点**：训练中加节点（world_size 涨）需重 shard 数据/模型，更复杂，常不支持动态加，只支持动态缩。

弹性与 checkpoint 配合：故障 → 剔除 → 重排 → 从最近 ckpt resume（因重排后部分 worker 状态丢，需 ckpt 兜底）。

### 3.6 staleness 与容错的权衡

| 事件 | 可以继续的前提 | 需要额外处理的状态 |
|---|---|---|
| 某条回答很慢 | 允许其他完整组先被消费 | 最老未完成组的版本、超时和额度 |
| 生成副本失败 | 其他副本可接管，调度器未中止作业 | 失败尝试的结果去重、组内槽位补齐、策略版本 |
| 训练 rank 失败 | 集合通信组已恢复且状态对齐 | 优化器提交点、读过但未训练的行、重分片后的各 rank 批量 |

以 [[AsyncFlow一题多答与训练排障]] 为例，四条回答已经被分配给某个消费者，只成功读回三条。重启时如果把“已领取”当成“已训练”，第 4 条可能永远不会补回。若盲目重发整组，又可能让迟到结果重复写入。对账时分别比较分配索引、实际返回索引、完成训练的索引，以及同一检查点覆盖的更新。按系统约定重新计算在途额度，再放行新请求。

> [!tip] 容错测试要看恢复后的第一批
> 记录第一批的 UID、组内位置、尝试 ID、生成版本、有效掩码和每个 rank 的行数。检查该批是否包含已提交更新的重复样本，是否遗漏了尚未提交的样本，以及额度能否继续释放。旧数据能否再用，取决于 [[importance sampling与off-policy correction]] 中的分布与估计假设。


## 4. 数学原理 / 公式

### 4.1 checkpoint 恢复时间公式

设 ckpt 大小 $D$（bytes）、存储带宽 $B$（bytes/s）、保存频率每 $S$ step 一次。故障在距上次 ckpt $d$ step 处发生（$0 \le d < S$）。

**恢复时间**（从 ckpt 重启 + 重做 $d$ step 的 rollout+train）：

$$
T_{\text{recover}} = \underbrace{\frac{D}{B}}_{\text{读 ckpt}} + \underbrace{d \cdot T_{\text{step}}}_{\text{重做未 ckpt 的 step}}
$$

这里忽略重新排队、进程初始化和通信建组。假设读写有效带宽相同，一次保存的耗时 $T_{\text{save}}=D/B$。每 $S$ 步保存一次，串行时一个周期耗时为 $S T_{\text{step}}+T_{\text{save}}$，因此保存时间在周期中的占比为

$$
\eta_{\text{ckpt}} = \frac{T_{\text{save}}}{S T_{\text{step}}+T_{\text{save}}}.
$$

缩短保存间隔会减少重做量，也会提高保存频率。异步落盘要测量未被计算掩盖的等待与资源争用，并以最后一个已确认落盘的检查点为恢复基准。

### 4.2 replay buffer 的数据复用率

设 buffer 容量 $C$（trajectory 条数）、每 step 采 $N$ 条新 trajectory、每 trajectory 训 $E$ epoch（PPO 风格多 epoch 复用）。数据复用率：

$$
\text{reuse} = \frac{E \cdot N}{N} = E \quad (\text{每条训 } E \text{ 次})
$$

若总容量为 $C$，在恢复点真正完整、允许复用且未提交的轨迹只有 $U\le C$ 条，每批要求 $N$ 条，最多可凑出 $\lfloor U/N\rfloor$ 批。假设这些轨迹可以组成合法批次，且原本每批都要串行重采，免去的采样时间为

$$
T_{\text{saved}} = \lfloor U/N \rfloor \cdot T_{\text{rollout}}.
$$

多次训练同一条轨迹可摊薄采样成本，但不能把复用次数直接算成新增独立样本数。若生成和训练重叠，墙钟节省还受关键路径、重新读取轨迹和验证版本的开销影响。

### 4.3 staleness 续算的一致性

设某个固定前缀 $x$ 的下一个有效动作是 $a$，当前训练策略为 $\pi_\theta$，本次 PPO 更新的固定锚点为 $\pi_{\mathrm{old}}$。概率比是同一位置两个概率的商。将商取对数得到对数概率之差，再指数化即可复用存下来的旧概率。

$$
\rho=\frac{\pi_\theta(a\mid x)}{\pi_{\mathrm{old}}(a\mid x)}
=\exp\big(\log\pi_\theta(a\mid x)-\log\pi_{\mathrm{old}}(a\mid x)\big).
$$

例如采样版本 97、训练版本 100，跨度为 3。若已验证该 token 的锚点概率为 0.20，当前概率为 0.26，则比值为 1.30。只知道差 3 版推不出 0.20。已有对齐的锚点 logprob 时，无需仅为这次除法重载旧模型。若要重算，则须能取到正确的权重和上下文，复原分词、位置、掩码与概率定义。

版本信息仍用于过期筛选、审计和跨版本续跑。采样策略若与锚点不同，另查行为策略的概率以及是否需要校正，见 [[rollout train reference logprob一致性]]。

### 4.4 弹性重排的通信开销

故障后若从 $n$ 个节点缩到 $n'$ 个节点，要先用全局参数坐标确定各目标分片的来源。假设链路 $i$ 必须移动 $D_i$ 字节，有效带宽为 $B_i$ 字节每秒，即使其余链路都并行，重排也要至少等最慢的必要传输完成。

$$
T_{\text{reshard}} \ge \max_i D_i / B_i .
$$

实际还有同步、拓扑争用和落盘读取。不能仅从节点数推出通信轮数。检查新拓扑是否支持旧检查点的分片格式，见 [[elastic training]]、[[distributed checkpoint]]。

### 4.5 期望故障损失

设平均每步发生 $\lambda$ 次故障，每次故障造成的额外时间为 $L$。统计 $N$ 步时预期有 $N\lambda$ 次故障，若故障损失可累加且平均代价稳定，每步的平均故障开销为

$$
\mathbb E[\text{额外秒数/步}]=\lambda\,\mathbb E[L].
$$

如果保存周期内的故障位置均匀落在 $0,\ldots,S-1$ 步，平均重做步数为 $(S-1)/2$。这一项进入 §4.1 的恢复时间，计算 $L$ 时只计一次，再加入重新调度等额外成本。


## 5. 代码示例（可选）

以下为接口示意，未运行分布式恢复或设备测试。训练侧 RNG 和生成服务的执行顺序是两件事，见 §3.4。

### 5.1 RL checkpoint save/load（含 RL 特有状态）

```python
import torch, os, json, pickle

def save_rl_ckpt(path, step, actor, actor_opt, ref, critic, critic_opt,
                 lr_sched, replay_buffer, rollout_progress, staleness_counter,
                 rng_state):
    """存完整 RL ckpt: model + optimizer + RL 特有状态"""
    os.makedirs(path, exist_ok=True)
    # 1. 权重 (用 distributed checkpoint / FSDP 的原生保存, 见 [[distributed checkpoint]])
    torch.save({"step": step,
                "actor": actor.state_dict(),
                "actor_opt": actor_opt.state_dict(),
                "ref": ref.state_dict(),
                "critic": critic.state_dict() if critic else None,
                "critic_opt": critic_opt.state_dict() if critic_opt else None,
                "lr_sched": lr_sched.state_dict()},
               os.path.join(path, "models.pt"))
    # 2. replay buffer (trajectory 列表, 含 theta_version/old_logp)
    with open(os.path.join(path, "buffer.pkl"), "wb") as f:
        pickle.dump(replay_buffer, f)
    # 3. rollout 进度 + staleness + scheduler 队列
    with open(os.path.join(path, "rl_state.json"), "w") as f:
        json.dump({"rollout_progress": rollout_progress,
                   "staleness_counter": staleness_counter}, f)
    # 4. RNG state (可复现)
    torch.save({"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
                "np": __import__("numpy").random.get_state()},
               os.path.join(path, "rng.pt"))

def load_rl_ckpt(path, actor, actor_opt, ref, critic, critic_opt, lr_sched):
    """从 ckpt 恢复完整 RL 状态"""
    m = torch.load(os.path.join(path, "models.pt"), map_location="cpu")
    actor.load_state_dict(m["actor"]); actor_opt.load_state_dict(m["actor_opt"])
    ref.load_state_dict(m["ref"])
    if critic: critic.load_state_dict(m["critic"]); critic_opt.load_state_dict(m["critic_opt"])
    lr_sched.load_state_dict(m["lr_sched"])
    with open(os.path.join(path, "buffer.pkl"), "rb") as f:
        buffer = pickle.load(f)
    with open(os.path.join(path, "rl_state.json")) as f:
        rl_state = json.load(f)
    rng = torch.load(os.path.join(path, "rng.pt"))
    torch.set_rng_state(rng["torch"]); torch.cuda.set_rng_state_all(rng["cuda"])
    __import__("numpy").random.set_state(rng["np"])
    return m["step"], buffer, rl_state["rollout_progress"], rl_state["staleness_counter"]
```

### 5.2 replay buffer 重放重训（故障后免重采）

下例是单个小批的伪代码，假设已验证消费状态、完整题组和策略来源，且固定锚点与行为策略一致。省略分布式归约、额外损失与持久化提交协议。裁剪目标要比较两支，尤其不能把负优势的惩罚直接截掉。

```python
# 伪代码。batch 已对齐回答位置，所有有效项均已通过重放资格检查
actor_opt.zero_grad()
new_logp = recompute_logp(actor, batch["trajectory"])
ratio = torch.exp(new_logp - batch["old_log_prob"].detach())
adv = batch["advantage"].detach()
mask = batch["response_mask"].bool()
assert mask.any()
gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
loss = -gain[mask].mean()
loss.backward()
actor_opt.step()
```

### 5.3 Ray actor 故障重启（示意；verl 未启用 max_restarts）

```python
import ray

@ray.remote(num_gpus=1, max_restarts=3)   # 挂了自动重启 3 次
class RolloutWorker:
    def __init__(self, ckpt_path):
        self.ckpt_path = ckpt_path
        self.load_ckpt()   # 重启时从 ckpt 恢复 (actor 重启 = 重新 init)
    def load_ckpt(self):
        if os.path.exists(self.ckpt_path):
            self.state = load_rl_ckpt(self.ckpt_path, ...)
        else:
            self.state = init_fresh()
    def rollout(self, prompts):
        # 从 self.state["rollout_progress"] 续采
        return do_rollout(prompts, self.state)

# driver: worker 挂且 max_restarts>0 时 Ray 重启 actor, 重跑 __init__ 从 ckpt 恢复静态状态
worker = RolloutWorker.remote("/ckpt/step_1000")
trajs = ray.get(worker.rollout.remote(prompts))   # 中途挂则该请求失败: 在途 generation 丢失, 由上层重发; verl 未启用 max_restarts, 走作业级 resume (见 §3.5)
```


## 6. 与其他知识点的关系

- **上游（依赖）**: [[RL角色拓扑]]（多角色架构决定 ckpt 要存哪些角色）、[[colocated与disaggregated部署]]（disaggregate 多池故障面大）、[[distributed checkpoint]]（底层 DTensor/FSDP 权重保存机制）、[[elastic training]]（弹性重排）、[[Ray与分布式调度]]（Ray actor 重启）、[[rollout worker]]（rollout 状态恢复）、[[asynchronous training]]（异步缓冲与恢复条件）、[[synchronous与asynchronous rollout]]（故障后的版本要求）。
- **下游（应用）**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]] 容错能力、[[多轮Agent rollout与tool calling]]（多轮 trajectory 更长更贵，故障恢复要续 sandbox 状态）、[[sandbox与轨迹回放]]（多轮 observation 回放支持 ckpt 恢复后的 context 一致）、[[RL权重同步]]（sync 权重保证 trainer 与 rollout 一致，与 ckpt 配合）。
- **对比 / 易混**:
  - **[[distributed checkpoint]] vs 本条**：前者底层权重保存（DTensor shard 存盘），本条 RL 层面恢复语义（恢复哪些 RL 特有状态、buffer 怎么重放、staleness 怎么续）。底层 + 上层语义。见 §1。
  - **SFT 与 RL 检查点**。训练状态和数据进度都要对齐。在线 RL 还要处理轨迹、调度和外部状态，见 §3.2。
  - **[[elastic training]] vs 本条**：弹性是节点故障剔除重排（world_size 动态），本条是 RL 状态恢复（含弹性作为手段之一）。弹性是本条的"节点层"手段。
  - **replay buffer（本条容错）vs importance sampling buffer（[[importance sampling与off-policy correction]]）**：同一 buffer 两面——容错视角是"故障后重放免重采"，off-policy 视角是"旧数据训新 θ 靠 ratio 修正"。一个讲容错、一个讲数据复用的数学合法。
- **三篇互链**: [[多轮Agent rollout与tool calling]]（多轮 trajectory 故障恢复要续 env 状态）、[[sandbox与轨迹回放]]（observation 回放支持 ckpt 恢复后 context 一致）。


## 7. 常见误区与易错点

> [!warning] 误区 1：RL ckpt 只存 model+optimizer 就够
> 不完全对——要存什么取决于恢复契约（见 §3 开头分类表）。只存 model+optimizer 时，恢复落入"允许重采/近似续训"类：critic 丢了 value 估计重来、在途 rollout 重采、数据进度丢了样本重复/跳过、RNG 丢了降为语义级续训；ref 是冻结权重，可从初始 ckpt 重载（verl 不单独存 ref）。若目标是精确续接，才需要 RNG + 数据进度 + 轨迹调度全存。见 §3.1。

> [!warning] 误区 2：故障后丢弃已采 trajectory 重采一律是浪费
> 分情况。on-policy 同步框架（verl 同步模式）本就每步重采、无跨 step buffer，故障后从 ckpt 重做是设计内行为而非错误。异步/多 epoch 复用框架里轨迹复用价值高（rollout 占墙钟 50-80%），持久化（verl async TransferQueue / AReaL 式 buffer）才能免重采已完成部分。见 §3.3、§4.2。

> [!warning] 误区 3：异步训练 staleness 计数不用存
> 若要复用旧轨迹并按版本筛选，须保留或恢复足够的版本信息。概率比的分母来自锚点概率，版本号本身不能替代 logprob。若按契约丢弃全部在途样本并重新采样，则无需为已丢弃样本续算概率比。见 §4.3。

> [!warning] 误区 4：ckpt 太频繁浪费算力 / 太稀疏故障损失大
> 两难。ckpt 频繁（$S$ 小）降重做开销但 ckpt 本身占开销（每 $S$ step 存一次）；稀疏（$S$ 大）ckpt 开销小但故障重做多。典型 $S$=10-100 step，异步可在 trainer 闲时异步存降开销。见 §4.1。

> [!tip] 实践：ckpt 用分布式异步存，不阻塞 rollout
> ckpt 保存 $D/B$ 若同步阻塞 rollout，浪费 rollout 算力。应异步存（trainer 存时 rollout 继续采）、或用 [[distributed checkpoint]] 的异步保存。verl 可配 `actor.checkpoint.async_save`（异步时 `latest_checkpointed_iteration.txt` 延迟写入，ckpt 未落完不可视为 durable，见 `checkpoint_callback.py`）。见 §4.1。

> [!note] 补充：RNG 恢复的复现边界
> RNG state 恢复只约束**训练侧**随机性（数据顺序、dropout、优化器内随机性）。单进程 + 确定性执行下续训近似 bitwise 一致；rollout 引擎（vLLM/SGLang）并发采样与异步消息顺序不随 RNG 恢复而确定，此时续训是**语义级**（数据分布近似）而非 bitwise。调试挂/不挂对比时先确认执行是否确定。见 §3.4。


## 8. 延伸细节

### 8.1 verl/OpenRLHF 的 ckpt 机制

verl 部分依据本地源码核对（0.10.0.dev，commit 1ec15fed，2026-11-10）；OpenRLHF/AReaL 为公开设计描述，待核实：

- **verl**（`verl/trainer/ppo/v1/trainer_base.py` `_save_checkpoint`/`_load_checkpoint`）：ckpt 存 actor/critic（model+optimizer+extra：scheduler/RNG，见 `utils/checkpoint/fsdp_checkpoint_manager.py`、`megatron_checkpoint_manager.py`）、dataloader 状态（`data.pt`，epoch 边界跳过恢复重开 epoch）；async 模式额外存 TransferQueue——已完成轨迹原样恢复、pending/running prompt 重发并清除旧部分轨迹（`_reissue_inflight_prompts`）。**ref 不存**（冻结可重载）；同步模式无跨 step buffer；未设置 Ray `max_restarts`，恢复走作业级重启 + `resume_mode`（auto/resume_path）；
- **OpenRLHF**：Ray + DeepSpeed/FSDP，ckpt 存多角色权重（待核实：是否含 buffer 与 staleness）。`--save_freq` 控制 ckpt 频率；
- **AsyncFlow 公开 recipe**。[加载入口](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L357-L360) 先调用父类加载，再以恢复的全局步号发起权重同步。该调用不能证明 TQ、FCQ、所有在途请求与训练状态已一致恢复。需按 §3.6 对照验证。AReaL 等实现分别核查自身的恢复契约。

具体 API（`save_checkpoint`、`load_checkpoint`、buffer 类名、配置项）随版本变动，建议查最新官方文档。

### 8.2 多轮 Agent rollout 的故障恢复

多轮 trajectory 更长更贵，故障恢复要续 **sandbox/env 状态** 与 **observation 回放**（[[sandbox与轨迹回放]]）：

- **env 状态**：多轮 trajectory 采到一半，env 状态（代码沙箱的全局变量、文件、会话）要能续。若 sandbox 崩了，状态丢——要么 graceful 降级（崩步返 ERROR observation 续）、要么该 trajectory 丢弃（从 buffer 删，重采）。续采需 sandbox 状态恢复，复杂；常不如重采该条；
- **observation 回放**：buffer 里多轮 trajectory 的 observation 文本要存全（[[sandbox与轨迹回放]] §5.2），故障恢复后 trainer 重算 logp 时能回放 observation 保 context 一致；
- **trajectory 部分失败**：某 trajectory 崩了一步，若 graceful 降级继续（observation=ERROR），trajectory 完整可训；若崩断（sandbox 死、不可续），trajectory 不全，丢弃（类似 Dynamic Sampling 过滤无信号样本）。

详见 [[多轮Agent rollout与tool calling]] §8、[[sandbox与轨迹回放]] §8.5。

### 8.3 异步训练的容错优势

当生成端暂时不可用时，符合条件的缓冲数据可以支撑一段训练。若训练进程组损坏、没有足够的可用数据，或调度器收到失败就停止，这种重叠收益会消失。见 §2.4、§3.6、[[asynchronous training]] 与 [[synchronous与asynchronous rollout]]。

### 8.4 ckpt 的存储后端

ckpt 存到哪影响恢复速度与可靠性：

| 后端 | 速度 | 可靠性 | 适用 |
|---|---|---|---|
| **本地 NVMe** | 快（GB/s） | 单机故障丢 | 临时/快 ckpt |
| **并行文件系统**（Lustre/GPFS） | 中（多机共享） | 高（冗余） | 生产级共享 ckpt |
| **对象存储**（S3/OSS） | 慢（网络） | 极高 | 异地备份/长期 |
| **内存/分布式内存** | 极快 | 易失（重启丢） | 高频增量 ckpt |

常见：高频增量 ckpt 存本地 NVMe/内存（快恢复），低频全量 ckpt 存并行 FS/S3（可靠备份）。详见 [[distributed checkpoint]] 的存储后端。

### 8.5 故障检测与自动恢复

故障检测手段：

- **heartbeat**：worker 周期发心跳，driver 超时未收判挂；
- **NCCL 超时**：集合通信超时（`NCCL_TIMEOUT`）判某 rank 挂；
- **Ray actor health**：Ray 监控 actor 状态，`max_restarts`>0 时自动重启（默认 0，verl 未启用）；
- **process exit**：worker 进程退出，driver 收 SIGCHLD。

自动恢复：检测故障 → 剔除故障节点 → 重排 world_size → 从最近 ckpt resume → 续训。single-controller + Ray 架构下 Ray 管 actor 生命周期（检测/退出上报自动化），但"重排 + resume"仍需训练侧逻辑完成（verl 为作业级重启 + `resume_mode`）。详见 [[Ray与分布式调度]]、[[elastic training]]。

### 8.6 与监督学习容错的统一视角

RL 容错 = SFT 容错（model/optimizer/scheduler/RNG ckpt，底层是 [[distributed checkpoint]]、[[elastic training]]）+ RL 特有状态恢复（ref/critic/buffer/scheduler 队列/staleness/env，见 §3.1）。是 SFT 容错的多角色、有状态数据、异步版本号扩展。

RL ckpt 内容与恢复语义中，verl 部分依据本地源码核对（0.10.0.dev，commit 1ec15fed，2026-11-10：`trainer/ppo/v1/trainer_base.py`、`utils/checkpoint/fsdp_checkpoint_manager.py`、`megatron_checkpoint_manager.py`）；OpenRLHF/AReaL 部分为公开设计描述，待核实。恢复三类划分与各组件恢复能力见 §3 开头分类表与 §3.1。replay buffer 重放与 IS ratio 的关系基于 [[importance sampling与off-policy correction]] 的 off-policy 数据复用。staleness 续算的 ratio 一致性基于 [[rollout train reference logprob一致性]] §4 的 IS 体系。弹性重排与 torchrun --rdzv / Ray 基于 [[elastic training]]、[[Ray与分布式调度]]。多轮 env 状态恢复基于 [[sandbox与轨迹回放]] §8.5。ckpt 存储后端与分布式保存基于 [[distributed checkpoint]]。具体框架 API 随版本变动，已标注待核实项建议查最新官方文档。截至 2026-11。

---
相关: [[整体目录#6.15 质量验收与故障恢复|容错]] | [[多轮Agent rollout与tool calling]] | [[sandbox与轨迹回放]] | [[RL角色拓扑]] | [[colocated与disaggregated部署]] | [[synchronous与asynchronous rollout]] | [[asynchronous training]] | [[distributed checkpoint]] | [[elastic training]] | [[Ray与分布式调度]] | [[rollout worker]] | [[RL权重同步]] | [[importance sampling与off-policy correction]] | [[rollout train reference logprob一致性]] | [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
