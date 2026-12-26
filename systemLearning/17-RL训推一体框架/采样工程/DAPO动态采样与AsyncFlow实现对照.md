# DAPO 动态采样与 AsyncFlow 实现对照

> **所属章节**：[[整体目录#85. 采样工程|采样工程]]
> **所属模块**：[[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]

## 1. 结论

DAPO 论文提出按题目的一组回答过滤与补采。本篇管**样本选择**：动态采样的过滤条件（剔除全对/全错组）、补采（resample 填回 batch）与实现边界（组边界、版本混用、容量释放）；**样本组织**（packing 的 mask、位置编码、轨迹记账）见 [[sequence packing与动态采样]]（其中 §4.3 给出全对/全错组 advantage=0 的推导）。

公开证据分两处：

- **verl 主库 V1 trainer**（[verl 源码](https://github.com/verl-project/verl/tree/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3)，commit `1ec15fed`，2026-11-09）：`ReplayBuffer` + TransferQueue 内建了组过滤、补采、容量释放与版本控制。静态源码核对，未运行训练。
- **verl-recipe**（固定提交 `81d782765e6ddcd3d0371d64acee3a1d5645ef73`）：DAPO 路径与 AsyncFlow 路径是**不同入口**，不能据此推断 AsyncFlow 已启用 DAPO 过滤、拒绝组回放或可变组大小。静态核对，没有运行设备训练或完整异步流水线。

[DAPO trainer (recipe)](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/dapo/dapo_ray_trainer.py#L240-L294) · [AsyncFlow trainer (recipe)](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L485-L516)

## 2. 论文中的 Dynamic Sampling

### 2.1 过滤条件

对同一个 prompt 生成 $G$ 个回答，按二元正确率过滤全对或全错的组。保留条件为

$$
0 < \left|\{o_i\mid \operatorname{is\_equivalent}(a,o_i)\}\right| < G.
$$

如果组内奖励全部相同，组相对 advantage 的奖励差为零，该组不贡献对应的 advantage 加权策略梯度（推导见 [[sequence packing与动态采样]] §4.3）。独立 KL 等其他损失是否贡献梯度，取决于目标函数。论文描述继续采样，直到训练 batch 中有效 prompt 数达到要求。 [DAPO 论文 §3.2](https://arxiv.org/html/2503.14476v2#S3.SS2)

### 2.2 论文所说的"动态"

过滤比例改变每个 batch 的采样成本。论文提出过采样、过滤和补足 batch，并没有规定拒绝组必须放入持久化 ReplayBuffer，或对同一 prompt 增加 `n_sample`。组过滤与补采的具体代码落点、失败上限和资源管理由实现决定。

## 3. 过滤时机与补采（工程选择，论文未规定）

| 时机 | 做什么 | 优点 | 代价 |
|---|---|---|---|
| **pre-filter（rollout 阶段当场过滤）** | 采完一个 group 立刻判 reward，全对/全错当场丢弃重采，**不进 batch** | 不浪费训练算力；batch 凑满时已全有效 | reward 必须在**采样时**可得（verifier 集成在 rollout 侧，见 [[verifier与function reward]]） |
| **post-filter（累积成 batch 后过滤）** | 先采满一整 batch，再过滤全对/全错组 | 实现简单（trainer 侧统一过滤） | 被丢样本的**采样算力**已浪费 |

两种时机都要生成候选，丢弃比例与补采方式共同决定开销；DAPO 论文未规定过滤所在进程。一个算法层面的过滤循环（概念示意，非可运行）：

```python
def dynamic_sampling_batch(prompts, g_size, target_n, rollout_fn, verifier):
    # 过采样: 全对/全错组丢弃重采, 凑够 target_n 个"有效"prompt 才训练
    valid = []
    while len(valid) < target_n:
        q = sample_prompt(prompts)
        group = [rollout_fn(q) for _ in range(g_size)]        # 采 G 条 response
        rewards = [verifier(q, o) for o in group]             # rule-based 判 reward
        n_correct = sum(r > 0 for r in rewards)               # 正确数
        if 0 < n_correct < g_size:                            # 既非全对也非全错 (DAPO 约束)
            valid.append((q, group, rewards))                 # 有效 (advantage 非零), 进 batch
        # 否则 (全对/全错) 丢弃, 继续采
    return valid[:target_n]
# -> 每 batch 有效 prompt 数一致, 不随 accuracy=1 上升而退化
```

> [!warning] 误区：Dynamic Sampling 是过滤"低 reward"样本
> 不是。是过滤**全对或全错**的 group（advantage=0 无信号）。一条全错的 group（reward=0）和一条全对的（reward=1）**同样被丢**。低 reward 但组内有差异的 group 保留——它提供"该 prompt 上哪些 response 更差"的信号。与 [[reward hacking]] 区别：reward hacking 是刷高 reward 没真变强；全对组是 reward 真高但无相对学习信号。

> [!warning] 误区：Dynamic Sampling 必然拖慢训练（要过采样）
> 动态采样需要额外生成候选。是否增加墙钟时间取决于丢弃比例、同步长尾、流水线负载和补采方式（同步流水线的长尾可能影响额外采样的墙钟开销，需结合具体实现测量）。

**pre-filter 的硬前提**（verl 主库证据）：V1 trainer 在配置解析层 assert——开启 `algorithm.filter_groups` 时要求 reward metric 在**采样时**可得：rule-based reward，或 `reward.reward_model.enable_resource_pool=True`（流式/分离 reward 路径）；colocated reward model 只在采样后才算 reward，直接被拒绝（`verl/trainer/ppo/v1/trainer_base.py` `_resolve_filter_groups_metric`，commit `1ec15fed`）。

## 4. verl 主库 V1 ReplayBuffer 的实现（组边界、补采、容量释放、版本混用）

verl 主库的 V1 trainer 路径（`verl/trainer/ppo/v1/replay_buffer.py`，commit `1ec15fed` 静态核对）把动态采样实现为 ReplayBuffer 对 TransferQueue 的**终态组逐出 + 补采**，四类边界都有代码落点：

| 边界 | 实现观察 | 出处 |
|---|---|---|
| **组边界** | prompt 以 `{uid}` 存 raw prompt，轨迹以 `{uid}_{i}` 存；组状态 tag：pending / running / finished / failure，仅 finished / failure 进终态处理 | `replay_buffer.py` 类 docstring "[GRPO group sampling control]" |
| **过滤条件** | 开启 `algorithm.filter_groups` 后，对 finished 组按配置 metric 收集每条轨迹的值，`len>1 且 np.std==0` 判为无信号组剔除；**单轨迹组不剔除**（`len==1` 直接保留）——实现特例，不等于论文的二元正确率条件 | `_dapo_filtered_keys` |
| **补采** | 过滤开启时必须注入 `refill_fn`（否则 ValueError）。**同步模式**：每剔除 k 组记 `2k` 逻辑补采额度，实际派发受 `max_inflight_gen_batches × train_batch_size` 在途上限约束、按 `gen_batch_size` 取整；凑够可采样组后停止投机派发、**drain 在途请求并丢弃 surplus**（`discarded_surplus_samples` 指标）。**异步模式**：剔除 k 补 k（`num_warmup_batches` 吸收重试成本） | `ReplayBuffer.sample`（sync 模式用基类）/ `ReplayBufferAsync.sample`；类 docstring 的 eviction/refill 矩阵 |
| **容量释放** | 选中组 materialize 时 `tq.kv_clear` 清掉选中 uid 的 TQ 行；surplus 组同样 clear；失败组默认保留可采样、缺轨迹由下游 padding，`sync_refill_failed_groups=True` 可选补采（要求 `gen_batch_size=1`） | `_materialize_batch`、`_clear_groups` |
| **版本混用** | `max_off_policy_threshold` = 轨迹可跨的最大**模型版本数**，策略 `drop`（丢弃超限终态组，选样时 assert 版本跨度 ≤ 阈值）或 `wait`（阻塞等在途组完成再训）；仅 async trainer 生效，同步采样 on-policy 视为 NO-OP | `_stale_terminal_keys`、`_has_enough_samples`、`ReplayBufferAsync.sample` |

过滤 metric 的配置（`verl/trainer/config/algorithm.py` 的 `FilterGroupsConfig`）：`enable`、`metric`（`"reward"` = canonical pre-KL reward，取每条轨迹 `rm_scores` 之和；`"acc"`/`"score"` 等 = `reward_extra_info` 字段）、`max_num_gen_batches`（V1 ReplayBuffer 忽略并 warn）、`max_inflight_gen_batches`（同步在途生成上限）。诊断指标：`filter_groups/evicted_samples` 及"无信号组坍缩到的 metric 值分布"计数。

注意：这是 V1 trainer 的 ReplayBuffer 路径，与下节 verl-recipe 的 `dapo_ray_trainer.py` 是**不同代码入口**；两者都实现了"组内指标无差异即剔除"，但配置面、补采额度与容量管理各自独立。

## 5. verl-recipe：DAPO 路径与 AsyncFlow 设计的对应关系

| 对照项 | 在固定公开版本中观察到的行为 | 证据边界 |
|---|---|---|
| DAPO recipe 的过滤 | 开启配置后，按 UID 收集每条轨迹的指定指标，保留组内标准差大于 0 或只有一条轨迹的组 | 配置指标可为 reward 或其他指标。单轨迹保留是该实现的特例，不能直接等同论文的二元正确率条件 |
| DAPO recipe 的补采 | 有效 prompt 不足时继续生成。配置了正数的最大生成批数且达到上限时抛错；非正数表示没有该批数上限 | 足量后按 `train_batch_size × rollout.n` 截取轨迹，行为锚定上述提交 |
| AsyncFlow 优势计算 | Advantage worker 配置 `get_n_samples=True`，把 TQ 的 `prompt_uid` 转为优势计算使用的 `uid` | 体现该 worker 请求整组及组身份传递，实际取数还受 TQ 就绪与返回结果影响 |
| AsyncFlow actor 训练 | ActorTrain 配置 `get_n_samples=False`，mini-batch 大小由 PPO mini-batch 和固定 `rollout.n` 计算 | 训练取数允许按轨迹行处理，不能以此断言 Advantage 也拆组 |
| AsyncFlow 流控 | Trainer 展开每个 prompt 为 `rollout.n` 条生成请求；ActorTrain 将处理的轨迹数除以 `rollout.n` 后归还相应额度，代码要求整除 | 这是该公开固定版本的正常路径口径。异常、重试和并发下的容量守恒仍需独立验证 |

源码位置： [DAPO 过滤与补采](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/dapo/dapo_ray_trainer.py#L250-L294) · [Advantage worker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/advantage_worker.py#L78-L84) · [ActorTrain 配置](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L94-L119) · [额度归还](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L225-L239)

## 6. 一个容易混淆的差异

论文的过滤单位是 $G$ 条回答组成的 prompt-group，二元正确率要求 `0 < correct_count < G`。公开 DAPO recipe 与 verl 主库 V1 都使用**配置指标的组内标准差**并保留单轨迹组，这个实现特例不代表论文原式能对单轨迹组产生相对优势。

原笔记中的 `rollout → filter → 无效组 Replay → 动态增加 n_sample → refill` 可以作为一种系统设计思路，仍需要指定目标版本、配置和调用链才能判定某个实际系统是否采用。TQ 行就绪、组选择、训练消费和流控额度释放是不同事件，不能仅凭其中一个事件证明其他步骤已经完成。

仍需针对目标部署核对（公开源码静态结果不能替代）：

- 是否开启过滤，使用的指标是什么，单轨迹组如何处理。
- 被过滤或失败的组如何补采，同一 prompt 的采样数是否变化。
- Advantage 和 ActorTrain 的实际取样结果、跨组及跨版本混合条件。
- 取消、重试、失败与最后一个 batch 结束时，流控额度和 TQ 行是否正确结算（V1 ReplayBuffer 的正常路径已覆盖容量释放，但异常路径未验证）。
- `optimizer.step()`、模型版本推进及权重发布的对应边界（verl 主库与 recipe 均未核对到这一层）。

## 7. 论文与笔记入口

- [[DAPO]]：DAPO 算法与四项技术。
- [[GRPO]]：组相对优势。
- [[sequence packing与动态采样]]：样本组织（packing 的 mask、位置编码、轨迹记账）与 §4.3 推导。
- [[05-LLM-RL对齐/对齐算法/论文全文翻译/DAPO论文全文中文翻译]]：DAPO 论文译文。
- [[17-RL训推一体框架/GRPO体系/论文全文翻译/DeepSeekMath_GRPO论文全文中文翻译]]：DeepSeekMath 论文译文。
- [[TransferQueue源码导读]]：TQ 行结构与状态。

## 8. 术语边界

- **KL 惩罚项 / KL loss**：通常用于约束策略相对 reference 的偏移，与 Dynamic Sampling 的组过滤是不同机制。
- **熵坍塌**：策略分布变得过于集中。DAPO 将 Clip-Higher 用于改善探索，但效果依赖配置与实验。
- **全对/全错组**：按二元 reward 计算时，组内奖励相同，纯组相对奖励优势为零。
