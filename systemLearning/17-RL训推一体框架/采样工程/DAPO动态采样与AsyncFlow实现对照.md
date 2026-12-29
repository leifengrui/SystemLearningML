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

按 [verl v0.10.0 的实际写入路径](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L182-L234)，prompt 键是 UID，轨迹键由 UID、session_id、输出索引三段组成。一个会话可以写多行，按组过滤前需明确指标粒度。之前的 1ec15fed 快照只作历史参考。

- 指标为 reward 时对每行 rm_scores 求和，acc 等则读 reward_extra_info。多条指标全部相同才过滤，单轨迹组不会仅因标准差为零被剔除。
- 同步模式在尚未凑齐时对每个同分组增加两个补采额度，受在途上限约束。异步模式按过期、同分、失败组的并集补采。一次过滤不等于原题重试一次。
- [内置 V1 配置解析](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L202-L227) 会忽略 max_num_gen_batches 并告警。完整调用链与同一组跨步示例见 [[verl V1样本队列与版本追踪]]，传输与存储排查见 [[TransferQueue源码导读]]。

下面的 verl-recipe 路径有独立的训练入口，不能直接套用 V1 的补采额度和释放时机。

## 5. verl-recipe：DAPO 路径与 AsyncFlow 设计的对应关系

| 对照项 | 在固定公开版本中观察到的行为 | 证据边界 |
|---|---|---|
| DAPO recipe 的过滤 | 开启配置后，按 UID 收集每条轨迹的指定指标，保留组内标准差大于 0 或只有一条轨迹的组 | 配置指标可为 reward 或其他指标。单轨迹保留是该实现的特例，不能直接等同论文的二元正确率条件 |
| DAPO recipe 的补采 | 有效 prompt 不足时继续生成。配置了正数的最大生成批数且达到上限时抛错；非正数表示没有该批数上限 | 足量后按 `train_batch_size × rollout.n` 截取轨迹，行为锚定上述提交 |
| AsyncFlow 优势计算 | Advantage worker 配置 `get_n_samples=True`，把 TQ 的 `prompt_uid` 转为优势计算使用的 `uid` | 体现该 worker 请求整组及组身份传递，实际取数还受 TQ 就绪与返回结果影响 |
| AsyncFlow actor 训练 | ActorTrain 配置 `get_n_samples=False`，mini-batch 大小由 PPO mini-batch 和固定 `rollout.n` 计算 | 训练取数允许按轨迹行处理，不能以此断言 Advantage 也拆组 |
| AsyncFlow 流控 | Trainer 展开每个 prompt 为 `rollout.n` 条生成请求；ActorTrain 将处理的轨迹数除以 `rollout.n` 后归还相应额度，代码要求整除 | 这是该公开固定版本的正常路径口径。异常、重试和并发下的容量守恒仍需独立验证 |

源码位置： [DAPO 过滤与补采](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/dapo/dapo_ray_trainer.py#L250-L294) · [Advantage worker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/advantage_worker.py#L78-L84) · [ActorTrain 配置](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L94-L119) · [额度归还](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L225-L239)

**过滤与整组取数分开判断。** 同一道题四条奖励全为 1，四条都到齐就可通过整组完整性检查，但按二元正确率过滤应拒绝。反过来，只返回两条、一对一错，暂时有方差也不能替代四条完整记录。按行取数、训练端的全局预检和每个 rank 的额度折算见 [[AsyncFlow一题多答与训练排障]]。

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

---
相关: [[DAPO]]、[[AsyncFlow论文全文中文翻译]]、[[异步RL数据偏差与质量验收]]（组过滤的选择性偏移视角）、[[异步RL的背压与恢复]]
