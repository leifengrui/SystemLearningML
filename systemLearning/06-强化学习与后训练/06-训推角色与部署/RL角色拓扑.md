# RL角色拓扑

> **所属章节**: [[整体目录#6.6 训推角色与部署|训推角色与部署]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **别名** RLHF 角色分工 / PPO 与 GRPO 拓扑


## 1. 从一条样本看角色分工

**角色是一项职责，进程和 GPU 是执行资源。** 一次更新需要的职责由算法、奖励来源和损失项决定。[[verl V1架构与训练流程]] 里，Trainer 编排批次和依赖，Worker 调用训练或推理后端。Ray actor 表示有状态的远程对象，RL actor 表示可训练的策略。

| 角色 | 输入 → 输出 | 什么时候需要 |
|---|---|---|
| Rollout | prompt、采样参数、已发布策略 → 回答、生成信息，可记录逐 token 概率 | 在线采样 |
| Actor | 轨迹、优势、更新所需的概率与 mask → 策略梯度和新参数 | 优化策略 |
| Reference | 同一条轨迹 → 参考策略 logprob | 用参考策略约束偏移时 |
| Critic | 前缀状态 → 价值估计 | 用价值网络算优势与回报时 |
| Reward | 题目、回答、环境结果等 → 奖励 | 可由规则、程序、环境或模型给出 |

## 2. 两条最小数据流

**规则奖励的 GRPO**。同一道题采 4 个回答，校验器给出 `[1, 0, 1, 0]`。组均值为 0.5，减均值后为 `[0.5, -0.5, 0.5, -0.5]`。若再做标准差归一化，需注明用样本还是总体标准差及稳定项。按回答把优势展开到有效输出 token，计算策略损失并更新。这里可省掉单独的 critic 和神经奖励模型。开启 reference KL 时仍要算参考概率。

**PPO 配 GAE**。对生成的轨迹评分，同时准备每个状态的价值估计。给定奖励 $r_t$、折扣 $\gamma$ 和终止标记 $d_t$，残差为 $\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)$。沿时间反向累积得到 [[GAE]]，供 actor 使用，回报目标供 critic 拟合。真实终止与时间截断要分开处理，后者可能仍需估计末状态价值。

## 3. 源码里容易混淆的四件事

### 3.1 谁算 logprob

行为策略生成了样本，旧策略提供更新锚点，当前 actor 产生可求导的 logprob，reference 为 KL 提供参照。同步时有些数值可能接近。异步、重算或训练推理后端不同都会让它们出现差异。字段名称及重算路径见 [[rollout train reference logprob一致性]]。

### 3.2 哪些角色有开关

[verl v0.10.0 角色判定](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/utils.py#L75-L107) 中，reward KL 或 actor KL loss 会触发 reference 需求。显式 `critic.enable` 优先，未指定时按是否使用 GAE 判断。开关只说明需要哪项计算，独占多少卡要查资源池和执行引擎。

### 3.3 权重何时可见

训练侧更新完成后还要导出、传输和加载。生成侧成功切换版本后，新请求才能使用它。一次发布可以覆盖多次优化器更新。检查在途请求是排空、取消、继续旧版本，还是在新版本续跑。

### 3.4 规则校验器在哪里

校验器可以只是 CPU 函数或外部服务。只要组内优势依赖所有回答，最晚完成的评分就可能推迟整组训练。先用组 ID 查到缺失的轨迹，再把生成、工具与评分时间拆开看。数值为零的奖励与还没返回的奖励必须区分。

## 4. 追一个回答的生产者

以 [AsyncFlow 公开 recipe 的角色注册](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L189-L224) 为例。Ray 分别创建执行组，优势计算申请 CPU，Actor 前向、Reference 前向和训练有各自的设备资源。排查启动时先看解析后的配置、放置组和模型初始化，不能从算法需要几个模型推算设备数。

| 执行阶段 | 同一条回答上发生的事 |
|---|---|
| [单轮 AgentLoop](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/agent_loop/single_turn_agent_loop.py#L52-L82) | 请求生成回答，取回 token、有效位置掩码和可选的采样概率 |
| [ActorForwardWorker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_fwd_worker.py#L143-L187) | 读取已有回答，用当前加载的 actor 重算 `old_logprobs`。同一行的采样概率和重算结果可能不同 |
| [ReferenceForwardWorker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/ref_fwd_worker.py#L75-L117) | 在相同 token 上计算 `reference_logprobs` |
| [AdvantageWorker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/advantage_worker.py#L43-L88) | 等待已有的 `rm_scores`、题组身份等字段，按组计算并补齐训练列 |
| [ActorTrainWorker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L50-L101) | 要求两种重算概率、奖励、优势等列。开启 `calculate_log_probs` 时还会请求 `rollout_log_probs` |

三条前处理分支可以各自取数。若参考概率迟迟没写入，即便奖励已齐，训练端也可能一直等待。把 KL 系数改成 0 不会自动改变这份 recipe 中声明的输入列。如何从停住的生成反查到缺失列，见 [[AsyncFlow一题多答与训练排障]]。

原理对照 [DeepSeekMath](https://arxiv.org/abs/2402.03300) 的组相对优势与 [HybridFlow](https://arxiv.org/abs/2409.19256) 的多角色执行。

---
相关: [[GRPO]] · [[RLHF (PPO)]] · [[verifier与function reward]] · [[colocated与disaggregated部署]] · [[verl V1 Worker与执行引擎]]
