# verl V1样本队列与版本追踪

> **所属章节**: [[整体目录#6.9 训练主控与执行引擎|训练主控与执行引擎]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **源码范围** verl v0.10.0（769b3e6），内置 V1 sampler 的训练分区。自定义 sampler、验证集及 AsyncFlow 另看其实现。

**ReplayBuffer 按 prompt 组决定能否取样，TransferQueue 按 key 保存状态与轨迹。** 排查“明明生成了很多条，为什么 trainer 还在等”时，先数可采的 prompt UID，再看轨迹数，最后查版本门槛。

## 1. 跟一条 prompt 走一遍

设 `separate_async` 下 `data.train_batch_size=4`、`ppo_mini_batch_size=2`、`parameter_sync_step=2`、`rollout.n=3`。一个外层 step 触发两次取样，每次要 $4/2=2$ 个 prompt 组。若每个 session 恰好成功写一条轨迹，每次取到 $2\times3=6$ 条，整个 step 为 12 条。[批量拆分与 sample 调用](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L596-L642)

| 阶段 | 以 UID 简写 A 为例 | 源码 |
|---|---|---|
| 提交 | loader 为这次抽取分配 UUID，标上 `global_steps`。训练分区先登记 A 为 pending，异步模式额外保存恢复所需的 prompt 字段 | [取数与提交](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1582-L1653) |
| 生成 | worker 先把 A 标成 running，然后并发运行 session 0、1、2。逐 prompt 的 `__rollout_n__` 可覆盖 n | [启动会话](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L105-L134) |
| 写轨迹 | 常见键为 `A_0_0`、`A_1_0`、`A_2_0`。最后一段是同一 session 的输出索引。会话返回多个输出时还可能有 `A_1_1`。每行存输入、响应、mask 等，tag 记录长度和版本 | [写入 TransferQueue](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L155-L234) |
| 组终态 | 等所有会话结束再写 A 的 finished 或 failure。任一会话异常可使整组失败。单个轨迹的 success 只说明这一行已写入 | [等待与发布终态](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L136-L153) |
| 取样 | 轮询 `kv_list` 区分 prompt tag 与轨迹 tag。先排除不合格组，按 prompt 的入队步升序选 UID，再取所选 UID 下的所有轨迹键，返回 `KVBatchMeta` | [读取快照](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L204-L238) · [选择与组装](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L386-L409) |

因此 `n` 是会话请求数。空输出、多输出、异常都可能使轨迹行数偏离名义值。相同入队步的候选来自集合，不能依赖同一步内的 FIFO 顺序。

## 2. 五组样本，为什么 drop 能取而 wait 会停

设当前外层步 $g=12$，过期阈值 $K=3$，启用 [[DAPO]] 过滤，指标为二元正确性。当前轮只需两组。用 UID 简写替代真实 UUID。

| UID | 入队步 $p$ | 跨度 $g-p+1$ | 组状态与指标 | 异步 drop 的处理 |
|---|---:|---:|---|---|
| A | 10 | 3 | finished，1、0、1 | 保留，恰好等于阈值 |
| B | 11 | 2 | finished，1、1、1 | 同分，淘汰 |
| C | 10 | 3 | running | 继续生成 |
| D | 9 | 4 | finished，0、0、0 | 过期且同分，淘汰一次 |
| E | 12 | 1 | finished，0、1、0 | 保留 |

[异步门槛](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L523-L565) 使用**含首尾的入队步跨度**，同一步为 1。

- `drop` 只对 finished 组检查跨度 $>K$。淘汰 B、D 后，采样器按并集请求补两组并重新轮询。若其他状态不变，A、E 足够，C 无需先结束。
- `wait` 检查 pending 与 running 组是否有跨度 $\ge K$。即使 A、E 已够，C 仍会阻塞。`get_sampleable_count` 只统计合格终态组数，排查时还要看 `_has_enough_samples`。
- [默认配置](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/ppo_trainer.yaml#L330-L349) 为 `8` 和 `drop`。阈值设成 `null` 关闭这层过期控制，失败和同分过滤仍独立生效。

**入队步与实际生成版本要分开读。** prompt 的 `global_steps` 标记提交时间。轨迹 tag 的 `min_global_steps`、`max_global_steps` 来自生成端返回的额外字段，可能缺失。[多段生成逻辑](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/llm_server.py#L341-L369) 在重试时保留首末版本。比较首末版本有助于发现跨版本生成，但上表的过期判定不读取这两个值，也无法还原每个 token 的行为分布。要检查训练修正，再核对 [[rollout train reference logprob一致性]]。

## 3. 过滤和补采的边界

[配置检查](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L202-L227) 要求过滤指标在采样时可得。`metric=reward` 按轨迹求 `rm_scores` 之和，其他指标从 `reward_extra_info` 取。仅当同一 finished 组有多条指标且标准差为零才淘汰。缺指标会报错。启用长度惩罚后，按 reward 与按 acc 过滤可能不同。[分类逻辑](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L264-L318)

| 内置路径 | 补采规则 |
|---|---|
| [异步](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L567-L607) | 过期、同分和 failure 组取并集，按不同 UID 数请求补采。自定义数据源已耗尽且无在途组时，尾批不足会清掉并结束 |
| [同步](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L449-L514) | 同分过滤开启且尚未凑齐时，每过滤一组增加两个补采额度，受在途上限和生成批次粒度约束。凑齐后停止补发，等在途组结束并丢弃多余组。同步失败补采需另启 `sync_refill_failed_groups`，仅替换没有可取轨迹的失败组 |

补采回调从数据源取新 prompt，并赋新 UID。它不承诺重试原题。术语与不同实现对照见 [[DAPO动态采样与AsyncFlow实现对照]]。

## 4. 哪一刻释放数据

1. **淘汰**时，[清理整组](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L244-L262) 同时删除 prompt 和该组已知轨迹。
2. **选中**时，[组装批次](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py#L397-L409) 先清 prompt 键，保留轨迹键供后续训练读写。此时看不到 A，但仍能看到 `A_0_0`，属于正常现象。
3. **外层 step 正常收尾**时，合并各次触发的轨迹键，在指标计算与可选样本导出之后调用 [kv_clear](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L533-L554)。这说明何时发起逻辑清理，无法据此承诺物理内存即时下降或异常退出也完成清理。

**验证范围**。CPU 上从该 tag 提取过期判断、就绪判断、终态集合差和组排序四个原方法，注入上表状态及预设同分集合，验证 drop 选 A、E，wait 被 C 阻塞。未启动 Ray、TransferQueue 或模型。上游另有 [补采去重测试](https://github.com/verl-project/verl/blob/v0.10.0/tests/trainer/ppo/v1/test_replay_buffer_on_cpu.py#L1187-L1212)。

---
相关: [[verl V1架构与训练流程]]、[[V1 async trainer]]、[[TransferQueue源码导读]]、[[verl V1 Worker与执行引擎]]、[[异步RL数据偏差与质量验收]]、[[异步RL的背压与恢复]]
