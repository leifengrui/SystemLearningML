# AsyncFlow一题多答与训练排障

> **所属章节** [[整体目录#81+. 数据流转与 TQ|数据流转与 TQ]]
> **所属模块** [[整体目录#十七、RL 训推一体框架|17-RL 训推一体框架]]
> **源码范围** [verl-recipe 的 AsyncFlow 公开快照](https://github.com/verl-project/verl-recipe/tree/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow)，固定提交 `81d7827`。本篇沿这份 recipe 自带的队列实现阅读。[[TransferQueue源码导读]] 介绍的 verl V1 与独立 TransferQueue 包走另一套接口。以下为静态核对与手算，未运行分布式作业。

**训练要等哪些数据，取决于这次取数的消费者。** 在这份实现中，算优势必须拿到完整题组，训练可以按行领取，但每个训练进程归还的额度仍按题数折算。三者同时成立。

## 1. 跟随一道题走过流水线

假设题 A 要求计算 2+3，只返回含整数 `answer` 的 JSON 对象。每题采样 $G=4$ 次，按格式和数值同时正确才给 1 分。令回答依次为 `{"answer":4}`、`5`、`{"answer":5}`、`{ "answer": 5 }`，奖励为 `[0,0,1,1]`。

1. **每题一个 UID**。[主控](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L482-L517) 检查在途额度，给每道题分配 UID，再把同一题连续复制 $G$ 份。按 [AgentLoop 分块](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/agent_loop/agent_loop.py#L240-L289) 的逻辑，展开后的行数除以 $G$ 得到块数。一个块对应一道题的四次采样。worker 等这个块的远程生成返回后才写入队列。四条中有三条很快结束，仍可能一起等最后一条。
2. **每条回答一行**。[写入端](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/agent_loop/agent_loop.py#L321-L368) 将 UID 写成 `prompt_uid`，携带回答、掩码、版本等字段。客户端[提取 UID](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_client.py#L300-L312)，[管理器按 UID 分配行号](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_mgr.py#L1125-L1173)。第 $g$ 组的第 $j$ 个位置编号为 $gG+j$，其中 $0\le j<G$。同一题的重试请求仍须去重，实际写入顺序不自动等于请求顺序。
3. **按列并行计算**。Actor 和 Reference 可对已有回答分别算概率。优势分支要求 `rm_scores` 等列齐备，按 `prompt_uid` 还原 `uid`。[AdvantageWorker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/advantage_worker.py#L108-L174) 读取已有评分并写回优势等列。例中均值为 0.5，中心化后为 `[-0.5,-0.5,0.5,0.5]`。若除以总体标准差 0.5 则得到 ±1，若除以样本标准差 $\sqrt{1/3}$ 则约为 ±0.866，均忽略稳定项。实际归一化要核对相应版本的 [[GRPO]] 实现和配置。
4. **训练与释放**。当所需列够一批，[训练 worker](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L196-L240) 调用训练步骤、记录索引并发起删除，在批次结束钩子里按处理行数归还额度。满足累计小批数时会先推进版本。随后主控有机会发布权重，具体等待点见 [[RL权重同步]]。

## 2. 明明有四行，为什么取不到

每个消费者有自己的必需列和已领取记录。取数先对各列的就绪索引求交集，再减去本消费者已经领取的索引。需要时再按版本过滤。此后才分成[按行选择](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_mgr.py#L390-L454)和[整组选择](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_mgr.py#L456-L539)两条路径。

| 取数阶段 | `get_n_samples` | 这一步还要检查什么 |
|---|---|---|
| [Actor 前向](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_fwd_worker.py#L94-L107) 和 [Reference 前向](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/ref_fwd_worker.py#L60-L73) | False | 单条回答可算概率，仍须达到本次取数门槛 |
| [Advantage](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/advantage_worker.py#L43-L88) | True | 请求行数是 $G$ 的倍数。对索引做整除 `index // G`，每组必须有 $G$ 个不同位置 |
| [ActorTrain](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L149-L179) | False | 已算好优势的回答可跨题凑批。还要检查全局可用量和每个 rank 的实际领取量 |

例如 A 占 0–3 行，B 占 4–7 行。若某消费者候选集仅有 0、1、2、4，按行可以选出四条，按组连一组都拿不到。这是**候选集的算例**，可能来自不同列的缺失或版本过滤，不能据此断定生成端分四次写入。对于要求训练也按组取数的另一种设计，同样的候选集会继续等待。完整性检查也不同于 [[DAPO动态采样与AsyncFlow实现对照]] 中按奖励差异过滤。

**版本差的边界**。假设消费时训练版本为 100，采样版本为 97，差为 3。训练端传入当前版本与容许差值 $s$。这份代码使用 `if latest_version and allowed_staleness`，两者都非零才检查闭区间 $[100-s,100]$。因此 $s=3$ 可包含 97，$s=2$ 排除 97，$s=0$ 反而跳过这里的过滤。第 3 节的容量限制仍然存在。版本差无法推出概率比，且要核对版本记录的粒度，见 [[synchronous与asynchronous rollout]]。

## 3. 把每个数换回它的单位

令 $B$ 为 `data.train_batch_size`，$M$ 为 `actor.ppo_mini_batch_size`，两者都按 prompt 数配置。$G$ 为 `rollout.n`，$D$ 为训练引擎报告的数据并行大小。下面假定等分、每个 DP 副本只有一个独立领取数据的 rank，且成功收到全部申请行数。若一个副本内多个 rank 协同处理同一数据，要另查谁领取、谁广播、谁归还额度。

- **全局门槛**。[训练端初始化](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/actor_train_worker.py#L93-L128) 把一个小批换成 $MG$ 条回答。[FSDP 分发策略](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/workers/data_dispatch_strategy.py#L149-L184) 查询全局可用行数，多进程时取各进程读数的最小值，至少有 $MG$ 行才各自发起读取。这次检查不保留索引。
- **每个 rank 的请求**。训练端取 `int(M * G / D)` 行。即使训练允许拆组，归还额度仍要求实际处理行数能被 $G$ 整除。要均分、无截尾且每个 rank 可归还整数份额度，须使 $M/D$ 为正整数。归还两份只表示处理了 $2G$ 行，不能据此确认恰好训完两个特定 UID。
- **版本推进**。一个训练批次对应 $BG$ 行，除以每小批 $MG$ 行，得到 $B/M$ 次处理。源码要求整除。这里数的是 worker 的小批循环，内部优化器步数还取决于后端。
- **在途额度**。[FCQ 容量](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L105-L112) 为 $(s+1)B$ 道题。主控提交前检查“已占用数 + 待提交题数”是否超过容量，提交后每题放入一个占位项。训练处理 $r$ 行后取走 $r/G$ 项。TQ 保存回答和字段，FCQ 只记数量。

| 配置或假设 | $B,M,G,D$ | 每个 rank 请求 | 结果 |
|---|---|---|---|
| [基础 YAML](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/config/async_grpo.yaml#L9-L111)，假设 4 个训练设备位对应 $D=4$ | 16, 1, 8, 4 | 2 行 | 按行请求本身不要求整组。若一直走到额度归还，2 行无法除尽 8。更早的批量校验也可能先失败 |
| [示例脚本覆盖](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/run_async_grpo_qwen0.5b_gsm8k_local.sh#L29-L51)，假设 $D=1$ | 32, 16, 8, 1 | 128 行 | 每次归还 16 份，处理两次推进一版。若固定每个 microbatch 为 4 行且无尾批，则每次拆成 32 份 |

基础配置的 $s=1$，按上述脚本覆盖推算，容量为 $2\times32=64$ 道题。假设当前已占 48 份，再提交 32 题会超限。处理 128 行归还 16 份后，正好能提交。脚本中的 `ref.rollout_n` 和 `rollout.n` 分属不同字段。这里按文本代入，实际作业先看解析后的配置及引擎报告的 DP。

## 4. 生成停在背压日志时怎样定位

| 按顺序确认 | 缺少证据时查哪里 |
|---|---|
| 主控是否真的在等额度 | 比较占用、上限、下一批大小与最近一次释放量，查 [worker 健康检查](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L390-L414) 中的失败或停止记录 |
| 哪个生产者还没写完 | 用 UID 查生成块是否返回、评分是否落到 `rm_scores`。按 [[RL角色拓扑]] 追缺失概率、奖励或优势列 |
| 在哪一步数据变少 | 分别记列交集、扣掉已领取行、版本筛选、完整组数、各 rank 看到的可用量及请求量。检查进程是否仍在等上一版权重 |
| 分配了索引却没有计算 | Manager 在分配时登记领取。[客户端](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_client.py#L690-L753) 把分配异常和暂无分片都转换为空结果，抓取时还会跳过异常分片。比对分配与实际返回索引，再查慢 rank 和训练 barrier |
| 计算结束却没释放 | 分开查训练是否完成、删除是否发起、小批结束钩子是否执行、额度是否正确归还。中途故障按 [[RL worker故障恢复]] 对账 |

**自测**。把 $M=8,G=4,D=2$ 代入，若全局可用量只有 24 行，两个 rank 能否各领一次？还不能。每个 rank 要取 16 行，预检先要求全局至少 32 行。若两者都成功处理 16 行，各归还 4 份。把 microbatch 调小并不会改变取数门槛。

## 5. 取数语义之外：消费构成是否忠实于提交分布

前四节回答"能不能取到、取多少"；还有一个不同的工程问题——**取到的构成是否忠实于提交分布**。本篇的三条取数路径里已经埋着构成偏移的种子：整组选择要求 $G$ 个位置齐备（慢行拖住整组）、版本过滤按训练端容许差值排除旧行、按行凑批天然偏向先就绪的短回答。三者单独看都是正确性约束，叠加在"先取就绪组"的消费语义上，就会让长轨迹、多工具、高难度组**提交多、消费少、丢弃集中**——机理、最小模拟与质量验收方法展开为 [[异步RL数据偏差与质量验收]]；组超时之外的三类选择性过滤器（截断、背压、失败组补采）与流控额度、断点恢复的语义见 [[异步RL的背压与恢复]]。

排查训练排障时（§4 的表）应补一列**分桶记账**：按轨迹长度/工具数/难度桶分别统计提交、消费、丢弃比例，并核对丢弃率与组时长的相关性。若丢弃集中在慢桶，"生成量充足但训练等数据"这类现象的根因就不在容量，而在消费语义的选择性过滤。

---
相关: [[RL角色拓扑]] · [[TransferQueue源码导读]] · [[synchronous与asynchronous rollout]] · [[RL权重同步]] · [[RL worker故障恢复]] · [[异步RL数据偏差与质量验收]] · [[异步RL的背压与恢复]]
