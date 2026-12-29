# 异步RL的背压与恢复

> **所属章节**: [[整体目录#6.15 质量验收与故障恢复|质量验收与故障恢复]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **别名**: backpressure / flow control / 流控额度 / partial rollout 续跑 / 幂等消费 / 异步评测 / 断点恢复
> **难度**: 高（需懂 [[AsyncFlow一题多答与训练排障]]、[[verl V1样本队列与版本追踪]]、[[V1 async trainer]]、[[AReaL与verl异步对照]]、[[RL worker故障恢复]]、[[异步RL数据偏差与质量验收]]）
> **来源**: verl 主库 main `8fcf000b` 本地源码静态核对（本机只读，工作区有未提交修改未动）；verl-recipe AsyncFlow 固定提交 `81d7827`；AReaL `10cecc02`；查新见 §9

**背压决定"管道里允许存多少旧数据"，恢复决定"坏了之后按什么语义续跑"。** 两者都不改变单步梯度公式，但共同决定：消费构成的偏移方向（[[异步RL数据偏差与质量验收]]）、off-policy 程度（在途越多版本差越大）、以及故障后第一批样本的年龄结构。逐项给 verl/AReaL/AsyncFlow 的真实路径证据。

| 机制 | verl | AReaL | AsyncFlow (recipe `81d7827`) | 对训练结论的影响 |
|---|---|---|---|---|
| 背压：流控额度/上限 | main：`watermark_batches=2`、`max_outstanding_batches=4` | `StalenessManager` 容量 $\min(C-r,(s{+}v{+}1)B-a-r)$ + `max_concurrent_rollouts` | FCQ 容量 $(s{+}1)B$，超限睡 3s 等待 | 上限小→off-policy 轻但生成端空等；上限大→吞吐高但淘汰与 ratio 展宽 |
| 跨版本续跑 | partial rollout 常开，保留前缀重试，版本可能变 | 单任务可跨版本，`mask_stale_tokens` 逐 token 处理 | 中断后拼前缀扣预算再请求 | 一条轨迹混多版权重，验收看 ratio 分布而非版本差计数 |
| 超时重试/失败组 | 全部 session settle 才写终态；失败组淘汰+补采 | 拒绝计入尝试次数（`dynamic_bs`） | 背压等待中周期性健康检查 | 重试占额度、失败组补采不承诺原题 → 提交/消费分布偏移 |
| 重复消费（幂等） | TQ 行分配登记已领取；消费时清 prompt/session 键 | 按组记账，训练取走不减 `a` | 同一题重试请求须去重 | 幂等破坏→同组样本重复进 batch→优势被重复计权 |
| 沙箱恢复 | `sandbox_fusion`：并发信号量+内存限，无跨故障状态恢复 | — | — | 沙箱故障率与任务类型相关→再叠一层分桶偏移 |
| 异步评测 | val 走同一 sample 通道、不做淘汰 | — | 无独立 eval worker | 达标时间口径必须写清评测调度语义 |

## 1. 背压：流控额度与 buffer 上限

三家的额度都是"允许领先训练多少批"的旋钮，实现位置不同：

- **verl main**（[streaming_dataloader.py#L803-L841](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L803-L841)）：`separate_async` 用两个量——`watermark_batches`（默认 2，折算成 `watermark_batches × train_batch_size × rollout.n` 个在途 session）与 `max_outstanding_batches`（默认 4，折算成组数上限）。提交侧在 [`#L1164-L1167`](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L1164-L1167) 按剩余槽位裁剪。配置层还显式把两个旋钮的耦合说出来：`max_outstanding_batches + 1 > max_off_policy_threshold` 时告警"rollout 快过训练时会触到淘汰阈值"——**背压上限直接决定稳态 staleness 的上界**。v0.10.0 的等价旋钮是预热批数与在途上限（[[V1 async trainer]] §4）。
- **AReaL**（[staleness_manager.py#L79-L166](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/staleness_manager.py#L79-L166)）：容量 $=\min(C-r,\ (s+v+1)B-a-r)$，并发余量与版本配额取小；GSM8K 示例 `v=0,s=2` 时 $a+r$ 上限 768、并发受 `max_concurrent_rollouts=256` 约束。手算算例见 [[AReaL与verl异步对照]]。
- **AsyncFlow recipe**（[async_flow_trainer.py#L482-L517](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L482-L517)）：FCQ 容量 $(s+1)B$ 道题；占用+新提交超容量则等待（每 3s 检查一次并周期性跑 worker 健康检查）。额度折算与归还的完整口径见 [[AsyncFlow一题多答与训练排障]] §3。

**对训练结论**：上限是 off-policy 程度与吞吐的交换。收紧上限会制造生成端空等（推理忙、训练闲的反面：训练忙、推理闲）；放宽则消费构成偏移与 ratio 展宽同时加大（[[异步RL数据偏差与质量验收]] §5.2）。对比不同上限的实验时，吞吐与淘汰率必须成对报告。

## 2. 跨版本续跑：partial rollout 与权重版本对齐

verl main 的证据链在 `verl/workers/rollout/llm_server.py`（本地 `8fcf000b` 静态核对）：

- partial rollout 在 V1 异步训练中**默认常开**："Partial rollout is always enabled in V1 async training; retain the prefix and retry"（[llm_server.py#L435](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/rollout/llm_server.py#L435)）；请求被 abort 后 `sleep(1)` 带前缀重试。
- 续跑段**模型版本可能不同**：路由信息只追加新生成 token 的段、保留旧段（[#L386-L397](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/rollout/llm_server.py#L386-L397)，`routed_experts` 拼接）；`min/max_global_steps` 跨重试**单调保持**（[#L414-L424](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/rollout/llm_server.py#L414-L424)，只在本次尝试产出 token 时更新，且重试可能命中旧副本取 min）。剩余 token 预算每次重试按已生成长度扣减（[#L340-L346](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/rollout/llm_server.py#L340-L346)）。
- AsyncFlow recipe 的对应路径：收到中断后把已返回 token 接前缀、扣减剩余预算再请求，**版本变量取最后一次尝试**（[[synchronous与asynchronous rollout]] §5 的三粒度核对：逐段生效版本 vs 逐行记录 vs 筛选索引）。

**权重版本对齐的验收口径**：续跑轨迹消费端只能拿到起止版本（min/max），无法还原逐 token 版本；$\pi_{\text{old}}$ 按步初快照每批重算（[[V1 async trainer]] §3），所以"对齐"的可用检查是 ratio 分布与逐段 logprob 差，不是版本计数。MoE 模型续跑还要对上路由回放（[[R3 rollout routing replay]]、[[sandbox与轨迹回放]] §8.4）。

## 3. 超时重试与失败组

- **verl main**（[agent_loop_tq.py#L184-L196](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/agent_loop_tq.py#L184-L196)）：组的终态（finished/failure）**只在全部 session settle 后发布**——"任一会话异常可使整组失败"是设计语义，不是故障。失败组走淘汰；同步模式替换无可取轨迹的失败组需另开 `sync_refill_failed_groups`（[[verl V1样本队列与版本追踪]] §3）。慢 session 的等待在 timeout/失败前无法被旁路。
- **AReaL**：`dynamic_bs` 开启时被拒绝的任务也计入尝试次数，返回有效组可能更少（[workflow_executor.py#L840-L897](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/workflow_executor.py#L840-L897)）。
- **AsyncFlow recipe**：生成停在背压日志时的定位顺序（主控等额度 → 哪个生产者没写完 → 哪一步数据变少）见 [[AsyncFlow一题多答与训练排障]] §4。

**对训练结论**：重试请求占在途额度、优先于新题，失败组补采取新 prompt 不承诺原题——重试密集时实际提交分布会向"曾被中断的题"偏移；失败组若与任务类型相关（工具超时集中在多工具任务），就再叠一层分桶偏移（[[异步RL数据偏差与质量验收]] §1）。

## 4. 重复消费（幂等）

- **verl**：TQ 侧按行分配时登记领取（recipe [tq_mgr.py#L1125-L1173](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/utils/transfer_queue/tq_mgr.py#L1125-L1173) 按 UID 分配行号，客户端把分配异常转为空结果）；V1 main 消费即拆键——[`_materialize_batch`](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L729-L746) 组装批次时清 prompt 与 session 标记键，轨迹键留给 trainer 训练后清。正常路径下同一组不会二次组装；**异常路径（崩溃后键残留）未验证**，recipe 侧的已知边界记录在 [[DAPO动态采样与AsyncFlow实现对照]] §4。
- **AReaL**：训练取走组不减 `a`（容量记账按累计接受数），防的是重复占用额度，不是重复消费。

**对训练结论**：幂等一旦破坏（同组样本重复进 batch），组内均值与优势被重复计权，梯度有偏且不易从 loss 上看出来。排查：比对分配索引与实际返回索引（[[AsyncFlow一题多答与训练排障]] §4 的"分配了索引却没有计算"一行）、检查恢复后是否有键既在新队列又在 TQ 残留里。

## 5. 沙箱恢复

verl main 的沙箱路径是**限流而非恢复**：`sandbox_fusion` 配置云/本地沙箱 URL、`max_concurrent`（信号量，默认 64）、`memory_limit_mb`（默认 1024）（[reward.py#L142-L150](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/reward.py#L142-L150)、[config/reward.py#L82-L87](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/reward.py#L82-L87)）。沙箱中途崩的处理契约（graceful 降级返回 ERROR observation / 崩得早则丢轨迹 / 重建状态续跑常不如重采）见 [[sandbox与轨迹回放]] §8.5。

**对训练结论**：沙箱占用时长与故障率都随任务复杂度上升（多工具、长执行），所以沙箱层故障造成的丢弃与年龄淘汰**同方向叠加**在多工具任务上；沙箱池化复用的残留状态污染是复现性风险（隔离被破坏时 observation/reward 错乱，见 [[sandbox与轨迹回放]] §2.1）。

## 6. 异步评测

verl main：验证集走与训练同一条 sample 通道——`_validate` 逐批 `_sample_replay(partition_id="val", prompts=batch)`（[trainer_base.py#L1159-L1213](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/trainer_base.py#L1159-L1213)），但 **val 分区不做年龄淘汰与 DAPO 过滤**（[streaming_dataloader.py#L660-L668](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L660-L668)，`_terminal_eviction_reasons` 对 val 直接返回空）。trainer 循环内对 val 批是**同步等待**的（`_validate` 阻塞训练循环）；独立 rollout 池时生成端可继续处理训练请求，colocated reward model 时评测要 sleep 副本（`_validate` 内 `sleep_replicas`/`update_weights`）。AsyncFlow recipe 固定提交下无独立 eval worker（本地工作区副本核对，无 eval worker 文件）。

**对训练结论**：达标时间的测量口径必须写清评测调度语义——评测是否与生成/训练重叠、评测用哪个版本的权重、val 分区是否豁免淘汰。否则跨系统/跨模式的"达标步数/墙钟"不可比（[[异步RL数据偏差与质量验收]] §5.1 的双门槛法默认了这一点）。

## 7. 断点续跑（checkpoint 与在途组恢复）

- **verl main**：StreamingDataloader 的 checkpoint 把 dataloader 状态与 **TransferQueue 在途组**一起存/恢复（[streaming_dataloader.py#L883-L901](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L883-L901)，metadata 携带 `global_steps`）；目录缺失时明确警告"in-flight rollout state will not be recovered"。v0.10.0 预热批数在断点恢复时扣除已有题组（[[V1 async trainer]] §4）。
- **AReaL**：恢复的硬约束是 `actor._version` 与 `rollout._version` 必须相同；非末步恢复 rollout（[rl_trainer.py#L1432-L1440](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L1432-L1440)），更新权重前暂停 rollout、更新后统一设版本号（[#L708-L719](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/trainer/rl_trainer.py#L708-L719)）。

**对训练结论**：恢复后**第一批淘汰会集中爆发**——在途组的年龄跨 checkpoint 边界继续累计，恢复瞬间大批组已超过阈值。验收断点恢复实验时，恢复后第一批的丢弃要单独记账，不能并入稳态丢弃率；恢复路径的额度/键结算正确性仍未有公开测试覆盖（[[DAPO动态采样与AsyncFlow实现对照]] §4 已记为待验证）。checkpoint 全貌见 [[RL worker故障恢复]]。

## 8. 设备实验（本机无 GPU）

同一作业固定负载，分别单独扰动一个旋钮：`max_outstanding_batches` ∈ {2,4,8}、`max_off_policy_strategy` ∈ {drop,wait,null}、有无断点恢复注入（中途 kill 一 trainer 进程再续）。预期：淘汰率与 ratio 裁剪比例随上限放宽同向上升；恢复后第一批淘汰量显著高于稳态均值。证伪条件：若淘汰率对上限不敏感（该系统消费端不是瓶颈），则 §1 的耦合结论对该负载不成立，改查生成端瓶颈。

## 9. 查新（2026-12-28，Web 检索）

- **verl**：最新发布 v0.10.0（2026-12-02，[PyPI](https://pypi.org/project/verl/)）；安装文档现要求推理侧 **vLLM ≥0.18.0**、旧版本不再可用（2026-12-28 [verl docs](https://verl.readthedocs.io/) 核对）。main `8fcf000b` 相对 v0.10.0 的实质重构：采样器从 `replay_buffer.py` 并入 `StreamingDataloader`/`StreamingDataloaderAsync`（`watermark_batches`/`max_outstanding_batches` 为新增旋钮）。[verl docs](https://verl.readthedocs.io/) 声明 fully-async/one-step-off trainer 已移至 verl-recipe、固定 verl v0.9.1。
- **AReaL**：[AReaL 2.0](https://github.com/areal-project/areal)（2026-07-02，官方 InclusionAI 公告口径）微服务化重构；2026-04 接入 agentic RL 训练（Scaffoldings）；论文 v5（2026-03）。本篇引用的 `10cecc02` 为重构前快照，v1/v2 双路径辨认见 [[AReaL与verl异步对照]]。
- **AsyncFlow**：论文 [arXiv:2507.01663](https://arxiv.org/html/2507.01663v2)；实现在 [verl-recipe](https://github.com/verl-project/verl-recipe)（固定提交 `81d7827`），近一年无独立的语义级变更报道，变化主要是并入 verl-recipe 体系。
- 结论：三家近一年的变化以架构重组为主，**组消费/年龄淘汰/版本配额的语义未变**，本篇机理对新旧版本均适用；引用具体行为时注意对版本（verl v0.10.0 vs main `8fcf000b` 的采样器路径已改名）。

---
相关: [[AsyncFlow一题多答与训练排障]] · [[异步RL数据偏差与质量验收]] · [[verl V1样本队列与版本追踪]] · [[V1 async trainer]] · [[AReaL与verl异步对照]] · [[RL worker故障恢复]] · [[sandbox与轨迹回放]] · [[synchronous与asynchronous rollout]] · [[RL权重同步]]
