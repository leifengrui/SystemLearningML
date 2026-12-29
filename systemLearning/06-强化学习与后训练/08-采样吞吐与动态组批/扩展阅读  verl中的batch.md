# 扩展阅读  verl中的batch

> **所属章节**: [[整体目录#6.8 采样吞吐与动态组批|采样吞吐与动态组批]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]

## 1. 先问一次更新里有什么

以 verl `8fcf000b`、V1 PPO actor 为例。一个 prompt 可以生成多条轨迹，一次 rollout 可以触发多次优化，一次优化又可以拆成多次前反向。**采到的 prompt 数、训练的轨迹数、对 loss 有贡献的 token 数是三个计数。**

| 看哪个问题 | 读哪些变量 | 单位 |
|---|---|---|
| 一轮向采样端要多少数据 | `data.train_batch_size`、采样模式和过滤规则 | 常见为 prompt 数，核对实际入队与出队数量 |
| 一个 prompt 生成多少回答 | `rollout.n`、各 UID 的实际返回数 | 轨迹 / prompt |
| 一次更新包含哪些轨迹 | `trainer.v1.mini_batch_mode` 和 actor 的 `ppo_mini_batch_size` | 见下表 |
| 每个 DP 副本一次算多少 | `ppo_micro_batch_size_per_gpu` 或动态 token 预算 | 固定行数或动态分块 |
| 每个 token 在目标里占多少 | `loss_agg_mode`、`response_mask` 与全局分母 | 权重 |

## 2. 先确认版本

[发布版 v0.10.0](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1980-L2023) 的 `_update_actor` 直接把 `ppo_mini_batch_size × rollout.n` 作为全局 mini-batch 行数传给 worker。[worker](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/engine_workers.py#L283-L354) 再除以 DP。使用分离异步时，控制器还在外层按 `parameter_sync_step` 拆分取样。先读 [[verl V1架构与训练流程]] 的 64 题算例。

以下切分模式按后续主分支 `8fcf000b`。

设 `ppo_mini_batch_size=2`、`rollout.n=2`。构造一个已经收齐的训练批，三个 UID 的实际轨迹数分别为 1、3、4。假设无 shuffle，DP 为 2，静态 micro-batch 为 1，无额外分组或流水线约束，`ppo_epochs=1`。

| [切分模式](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/config/ppo_trainer.yaml#L280-L283) | 切分过程 | 真实轨迹数 | 更新窗口 |
|---|---|---|---:|
| `fixed_trajectory`（该版本默认） | 每 $2\times2=4$ 条轨迹切一次 | 4、4 | 2 |
| `fixed_sample` | 每 2 个 UID 切一次 | 1+3、4 | 2 |

把第三个 UID 的轨迹数改成 **5**，其他不变。按轨迹切得到 4、4、1 三个窗口，按 UID 切仍是 4、5 两个窗口。前者末窗会补到 4 行，后者末窗按 DP 对齐到 6 行。执行补行不应计入真实样本数。按 UID 保持同一更新窗口，也不代表同组一定在同一个 rank。

固定每题都返回 2 条、无筛选且可以整除时，两种模式的更新次数相同。若 1024 个 prompt、`ppo_mini_batch_size=256`，每窗 512 条轨迹，DP=8 时每个副本分到 64 条。静态 micro-batch=8，每窗每副本做 8 次前反向，一轮共 4 次优化。`ppo_epochs` 再决定这批数据使用几遍。

## 3. 按主分支源码追一次更新

1. [V1 trainer](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/trainer_base.py#L1751-L1810) 先按轨迹或 UID 建窗口，再补齐、分给 DP。序列负载均衡调整每个副本拿哪些行。[窗口构造](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/utils/tensor/seqlen_balancing.py#L732-L749) 保留最后一个短窗口。
2. [Worker](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine_workers.py#L291-L371) 以补齐行数除以 DP 得到本地切片长度，以补齐行数减补行数得到 `global_batch_size`。这项统计真实轨迹行数，其中仍可能有被完全 mask 的真实行。
3. [FSDP 引擎](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L685-L730) 先在 DP 组汇总 `loss_mask` 得到 `batch_num_tokens`，再切 micro-batch 并反向。[动态切分](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/utils.py#L50-L91) 使用长度预算，受序列并行、对齐与组约束影响，不能只用总 token 数除预算推断精确批数。
4. [基础引擎](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/base.py#L112-L126) 在整个窗口前反向之后调用一次优化器。若发生溢出跳步，实际更新数还要看优化器。学习率调度另看 worker 的 `update_lr_scheduler` 标记。

## 4. 排查更新不一致

先固定样本、顺序、旧 logprob 和优势，只改变一次更新内部的切分。对照 UID、真实行数、补行数、各 rank 有效 token 数，再逐参数比较裁剪前的梯度。若连窗口成员都变了，后面几步的参数轨迹也会变。

`gen_batch_size` 要看具体采样器是否读取。`log_prob_micro_batch_size_per_gpu` 控制重算 logprob 的分块，不能用它计算 actor 的优化步数。旧版同步 RayPPOTrainer 的配置只适用于相应版本。

旧版同步 `RayPPOTrainer` 对照（`20f3539`） · [读取批次](https://github.com/verl-project/verl/blob/20f3539139b00f0b81da8c30b7021ac6874d6174/verl/trainer/ppo/ray_trainer.py#L407) · [优化窗口](https://github.com/verl-project/verl/blob/20f3539139b00f0b81da8c30b7021ac6874d6174/verl/workers/engine_workers.py#L242) · [长度均衡](https://github.com/verl-project/verl/blob/20f3539139b00f0b81da8c30b7021ac6874d6174/verl/utils/seqlen_balancing.py#L394) · [配置说明](https://github.com/verl-project/verl/blob/20f3539139b00f0b81da8c30b7021ac6874d6174/docs/algo/ppo.md#L26)

---

相关：[[batch与mini-batch]] · [[梯度累积与有效batch]] · [[sequence packing与动态采样]] · [[EP TP DP CP组合规则]]
