# trainer与rollout引擎组合

> **所属章节** [[整体目录#81. trainer + rollout|trainer与rollout]]
> **所属模块** [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **范围** verl v0.10.0（`769b3e6`）的 V1 训练与权重发布。以下按源码追踪普通全量权重路径，未验证 GPU 性能或所有模型组合。

## 1. 从一次策略更新看三个选择

[[verl V1 Worker与执行引擎]] 中的 `update_actor` 改变训练引擎里的参数。要让下一批请求使用这版策略，还得从训练布局导出参数，传给推理副本，再按推理布局加载。

| 需要回答的问题 | 从合并后的配置查 |
|---|---|
| 谁负责前反向和优化器 | `actor_rollout_ref.actor.strategy` 及对应的 `fsdp_config` 或 `megatron` |
| 谁生成 token，如何分片 | `actor_rollout_ref.rollout.name`、`tensor_model_parallel_size`、`pipeline_model_parallel_size` 及 `data_parallel_size` |
| 两边如何交换权重 | `trainer.v1.trainer_mode`、生成副本所在资源池、`actor_rollout_ref.rollout.checkpoint_engine.backend` |

例如，训练端 TP=4、PP=2，生成端 TP=2、PP=1。同一个训练 rank 可能只持有部分层、部分投影，直接按 rank 拷贝会遗漏或错配权重。先按名字和逻辑形状核对层号、QKV 排列、专家编号，再核对推理端分片。即使两端 TP 数相同，也要检查加载器是否融合张量。

## 2. FSDP2 与 Megatron Core 在哪里分叉

[Actor 配置](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/config/actor.py#L269-L319) 将对应子配置交给 `engine`。[TrainingWorker](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L174-L190) 根据 `model_type` 和 `engine_config.strategy` 选训练引擎。两种后端对上层暴露相近的接口，内部切分与导出方式不同。

| 阶段 | [[FSDP2]] | [[Megatron-LM]] / Megatron Core |
|---|---|---|
| 初始化 | [`apply_fsdp2`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/fsdp/transformer_impl.py#L467-L490) 按设备网格分片。核对参数和优化器是否 offload | [`initialize_model_parallel`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/megatron/transformer_impl.py#L274-L299) 创建 TP、PP、CP、EP 等通信组。先检查并行度和模型形状是否兼容 |
| 前反向 | [`forward_backward_batch`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/fsdp/transformer_impl.py#L685-L738) 按 DP 组汇总有效 token 数，再切 micro-batch 反传 | [`get_forward_backward_func`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/megatron/transformer_impl.py#L920-L995) 选择调度函数。查 micro-batch 数、流水线阶段和虚拟流水线配置 |
| 普通全量导出 | [`_get_per_tensor_param`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/fsdp/transformer_impl.py#L952-L1020) 取状态字典、转换键名，迭代时对 DTensor 调用 `full_tensor()`。逐参数恢复，不要求所有完整权重同时常驻 | [`get_per_tensor_param`](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine/megatron/transformer_impl.py#L1047-L1097) 通过 bridge 的转换任务调用 `export_hf_weights`。要检查目标模型的映射和导出顺序 |

LoRA、量化和直接传分片的路径需单独看。尤其在核对 LoRA 时先确认基础权重是否已同步、adapter 是否合并。基座相同但漏载 adapter，也会出现训练正常、生成结果长期不变的现象。

## 3. 先确定走哪个权重管理器

- **训练卡上的混合副本**。[PPOTrainer 的构造逻辑](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_base.py#L386-L410) 为这一组副本保留 `vllm_ipc`，其他值在此处改为 `naive`。`naive` 由 [Worker 直接调用 rollout 适配器](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L869-L911)。即使训练内部用了 NCCL，也不能据此推断这里用了跨池 NCCL 广播。
- **独立推理池**。`separate_async` [拒绝 naive 和 vllm_ipc](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L56-L78)，并[另建 standalone_checkpoint_manager](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/v1/trainer_separate_async.py#L155-L185)。启用训练卡借给生成的切换功能时，同一作业可以有两套管理器，排障要先定位副本。
- **同含 NCCL 的两个后端**。`nccl` 使用 verl 自己的 [NCCLCheckpointEngine](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/nccl_checkpoint_engine.py#L133-L157)。`vllm_nccl` 则接入 [vLLM 原生 WeightTransferEngine](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/vllm_weight_transfer.py#L37-L69)，[由管理器另走分支](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L639-L669)。下面的组大小、消息拆分与缓冲区计算仅针对前者的 NVIDIA 路径。

这里的 checkpoint engine 用于**在线发布策略参数**。恢复优化器、调度器和数据位置还要训练 checkpoint，见 [[Megatron distributed checkpoint]]。

## 4. 一次 nccl 发布如何完成

假设独立池有 8 个训练 worker 和 4 个接收 worker，`multi_sender=False`。

1. [准备](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L730-L753)。管理器先中断生成、释放 KV，再组织进程组。训练侧按上节的引擎实现准备权重流。
2. [分配广播 rank](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/nccl_checkpoint_engine.py#L209-L265)。只有训练 rank 0 作为源加入发布组，因此组大小为 $1+4=5$。其余 7 个训练 worker 的发布 rank 是 $-1$，训练通信组仍然存在。开启 multi-sender 后，源节点上的其他训练 rank 可作为中继，根仍是 0。
3. [导出与广播](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/nccl_checkpoint_engine.py#L329-L399)。即使发布 rank 为 $-1$，也要遍历导出生成器，否则 `full_tensor()` 等集合通信可能缺席。根把权重分块装桶，[ZeroMQ 传桶元数据，NCCL broadcast 传张量字节](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/nccl_checkpoint_engine.py#L109-L130)。NCCL 不负责推断参数名、QKV 布局或模型版本。
4. [接收与加载](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L389-L399)。接收端合并分块，将命名张量流交给 server adapter。普通 [vLLM 适配器](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/vllm_rollout/vllm_rollout.py#L236-L273) 再通过 CUDA IPC 或共享内存对接本地服务。[SGLang 适配器](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/rollout/sglang_rollout/sglang_rollout.py#L365-L396) 将命名张量组桶，调用 `sgl_update_weights`。这解释了为何跨机 NCCL 和本机 IPC 可以同时出现。
5. [完成与恢复](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/base.py#L769-L793)。管理器等训练端发送和推理端安装都返回，记录应用版本，完成清理后恢复 KV 和生成。普通 NCCL 路径等待 commit。仅看到发送端日志或 NCCL 操作入队，仍不能确认推理副本已开始用新权重。

### 为什么同步时突然多占几 GiB

[rollout.yaml](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/config/rollout/rollout.yaml#L295-L319) 的实际字段 `update_weights_bucket_megabytes` 为 2048，附近注释仍写 512。作业覆盖值优先。[Worker 按左移 20 位换算](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/workers/engine_workers.py#L745-L754)，[prepare](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/checkpoint_engine/nccl_checkpoint_engine.py#L179-L194) 为每个执行该方法的 worker 分配两个等长缓冲区。因此单进程仅这两块占

$$
2\times2048\times2^{20}\ \text{bytes}=4\ \text{GiB}.
$$

还要计入完整参数的瞬时展开、接收端重组和适配器缓冲。缩小桶可能缓解峰值，但会增加广播次数，实际耗时需要分阶段测量。

## 5. 按最后一个成功事件排障

| 现象 | 先查什么 |
|---|---|
| 卡在建组 | 对照 `build_topology`、`init_process_group` 的 world size、rank 和主节点连接信息。训练 world size 与发布 world size 分开记录 |
| 卡在某个权重或桶 | 固定一次更新版本，对齐各训练 rank 的参数序号、名称、shape、dtype 和最后完成的 collective。确认未加入广播组的 rank 也在导出。再查接收端的元数据、桶长度和最后一个桶标志 |
| 发送端结束，服务仍不恢复 | 分开计时接收、加载、清缓存和恢复生成。核对各副本实际应用的版本，查是否只有某个 TP rank 报错 |
| 生成已恢复但 logprob 偏离 | 固定相同版本与 token ID，按相同 temperature 和 mask 比逐 token logprob。再查量化、adapter、专家布局与 [[R3 rollout routing replay]] |

需要定位集合通信时，可在相关 Ray worker 启动前临时设置 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,NET,COLL`、`NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log`，按主机名和 PID 收集各节点日志。结合业务侧桶序号对齐，避免只看超时的最后一个进程。[NCCL 调试变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-debug-subsys) · [[NCCL hang与timeout]]

[HybridFlow 论文](https://arxiv.org/abs/2409.19256) 解释统一调度和训练与生成间的重分片设计。[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 是另一条实现路线，其 DeepSpeed 和 vLLM 配置不能直接用于 verl。

---
相关: [[verl V1 Worker与执行引擎]]、[[vLLM与SGLang推理对照]]、[[V1 async trainer]]、[[RL权重同步]]、[[weight sync mechanism]]、[[rollout train reference logprob一致性]]、[[新模型接入]]
