# Ray与分布式调度

> **所属章节**: [[整体目录#7.7 Ray 执行与资源调度|Ray 执行与资源调度]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **难度**: 中（通用分布式调度框架，RL 训推系统基石）
> **别名**: Ray、分布式调度

## 1. 一句话定义

**Ray** 用 task 执行远程函数，用 actor 保留进程内状态，用 ObjectRef 表示结果。对 [[PPO optimization]] 这类多角色作业，先看谁发起调用、谁拿到数据、谁等待谁。[[torch.distributed]] 负责训练中的进程组通信。

## 2. 为什么需要它（动机与背景）

一次更新可能涉及 rollout、奖励计算、参考策略和训练 worker。各阶段对 GPU、CPU、通信和显存的需求不同，有些角色可共置，有些独占资源。Ray 提供远程调用和资源调度，训练框架决定这些角色的依赖、何时切换以及何时同步权重。

## 3. 核心概念详解

### 3.1 三大原语

| 原语 | API | 语义 | 对应笔记 |
|---|---|---|---|
| **Task（远程函数）** | `@ray.remote def f(...)` → `f.remote(...)` | 无状态的远程函数调用，返 `ObjectRef` Future | [[task model]]、[[remote function]] |
| **Actor（远程对象）** | `@ray.remote class C` → `a = C.remote()` | 有状态的远程对象，方法调用异步返 Future | [[actor model]] |
| **Object（对象存储）** | `ObjectRef`、`ray.put`/`ray.get` | 引用远程结果，较大对象可进入节点对象存储 | （隐含于 task/actor） |

三者关系：task 产 object，actor 持状态并暴露方法（方法本身也是 task），`ray.get(ref)` 取回 object 阻塞等结果。

### 3.2 调度模型

Ray 的调度器看每个 task/actor 的 **resource request**（CPU/GPU/内存/自定义）和 **placement group** 约束，在集群里找满足的节点放置：

- **resource request**：`@ray.remote(num_gpus=1, num_cpus=8)` 声明需求；
- **placement group**：`pg = ray.util.placement_group([...], strategy="STRICT_SPREAD")` 预占一组资源包，保证 actor 共置/散布；
- **scheduling策略**：PACK（装箱省资源）/SPREAD（散布避干扰）/STRICT_*（强制）；

详见 [[resource request]]、[[placement group]]、[[scheduling策略]]、[[GPU绑定]]。

### 3.3 数据流：Object Store + GCS

[GCS](https://docs.ray.io/en/latest/ray-core/fault_tolerance/gcs.html) 维护集群控制状态。普通 RPC 参数可以内联传递，较大对象可经节点对象存储取用。同机共享内存中的只读 NumPy 数组可零拷贝读取，其他类型仍可能需要还原或复制。见 [Ray 序列化说明](https://docs.ray.io/en/latest/ray-core/objects/serialization.html)。

### 3.4 与 PyTorch/NCCL 的集成

> [!note] 解答：各个 actor 之间怎么传递信息？需要传递信息吗？主控是怎么控制各个 actor 的？
> 需要传递依赖的结果。以 verl v0.10.0 为例，主控持有 worker 组句柄，按训练阶段发起远程调用。某条轨迹可由一个 worker 写入 TransferQueue，其他角色按键取出所需字段。多个训练进程再按进程组做 collective。主控不必转发每份张量。

| 先问什么 | 实际机制 | 源码观察 |
|---|---|---|
| 谁执行哪次调用？ | Ray actor 句柄与远程方法 | [execute_all_async](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/ray/base.py#L887-L916) 在所有参数都是与 worker 数等长的列表时按位置分发，否则传同一组参数。最终由 [单 worker 调用](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/ray/base.py#L803-L820) 发出 `.remote()` |
| 数据在哪里？ | Ray 的 ObjectRef 可直接交给下游。V1 还用 TQ 按分区、轨迹和字段读写 | [计算优势](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L1894-L1955) 会把真实字段读回 trainer。其他阶段可传批元数据，见 [[TransferQueue源码导读]] |
| 哪些进程要互相同步？ | 多个 worker 进程各以一个 rank 加入同一进程组 | [_create_worker](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/ray/base.py#L630-L651) 分配 rank、world size 和会合地址。[初始化函数](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/distributed.py#L83-L100) 设置后端，CUDA 上常用 NCCL，CPU 可用 Gloo |

梯度 all-reduce 和向推理服务发布新权重有不同的参与者与完成条件。排查 [[RL权重同步]] 时，要核对发布版本、传输后端和接收端何时生效。单凭 `ray.get` 无法确认新模型已经服务请求。

### 3.5 Ray 在 RLHF 系统里的典型拓扑

verl v0.10.0 中先区分三种身份。**策略 actor** 指待优化模型，**Ray actor** 指持有状态的远程对象，**rank** 指进程组成员。一个策略可能有多个 rank，同一批 Ray actor 也可承载多个训练角色。

1. [角色映射](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L869-L899) 根据混合部署、参考策略与 LoRA 配置选择 Actor、ActorRollout 或 ActorRolloutRef。需要 critic 时才注册对应 worker。
2. [资源分配](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L247-L281) 把角色映射到资源池并准备 worker 类。资源池与 [[placement group]] 的对应关系要查实际部署，不能按角色数推算实例数。
3. [创建工作组](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L327-L358) 把同池角色包装成共置 worker，通过 `spawn` 取得不同角色的逻辑视图。共享进程或 GPU 并不保证模型参数共用同一份存储。

定位顺序是从业务角色查到资源池和 actor，再对照 rank、设备与样本键。主循环见下文第 8.3 节，更多部署差异见 [[V1 async trainer]]。

## 4. 数学原理 / 公式

本条不涉及新公式，但调度成本可形式化：

- **一个 task 的端到端延迟** = 排队 + 调度 + 数据搬运 + 执行：
$$T_{\text{task}} = T_{\text{queue}} + T_{\text{sched}} + T_{\text{xfer}}(D) + T_{\text{exec}}$$
- $D$ 为输入数据量，$T_{\text{xfer}}(D) \approx D/B$（同机走共享内存 $B$ 极大、跨机走网络 $B$ 较小）；
- 如果数据搬运与执行重叠，应按关键路径估算。对同机共享对象还需考虑序列化、映射与反序列化成本。

## 5. 代码示例

Python 3、Ray Core，本地 CPU 示意。任务返回向量，直接把 ObjectRef 作为顶层参数交给 actor。调用方只取最终分数。已检查语法，未启动 Ray。

```python
import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

@ray.remote(num_cpus=1)
def generate():
    return [1, 2, 3]

@ray.remote(num_cpus=1)
class Scorer:
    def score(self, values):
        return sum(values)

ray.init(num_cpus=2)
pg = placement_group([{"CPU": 1}, {"CPU": 1}], strategy="STRICT_PACK")
try:
    ray.get(pg.ready(), timeout=30)
    def slot(i):
        return PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=i
        )
    scorer = Scorer.options(scheduling_strategy=slot(0)).remote()
    ref = generate.options(scheduling_strategy=slot(1)).remote()
    assert ray.get(scorer.score.remote(ref), timeout=30) == 6
finally:
    remove_placement_group(pg)
    ray.shutdown()
```

两个 bundle 均显式绑定，避免预留完 CPU 后，未绑定的 task 仍在组外等待资源。

## 6. 与其他知识点的关系

- **上游（依赖）**: [[torch.distributed]]（Ray actor 内部跑的进程组）、[[NCCL backend]]（张量通信）、[[rank与world size]]（确认进程在通信组里的身份）、操作系统资源管理。
- **下游（应用）**: [[rollout worker]]、[[policy deployment (PD)]]、[[policy training (PT)]]、[[weight sync mechanism]]、[[asynchronous training]]、verl/OpenRLHF 等系统。
- **对比 / 易混**:
  - **Ray actor 与 PyTorch rank**。前者是远程有状态对象，后者标识进程组内的成员。排查时记录 actor ID、进程 PID 和 rank 的对应关系。
  - **Ray 与 Kubernetes**。集群可以先通过 Kubernetes 部署 Ray 节点，再由 Ray 在节点间调度 task 与 actor。
  - **Ray 与 torchrun**。两者均可参与启动训练进程，先看实际作业由谁分配 rank 和会合地址。

### 本章子笔记索引

- **Ray基础**: [[actor model]]、[[task model]]、[[remote function]]、[[resource request]]
- **调度机制**: [[placement group]]、[[GPU绑定]]、[[scheduling策略]]
- **工程问题**: [[actor deadlock]]、[[resource starvation]]、[[task queue backlog]]

## 7. 常见误区与易错点

- **RPC 已返回，训练还没开始**。检查返回值是否仅表示提交成功，再查 [[task queue backlog]] 与样本组状态。
- **actor 一直启动不了**。先核对 [[resource request]]、可放置节点和 [[placement group]] 余量，再看 [[resource starvation]]。
- **actor 互相等待**。画出 RPC 和集体通信的依赖，检查循环等待及各 rank 调用顺序。超时只暴露问题，见 [[actor deadlock]]。
- **重启后指标异常**。新进程需要恢复业务状态、进程组和模型版本，见 [[RL worker故障恢复]]。

## 8. 延伸细节

### 8.1 Ray 的架构

- **Head node**：跑 GCS、调度器、dashboard；
- **Worker node**：跑 actor/task 进程、本地 object store；
- **GCS** 管理集群状态和 actor 等元数据。
- **Object Store** 管理节点上的共享对象，数据是否复制视序列化类型而定。
- **Raylet**：每节点本地调度 agent，管资源与进程起停。

### 8.2 与 vLLM 的集成

vLLM 引擎可以与 Ray 编排组合。外层请求由 Ray actor 发起，并不能说明推理引擎内部的并行执行器也使用 Ray。分别核对 agent loop、引擎服务进程与张量并行 rank 的启动方式。

### 8.3 与 verl/OpenRLHF 的关系

> [!note] 解答：这里能展开讲讲吗，verl 的代码在 `ray_trainer.py`
> 你当时看的 `verl/verl/trainer/ppo/ray_trainer.py` 是旧版 `RayPPOTrainer`。旧笔记记录了 1784 行，但没有保存对应 SHA。下表保留原行号作历史定位，右侧链接另用公开的 v0.9.0 作对照，不能把两版行号混用。
>
> | 旧笔记定位 | 当时沿什么流程读 | v0.9.0 对照 |
> |---|---|---|
> | L283、L294–371 | 弃用标记、初始化角色映射、资源池管理器和数据加载器 | [类和构造函数](https://github.com/verl-project/verl/blob/v0.9.0/verl/trainer/ppo/ray_trainer.py#L285-L317) |
> | L788–986，其中 L874–885、L887–986 | `init_workers` 建池，按角色包装 worker 类，合并共置角色并 spawn，保存各组句柄和管理器 | [创建 worker](https://github.com/verl-project/verl/blob/v0.9.0/verl/trainer/ppo/ray_trainer.py#L772) |
> | L1376–1784，其中 L1634–1647、L76–115 | `fit` 取得生成结果、补打分、算新旧策略所需字段和优势、更新模型、同步权重，按配置保存和验证 | [训练循环](https://github.com/verl-project/verl/blob/v0.9.0/verl/trainer/ppo/ray_trainer.py#L1380) |
>
> 旧笔记另记 `verl/single_controller/ray/base.py` L630–638 为 rank 环境设置。V0 trainer 后来由 [提交 124d22c4](https://github.com/verl-project/verl/commit/124d22c401f3c93779ec5171070cb9f0fc857c8d) 移除。v0.10.0 从下列 V1 入口读。

**verl v0.10.0 的三个等待点**

1. **作业完成**。[run_ppo](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py#L88-L115) 创建远程 `TaskRunnerV1`，外层 driver 用 `ray.get(runner.run.remote(config))` 等整个 run。真正执行 trainer 主循环的是 [TaskRunnerV1.run](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py#L149-L184) 所在的 Ray actor。它按模式选 trainer，启用 TQ，初始化 worker 和 agent loop，再进入 `fit`。
2. **调用返回**。[AgentLoopManagerTQ](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L248-L262) 也用了 `ray.get`，但这里等的是各 worker 的提交方法返回。[worker](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/agent_loop_tq.py#L90-L110) 创建后台任务就能返回，此时尚未保证全部回答生成完。
3. **样本可训练**。[PPOTrainer._step_once](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/trainer_base.py#L630-L680) 调用 ReplayBuffer 取组，再按配置计算 reward、logprob、value 和 advantage，更新 critic 与策略。即使 Ray RPC 已返回，这里仍可能等会话收尾、过滤补采或版本门槛。见 [[verl V1样本队列与版本追踪]]。

以上只核对 verl 的固定版本。OpenRLHF 的角色进程、资源映射和同步点需按其版本单独确认。

### 8.4 Ray 的容错

- actor 默认挂了不重启（`max_restarts=0`）；设 `max_restarts=-1` 自动重启；
- 节点掉线，GCS 标记其上 actor 死亡，依赖它的 Future 抛错；
- 与 `torchrun --rdzv` 弹性不同：Ray 重启 actor，`torchrun` 重排 rank。

### 8.5 调试 Ray

> [!note] 已展开为独立笔记
> Ray 的调试与可观测性手段已单独成篇，见 [[Ray调试手段]]。该笔记含五层工具链（Ray Dashboard / Ray Distributed Debugger / ray timeline / ray list state APIs / `ray.get` 超时 + 异常）拆解、调度延迟公式各项对应工具、verl RLHF 调试流程、与 PyTorch/NCCL/nsys 的分工表、8 条误区。已联网核实 Ray Distributed Debugger 2026-04 GA（VSCode 扩展）、Anyscale 持久化 Dashboard 2026-05 GA。

- **dashboard**：`http://<head>:8265` 看 actor/task/资源/耗时；
- **`ray timeline`**：可视化 task 调度时序，找排队/搬运瓶颈；
- **`ray.get` 超时**：加 `ray.get(ref, timeout=...)` 防死等。
---
相关: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]、[[torch.distributed]]、[[NCCL backend]]、[[rollout worker]]、[[policy deployment (PD)]]、[[policy training (PT)]]、[[weight sync mechanism]]、[[asynchronous training]]、[[RPC]]、[[3D parallelism]]
