# placement group

> **所属章节**: [[整体目录#7.7 Ray 执行与资源调度|Ray 执行与资源调度]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: placement group / PG / 放置组 / 资源放置 / placement
> **难度**: 中高（需懂 [[resource request]] + 调度基础）


## 1. 一句话定义

Ray 的 **placement group（PG）** 按策略为一组资源包（bundle）预留资源。首次预留要么整组成功，要么继续等待。每个 bundle 必须放在单个节点上，一个 actor 的请求也要塞进单个 bundle。资源就绪后，应用仍需创建 actor、检查初始化并同步各 rank。

> [!note] 解答：如何避免 PG 造成碎片（两 actor 各 4 卡却各占一个 8 卡节点）
> 先看 `ray status`、`ray list placement-groups --detail` 和 `ray list actors --detail`，核对 PG ID、策略、bundle 所在节点及每个节点剩余的 CPU、GPU。可能是两个独立的 PG，也可能是同组使用软约束，或当时没有单机能装下全部请求。
>
> 假设其他资源充足、两台机器各空 4 卡，此时总共空 8 卡，能再放两个 4 卡 actor，却放不下一个 8 卡 actor。**50% 是这两台机器的空闲比例**，能否利用取决于下个请求。若 PG 已预留整台机器，还要区分组内未用和组外可分配的卡数。
>
> 必须同机时，用同一个 `STRICT_PACK` 组，建两个各含 4 卡的 bundle，显式绑定两个 actor。允许跨机时用 `PACK`。先看单机能否同时提供两个 bundle 的 CPU、GPU 和其他资源。
>
> 在 [verl `1ec15fed` 的 RayResourcePool](https://github.com/verl-project/verl/blob/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3/verl/single_controller/ray/base.py#L135-L171) 中，`get_placement_groups` 按 `_store` 每一项分别创建 PG。以 GPU 池为例，`[4, 4]` 会建两个各含 4 个单卡 bundle 的 PG。`RayWorkerGroup` 的 `bin_pack=True` 选择 `STRICT_PACK`，仅约束每个 PG 内部。排查时要看实际分组，不能从资源池名称推断是否同机。

## 2. 四种节点放置策略

| 策略 | 约束 | 使用场景 |
|---|---|---|
| `PACK` | 尽量少用节点，允许跨机 | 优先减少通信 |
| `SPREAD` | 尽量分散，允许同机 | 优先分散负载 |
| `STRICT_PACK` | 所有 bundle 必须在同一节点 | 单机 [[Tensor Parallel]] 组 |
| `STRICT_SPREAD` | 每个 bundle 必须在不同节点 | 副本隔离节点故障 |

同机不保证走 NVLink，跨节点也未必跨机架。先看 [[GPU绑定]] 和 [[NCCL通信拓扑]]。传输量为 $W$，有效带宽为 $B$，忽略启动开销且没有重叠时，传输时间约为 $W/B$。14 GB 按 25 GB/s 或 300 GB/s 传输分别约需 560 ms、47 ms。这只是带宽假设，实际 [[weight sync mechanism]] 还受重分片和通信方式影响。

Ray 2.61.0 文档另列出 **Alpha** 接口 `topology_strategy`。管理员配置 GPU 域标签后，可以在同一域内跨节点放置。它与 `strategy` 互斥，使用前核对部署版本。

## 3. 创建与使用

下例依赖 Python、Ray 及同一节点可用的 8 GPU 和 2 CPU。只检查放置结果，已做语法检查，未在集群运行。

```python
import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

ray.init(address="auto")

@ray.remote(num_cpus=1, num_gpus=4)
class Rank:
    def node(self):
        return ray.get_runtime_context().get_node_id()

pg = placement_group([{"CPU": 1, "GPU": 4} for _ in range(2)],
                     strategy="STRICT_PACK")
try:
    ray.get(pg.ready(), timeout=60)
    actors = [
        Rank.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=i
        )).remote()
        for i in range(2)
    ]
    nodes = ray.get([a.node.remote() for a in actors], timeout=60)
    assert nodes[0] == nodes[1], nodes
finally:
    remove_placement_group(pg)
```

## 4. 等待、释放与恢复

- **等待**。创建是异步的，资源不足时 PG 可一直处于 `PENDING`。等待超时只结束本次等待。对照 [[resource request]] 检查单个 bundle、同机总量、标签和其他预留。
- **释放**。使用者退出后，PG 仍可能保留资源。默认生命周期跟随创建它的作业或 detached actor。显式移除 PG 会终止仍使用它的任务和 actor，示例只在专用组上这样做。
- **恢复**。节点失效后，Ray 尝试重新放置丢失的 bundle，存活节点上的任务可能继续执行。actor 重启、任务重试和模型状态恢复还要分别处理。

依据为 [Ray 2.61.0 放置组文档](https://docs.ray.io/en/latest/core/scheduling/placement-group.html)。单任务选节点见 [[scheduling策略]]，训练示例见 [[Ray与分布式调度]]。

---
相关: [[整体目录#7.7 Ray 执行与资源调度|调度机制]] | [[resource request]] | [[scheduling策略]] | [[GPU绑定]] | [[weight sync mechanism]] | [[训推分离]] | [[Tensor Parallel]] | [[NCCL通信拓扑]] | [[policy training (PT)]] | [[rollout worker]] | object store
