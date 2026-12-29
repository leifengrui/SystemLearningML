# scheduling策略

> **所属章节**: [[整体目录#7.7 Ray 执行与资源调度|Ray 执行与资源调度]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: scheduling策略 / 调度策略 / scheduling policy / 调度算法
> **难度**: 中（需懂 [[resource request]] + [[placement group]]）


## 1. 一句话定义

Ray 先根据 [[resource request]] 判断哪些**节点**能满足资源需求，再按调度策略选择节点。节点上的 worker 进程负责执行。普通 task 每次提交都需要调度，[[actor model]] 在创建时选节点，后续方法发给同一个 actor。

## 2. 默认策略如何选节点

按 [Ray 2.61.0 调度文档](https://docs.ray.io/en/latest/core/scheduling/index.html)，`DEFAULT` 会考虑节点上已有的工作和逻辑资源利用率，在排名靠前的候选节点中随机选择。按节点列表从头扫描、遇到能放的就放，称为 first-fit，不能用它预测 Ray 的默认结果。

- **大参数的 task** 优先选本地已存有最多输入字节的可用节点。该偏好优先于默认负载排序，资源不足仍可跨机传输。同节点只说明有机会省掉网络传输，仍可能需要反序列化或拷贝。
- **显式零资源的 actor**（`num_cpus=0` 且无其他资源请求）会随机选择节点。已有 actor 不会随方法入参的位置迁移。
- **任务长期等待**时，先区分节点总量不够（infeasible）与当下余量不够（unavailable）。前者在节点规格不变时等其他任务结束也无效。

## 3. 如何表达约束

| 需求 | 设置 | 边界 |
|---|---|---|
| 一般计算或大输入 task | `scheduling_strategy="DEFAULT"` | 无固定节点承诺 |
| 尽量分散 | `scheduling_strategy="SPREAD"` | 可落在同一节点，显式分散会覆盖默认的数据本地偏好 |
| 指定节点 | `NodeAffinitySchedulingStrategy(node_id=..., soft=True)` | 节点消失或规格不满足时允许换节点，仅暂时繁忙时仍可能原地等待 |
| 多个 rank 必须同机 | [[placement group]] 用 `STRICT_PACK`，各 rank 绑定组内 bundle | 单机必须满足整组请求 |

`PACK` 是放置组策略。把 `scheduler_config={"spread": False}` 传给 `ray.init` 不能实现单任务装箱。训练优先级和租户配额需核对作业队列或集群管理层，不能从 `DEFAULT` 推出按 job 均分 GPU 或自动抢占。

## 4. 最小观测示例

下例依赖 Python 和已启动的 Ray 集群，已检查语法，未在集群运行。比较两组结果时要记录集群节点数和可用资源，短任务可能在不同时间复用同一节点。

```python
from collections import Counter
import ray

ray.init(address="auto")

@ray.remote(num_cpus=1)
def node_id():
    return ray.get_runtime_context().get_node_id()

for strategy in ("DEFAULT", "SPREAD"):
    refs = [node_id.options(scheduling_strategy=strategy).remote()
            for _ in range(16)]
    print(strategy, Counter(ray.get(refs, timeout=60)))
```

## 5. 从现象判断瓶颈

- **总空闲量够，单个任务一直排队**。两台 8 卡机器各空 4 卡时，一个 8 卡 actor 放不下。若两台分别空 8 卡和 0 卡，同样的总空闲量即可满足它。判断碎片要结合待调度请求的形状。
- **拿到资源后依然慢**。检查输入对象是否跨节点。输入量 $D$ 除以有效带宽 $B$，得到单次传输耗时的粗估 $D/B$，还要结合传输能否与计算重叠。
- **其他任务一直推进，某个作业不动**。检查 [[resource starvation]]、[[task queue backlog]]、未释放的 PG 和相互等待的 actor，分别处理资源竞争和依赖阻塞。

---
相关: [[整体目录#7.7 Ray 执行与资源调度|调度机制]] | [[resource request]] | [[placement group]] | object store | [[actor deadlock]] | [[resource starvation]] | [[task queue backlog]] | [[GPU utilization]] | [[policy training (PT)]] | [[rollout worker]]
