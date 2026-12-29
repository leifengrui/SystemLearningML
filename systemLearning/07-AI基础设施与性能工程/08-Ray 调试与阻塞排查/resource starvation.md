# resource starvation

> **所属章节**: [[整体目录#7.8 Ray 调试与阻塞排查|Ray 调试与阻塞排查]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: resource starvation / 资源饥饿 / 饿死 / starvation
> **难度**: 中（需懂 [[scheduling策略]] + [[resource request]]）


## 1. 一句话定义

**资源饥饿（resource starvation）** 指某个作业的请求具备运行条件，却在持续竞争中长期得不到资源。一次排队或一次资源快照无法证明饥饿。要跟踪同一请求，观察其他可比请求是否反复获得了它也能使用的资源。

## 2. 先分清在等什么

假设作业 B 需要单机 8 卡。集群的总空闲卡数相同，也可能有完全不同的阻塞原因。

| 现场 | 判断 | 下一步 |
|---|---|---|
| 集群只有 4 卡节点 | 现有节点规格不满足 | 换节点规格，或在程序支持时改为多节点多进程 |
| 两台 8 卡机各空 4 卡 | 单机余量不足 | 核对 [[placement group]] 和每台机器的资源分布 |
| 节点显卡空闲，逻辑 GPU 已预留 | 长驻 actor 或 PG 仍占额度 | 查预留归属和使用者，确认任务结束后再回收 |
| actor 正在等另一个任务返回，而后者必须用前者占着的全部卡 | 可能存在 [[actor deadlock]] | 沿依赖关系检查谁持有资源、谁等待谁 |
| 同规格的后到请求多次启动，B 仍未启动 | 存在饥饿迹象 | 排除输入未就绪、标签、亲和性、PG 与配额差异，再查作业准入顺序 |

## 3. 如何取证

以下命令适用于可访问目标集群的 Ray CLI，`ray list` 需要可用的 State API。已核对文档，未连接集群运行。

```bash
ray status
ray list nodes --detail
ray list placement-groups --detail
ray list actors --detail
ray list tasks --detail
```

1. 记录作业 ID、任务 ID、尝试次数、资源请求和依赖状态。先确认它在等调度，排除对象传输、运行环境启动或 actor 内部排队。
2. 对照各节点总量、逻辑占用、PG 预留和标签。只看物理 GPU 利用率无法判断 Ray 能否分配资源。
3. 连续采样，按作业和请求规格比较新启动数、最老未启动请求的年龄及已启动请求的等待分布。CLI 结果可能截断，长时间观察要保留提交与启动事件。

对同一次尝试，若只知道提交时刻和启动时刻，两者之差还包含依赖等待等开销。能记录进入可调度状态的时刻时，从该时刻开始计时。仍未启动的请求也要单列，例如 B 已等 20 分钟而 A 的同规格请求每分钟都在启动，仅统计已启动任务的平均等待会漏掉 B。

## 4. 如何干预

- **提交太快**。用 `ray.wait` 限制单个生产者的在途请求数，缓解 [[task queue backlog]]。这能限制积压，无法保证其他作业拿到 GPU。
- **需要保留容量**。在作业入口限制并发、分池或设置租户配额，核对实际使用的队列系统。若一个作业必须同时拿到 8 卡，固定为两个作业各保留 4 卡可能让它永远无法启动。
- **大请求反复被小请求挤掉**。在支持预约的上层队列里，为大请求保留下一次足够的空闲窗口。只能在不推迟预约的前提下回填短任务。
- **验证修复**。固定请求形状和到达负载，复查 B 的启动次数、最长等待、全局吞吐与闲置资源，避免把等待转移给另一个作业。

> [!note] 公平分配的适用范围
> 单一资源可分割时，max-min 公平分配先均分，再把低需求者用不完的份额分给其他人。总量 8、需求 2 和 8 时，先各分 4，第一方只用 2，余下 2 转给第二方，最终为 2 和 6。多资源场景下，DRF 比较每个作业占各类集群资源比例中的最大值。例如占了 8 卡中的 4 卡、64 CPU 中的 8 个，主导份额为 50%。这些是分配模型。Ray 2.61.0 的公开 `ray.init` 接口未列出 `fairshare_enabled`，默认节点选择也没有承诺按 job 的 pending 数分配 GPU。

依据为 Ray 2.61.0 的 [ray.init 参数](https://docs.ray.io/en/latest/core/api/doc/ray.init.html)、[调度策略](https://docs.ray.io/en/latest/core/scheduling/index.html)、[State CLI](https://docs.ray.io/en/latest/ray-observability/reference/cli.html) 和 [ray.wait 背压示例](https://docs.ray.io/en/latest/core/patterns/limit-pending-tasks.html)。

---
相关: [[整体目录#7.8 Ray 调试与阻塞排查|工程问题]] | [[scheduling策略]] | [[resource request]] | [[placement group]] | [[actor deadlock]] | [[task queue backlog]] | [[policy training (PT)]] | [[rollout worker]] | object store
