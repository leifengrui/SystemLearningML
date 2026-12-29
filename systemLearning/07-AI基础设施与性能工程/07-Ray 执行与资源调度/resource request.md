# resource request

> **所属章节**: [[整体目录#7.7 Ray 执行与资源调度|Ray 执行与资源调度]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: resource request / 资源声明 / resource requirement / num_gpus num_cpus
> **难度**: 中（需懂 [[remote function]] + 调度基础）


## 1. 一句话定义

**resource request** 是 Ray 中 task/actor 在 `@ray.remote(num_gpus=K, num_cpus=N, resources={...})` 声明的**资源需求**。调度器据此选择资源充足的节点，再由该节点的 worker 执行。资源数量是逻辑记账，不能保证进程实际使用量。

> [!note] 三句话定位
> - **是什么**：task/actor 声明的 GPU/CPU/自定义资源需求，调度器据此选择节点，再安排 worker 进程执行。
> - **为什么**：集群多任务争抢资源，需声明需求让调度器合理分配、不超额。
> - **关键认知**：`num_gpus` 是**逻辑声明**，支持 0.5 这样的分数配额，不能限制显存使用。


## 2. 为什么需要它（动机与背景）

### 2.1 集群资源争抢

一个 Ray 集群可能有：4-GPU 节点 × 8、CPU-only 节点 × 20。同时跑的任务：

- LLM 推理 task：需 1 GPU。
- 数据预处理 task：需 4 CPU、0 GPU。
- 训练 actor：需 8 GPU（整个节点）。

若无资源声明，调度器可能把 GPU task 调到 CPU 节点（跑不了）或把 8 个 GPU task 塞一个 4-GPU 节点（OOM）。resource request 让 task 携带"我需要什么"，调度器按可用资源分配。

### 2.2 防止超额调度

节点有 4 个逻辑 GPU 且这些资源空闲时，最多同时调度 4 个各申请 1 GPU 的 task。actor 占用及 placement group 预留也会影响可用量。逻辑资源可配置，节点报告值不一定等于物理卡数。 [Ray 资源文档](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html)

### 2.3 与 K8s 资源的对比

K8s 的 pod 资源声明（requests/limits）是粗粒度（pod 级、整个 pod 占用）。Ray 的 resource request 是**细粒度、动态**的：task 级（比 pod 小）、执行时占用、完成即释放。这让 Ray 适合**动态、细粒度**的 ML 工作负载（如 RLHF 的采样 task 短时占用 GPU）。


## 3. 核心概念详解

### 3.1 资源类型

| 资源 | 语法 | 说明 |
|---|---|---|
| GPU | `num_gpus=1` | GPU 卡数（可 fractional: 0.5） |
| CPU | `num_cpus=4` | CPU 核数（可 fractional: 0.5） |
| 内存 / 自定义 | `memory=16e9` / `resources={"special_hardware": 1}` | memory 为预定义逻辑资源，自定义资源使用专用名称 |

### 3.2 fractional GPU（分数 GPU）

```python
@ray.remote(num_gpus=0.5)
def f(x): ...   # 半个 GPU (2 个这样的 task 共占 1 GPU)
```

`num_gpus=0.5` 表示 task 用"半张 GPU"。Ray 记账：2 个 0.5-GPU task 可共享 1 GPU。这适合**显存够、算力共享**的场景（如小模型推理、MPS）。但注意：Ray 只做**记账**，不物理分割 GPU——两个 0.5 task 实际共享整张卡（可能争算力/显存），需应用层保证不超（如手动限显存）。

> [!warning] fractional GPU 不物理分割
> Ray 的 `num_gpus=0.5` 是调度记账（2 个 task 共占 1 GPU 配额），但物理上两个 task 共享整张卡。若两 task 各用满显存，仍会 OOM。fractional GPU 适合显存够、可共享的场景，不适合显存敏感的大模型。

### 3.3 资源原子性与调度

一个 task 需 `num_gpus=2` 时，必须找到有 ≥2 个空闲逻辑 GPU 的**单个节点**，不能跨节点拼 1+1。[[placement group]] 可为多个 task 或 actor 联合预留资源（见 §8.3）。

### 3.4 调度算法：bin packing vs spread

Ray 默认策略根据节点利用率和本地性选择可行节点，也可以显式使用 `SPREAD`。调度策略见 [[scheduling策略]]。 [Ray 调度文档](https://docs.ray.io/en/latest/ray-core/scheduling/index.html)

### 3.5 超额订阅（oversubscription）

`@ray.remote(num_gpus=0)` 不申请 GPU 配额。task 仍受 CPU 和其他资源及调度策略约束，可能被调度到 GPU 节点。


## 4. 数学原理 / 公式

### 4.1 资源约束（背包问题）

节点 $i$ 有总逻辑资源 $C_i = (G_i, V_i)$（GPU 数、CPU 数）。task $j$ 声明需求 $r_j = (g_j, v_j)$。调度需满足：

$$
\sum_{j \in \text{running on } i} g_j \le G_i, \quad \sum_{j \in \text{running on } i} v_j \le V_i \quad \forall i
$$

即每个节点的已分配逻辑资源不超过其容量；actor 和 placement group 预留资源也应计入。

> [!note] 调度复杂度
> 此模型用于理解容量约束。实际调度还受本地性、调度策略和资源预留影响。

### 4.2 碎片与反碎片

声明 4 个逻辑 GPU 的节点上已有 3 个 `num_gpus=1` task（用 3 GPU），剩 1 GPU。此时一个 `num_gpus=2` 的 task 无法用（需单节点有 ≥2 个可用逻辑 GPU），只能等或调度到其他节点。这是**碎片**问题。[[placement group]] 的 bundle 预留机制缓解（提前打包资源）。

### 4.3 利用率

集群逻辑 GPU 的占用比例（此式只计 task，未计 actor 和预留资源）：

$$
U = \frac{\sum_j g_j \cdot \mathbb{1}[\text{task } j \text{ running}]}{\sum_i G_i}
$$

该比例衡量声明的逻辑配额，不反映 GPU 实际计算利用率。布局影响碎片、局部性与故障域，效果取决于工作负载。


## 5. 代码示例（可选

### 5.1 纯 Python 模拟资源调度（bin packing）

```python
class Worker:
    def __init__(self, wid, gpus, cpus):
        self.wid = wid; self.gpus = gpus; self.cpus = cpus
        self.used_g = 0; self.used_c = 0
    def available(self, g, c):
        return (self.gpus - self.used_g) >= g and (self.cpus - self.used_c) >= c
    def allocate(self, g, c):
        if self.available(g, c): self.used_g += g; self.used_c += c; return True
        return False
    def release(self, g, c): self.used_g -= g; self.used_c -= c

class Scheduler:
    """模拟 Ray 调度: bin packing, 按 num_gpus/num_cpus 分配."""
    def __init__(self, workers): self.workers = workers
    def schedule(self, g, c):
        for w in self.workers:                    # first-fit (bin packing)
            if w.allocate(g, c): return w
        return None                                # 资源不足, task 排队

# 集群: W0=4GPU/8CPU, W1=2GPU/4CPU
ws = [Worker(0, 4, 8), Worker(1, 2, 4)]
sched = Scheduler(ws)
# 提交带资源声明的 task
tasks = [(1, 2, 'task1'), (2, 2, 'task2'), (1, 1, 'task3'),
         (1, 1, 'task4'), (1, 1, 'task5')]
for g, c, name in tasks:
    w = sched.schedule(g, c)
    if w: print(f'{name}: need {g}gpu/{c}cpu -> W{w.wid} (used {w.used_g}g/{w.used_c}c)')
    else: print(f'{name}: need {g}gpu/{c}cpu -> QUEUED (资源不足)')
# task1->W0(1g/2c) task2->W0(3g/4c) task3->W0(4g/5c, W0 满)
# task4->W1(1g/1c) task5->W1(2g/2c, W1 满)
```

### 5.2 fractional GPU 演示

```python
@ray.remote(num_gpus=0.5)
def infer(x): ...   # 0.5 GPU 配额
# 声明 4 个逻辑 GPU 的节点可同时跑 8 个 0.5-GPU task (记账), 物理共享需应用保证显存
```

### 5.3 真实 Ray API 对照

```python
# import ray; ray.init(num_gpus=4, num_cpus=8)
# @ray.remote(num_gpus=1, num_cpus=2)
# def forward(batch): ...          # 调度到有 ≥1 GPU ≥2 CPU 逻辑资源的节点
# refs = [forward.remote(b) for b in batches]   # 4 GPU 最多 4 个并行
```


## 6. 与其他知识点的关系

- **上游（依赖）**: [[remote function]]（resource request 作为 `@ray.remote` 参数）、Ray 调度器、节点逻辑资源上报。
- **下游（应用）**: [[placement group]]（资源预留/打包）、[[scheduling策略]]（bin packing/spread）、[[GPU绑定]]（物理绑定强化逻辑声明）、[[actor model]]/[[task model]]（两者都声明资源）。
- **对比 / 易混**:
  - **resource request vs 物理资源独占**：request 是逻辑记账（调度器记账不超额），不一定物理独占。fractional GPU（0.5）是记账共享，非物理分割。[[GPU绑定]] 才物理绑定。
  - **Ray resource request vs K8s requests/limits**：Ray 细粒度（task 级、动态）、K8s 粗粒度（pod 级、静态占用）。
  - **num_gpus vs 实际 GPU 利用率**：声明 `num_gpus=1` 不保证 task 真用满 GPU（可能只算一点），只保证调度配额。利用率看 [[GPU utilization]]。


## 7. 常见误区与易错点

> [!warning] 误区 1：以为 num_gpus 是物理独占
> 不是。`num_gpus=1` 是调度记账（节点声明 4 个逻辑 GPU 时，同类 task 的并发数量受配额约束），但资源声明用于逻辑调度。默认 accelerator 分配通过设备可见性限制进程，fractional（0.5）会共享设备，实际隔离还取决于节点配置和其他进程。

> [!warning] 误区 2：fractional GPU 能防 OOM
> 不能。`num_gpus=0.5` 只保证 2 个 task 共享 1 GPU 配额，不物理分割显存。若两 task 各加载大模型，显存仍超。fractional 适合显存富余的小 task，大模型应用整数 GPU 或显式管显存。

> [!warning] 误区 3：忘记声明资源导致调度错误
> `@ray.remote` 不带 `num_gpus` → task 当 CPU task 调度，可能跑到没有 GPU 的节点，无法用 GPU。GPU task 必须显式 `num_gpus=1`。

> [!warning] 误区 4：多 GPU task 跨节点
> `num_gpus=8` 的 task 必须找单个有 ≥8 个可用逻辑 GPU 的节点，不能把两个 4-GPU 节点拼成一个 task。跨节点的多个 task 或 actor 可以使用 [[placement group]] 的多 bundle。

> [!warning] 误区 5：忽略碎片
> 4-GPU 节点残留 1 GPU 空闲时，`num_gpus=2` task 用不了（需单节点有 ≥2 个可用逻辑 GPU），导致碎片浪费。placement group 预留缓解。


## 8. 延伸细节

### 8.1 自定义资源

`resources={"memory_large": 1}` 声明自定义资源。节点启动时 `ray start --resources='{"memory_large": 4}'` 上报。用于表达 GPU/CPU 之外的约束（如大内存节点、TPU、特殊硬件）。

### 8.2 RLHF 中的资源声明

- [[policy training (PT)]] 的 Learner actor：`@ray.remote(num_gpus=8)`（8 GPU 训练）。
- [[rollout worker]] 的 PolicyServer actor：`@ray.remote(num_gpus=1)`（1 GPU 推理）。
- 采样请求 task：`@ray.remote(num_gpus=0)`（不占额外 GPU，用 PolicyServer 的）或 `num_gpus=1`（独立 GPU task）。
- [[placement group]] 把 Learner + PolicyServer colocate（同节点，省权重传输）。

### 8.3 placement group 与资源预留

普通调度是"task 提交时找资源"，可能因碎片失败。[[placement group]] 的 bundle 是**预留**：提前打包一组资源（如 2 bundle × {4 GPU, 8 CPU}），bundle 内资源专用，task 调度到 bundle 不争抢。适合多 actor 联合放置（如训练 + 推理同节点）。

### 8.4 超额订阅与软约束

Ray 支持 `memory=1e9` 的内存逻辑资源声明，以及 `resources={"memory_large": 1}` 等自定义资源。它们参与调度，不能限制进程实际内存。`num_gpus=0` 的 task 也可在 GPU 节点上使用 CPU。

### 8.5 与 GPU 利用率的区别

`num_gpus=1` 是**调度配额**（保证不超额调度），不是**实际利用率**。task 声明 1 GPU 但可能只算 10% 时间（利用率低）。利用率看 [[GPU utilization]]（roofline、SM 占用）。资源声明解决"分多少"，利用率解决"用多狠"。

---
相关: [[整体目录#7.7 Ray 执行与资源调度|Ray基础]] | [[remote function]] | [[placement group]] | [[scheduling策略]] | [[GPU绑定]] | [[actor model]] | [[task model]] | [[policy training (PT)]] | [[rollout worker]] | [[GPU utilization]]
