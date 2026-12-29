# actor model

> **所属章节**: [[整体目录#7.7 Ray 执行与资源调度|Ray 执行与资源调度]]
> **所属模块**: [[整体目录#七、AI基础设施与性能工程|07-AI基础设施与性能工程]]
> **别名**: Ray actor / actor / 有状态远程对象
> **难度**: 中（需懂分布式编程 + [[remote function]]）


## 1. 一句话定义

**Ray actor** 是驻留在 worker 进程里的有状态对象。通过 handle 提交方法，模型、优化器或 replay buffer 可以跨调用保留。普通 [[task model]] 的 worker 也可能复用，但应用不能依赖下一次调用仍落到同一进程。

## 2. 调用顺序取决于执行模式

| 模式 | 同一时刻可执行的工作 | 顺序保证 |
|---|---|---|
| 同步单线程 | 一次执行一个方法 | 默认按**同一提交者**的提交顺序执行，启用乱序或发生任务重试时需另行处理 |
| 线程池 | 无异步方法且设置 `max_concurrency>1`，多个线程执行 | 不保证提交顺序，共享可变状态需同步 |
| 异步 actor | 定义了 `async def` 方法，协程可在 `await` 时交错 | 不保证提交顺序，等待期间状态可能改变 |

两个 worker 分别提交更新和读取时，即使 actor 单线程，也不能仅凭发送时间认定读取一定看见新值。训练端更新权重、[[rollout worker]] 开始采样之前，可以要求更新方法在安装完成后返回版本号，再由采样方法核对实际版本。

异步 actor 的 `max_concurrency` 限制并发调用数，Ray 2.61.0 文档给出的默认值为 1000。它不代表有 1000 个线程。在事件循环里用 `await ref` 等待结果，阻塞式 `ray.get` 或 `ray.wait` 会卡住其他协程，可能造成 [[actor deadlock]]。

## 3. 用版本号检查读取结果

下例依赖 Python 和 Ray，已检查语法，未启动 Ray。示例只演示版本检查，不执行真实模型同步。

```python
import ray
ray.init()

@ray.remote(num_cpus=1)
class Policy:
    def __init__(self):
        self.version = 0

    def publish(self, version):
        if version <= self.version:
            raise ValueError("version must increase")
        self.version = version
        return self.version

    def read(self, expected):
        if self.version != expected:
            raise RuntimeError("policy version changed")
        return self.version

actor = Policy.remote()
version = ray.get(actor.publish.remote(1))
ref = actor.read.remote(version)
ready, pending = ray.wait([ref], timeout=0)
print(ray.get(ref))  # 单提交者，无其他更新时输出 1
```

- **handle**（`actor`）用于继续提交方法。**ObjectRef**（`ref`）对应一次调用的返回值。`ray.wait` 默认可以阻塞，设置 `timeout=0` 才是立即查询。
- 顶层参数传 `ObjectRef` 时，Ray 通常在方法执行前解析出实际对象。可复用引用避开重复提交同一份大对象，但跨节点仍可能传输数据。[[训推分离]] 的 [[weight sync mechanism]] 还需处理权重安装和在途请求。
- 通过 [[resource request]] 声明 CPU、GPU，逻辑预留与硬件隔离需要分别验证。重启 actor 会重跑构造方法，恢复训练进度还需要持久化状态和重试去重。

## 4. 估算串行吞吐

若每次调用耗时固定为 $T$、请求始终充足且不做批处理，单个同步 actor 顺序完成 $N$ 个请求需 $NT$，吞吐为 $N/(NT)=1/T$。$K$ 个独立副本均匀分流且互不争用时，理想吞吐为 $K/T$。副本间不会自动共享或同步状态。

## 5. 纯 Python 模拟单提交者的顺序调用

下例用标准库队列演示单提交者的顺序处理。只模拟一次取回每个结果，不覆盖分布式传输、重试或多提交者的调度。

```python
import threading, queue, time

class ActorHandle:
    """模拟 Ray actor: 常驻对象 + 邮箱队列顺序执行 + 异步 future."""
    def __init__(self, cls, *args, **kwargs):
        self._obj = cls(*args, **kwargs)        # 状态常驻
        self._mailbox = queue.Queue()           # 方法调用队列
        self._results, self._rid = {}, 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    def _run(self):
        """actor 主循环: 顺序处理邮箱中的调用."""
        while True:
            call = self._mailbox.get()
            if call is None: break
            rid, method, args = call
            try:
                self._results[rid] = ('ok', getattr(self._obj, method)(*args))
            except Exception as e:
                self._results[rid] = ('err', e)
    def remote(self, method, *args):
        """异步提交方法调用, 返回 ref (ObjectRef)."""
        self._rid += 1
        self._mailbox.put((self._rid, method, args))
        return self._rid
    def get(self, ref):
        """阻塞取结果 (模拟 ray.get)."""
        while ref not in self._results: time.sleep(1e-4)
        status, res = self._results.pop(ref)
        if status == 'ok': return res
        raise res

def remote_actor(cls):
    """装饰器: 把 class 变成 actor 工厂 (模拟 @ray.remote)."""
    return lambda *a, **k: ActorHandle(cls, *a, **k)

# —— 使用 ——
@remote_actor
class Counter:
    def __init__(self): self.n = 0
    def inc(self): self.n += 1; return self.n
    def get(self): return self.n

a = Counter()              # 创建 actor (状态 n=0 常驻)
r1 = a.remote('inc')       # 异步: n->1
r2 = a.remote('inc')       # 异步: n->2 (顺序执行, 不会并发写)
r3 = a.remote('get')       # 异步: 取 n
print(a.get(r1), a.get(r2), a.get(r3))   # 1 2 2
# 关键: r1/r2/r3 顺序执行, 状态跨调用保持
```

依据为 Ray 2.61.0 的[执行顺序](https://docs.ray.io/en/latest/core/actors/task-orders.html)、[异步和线程模型](https://docs.ray.io/en/latest/core/actors/async_api.html)、[任务与 actor 选项](https://docs.ray.io/en/latest/core/api/doc/ray.remote.html)及 [ray.wait](https://docs.ray.io/en/latest/core/api/doc/ray.wait.html)。

---
相关: [[整体目录#7.7 Ray 执行与资源调度|Ray基础]] | [[task model]] | [[remote function]] | [[resource request]] | [[placement group]] | [[policy deployment (PD)]] | replay buffer
