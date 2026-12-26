# torch.compile

> **所属章节**: [[整体目录#51. torch.compile|torch.compile]]
> **所属模块**: [[整体目录#十四、PyTorch 内核与编译系统|14-PyTorch内核与编译系统]]
> **别名**: torch.compile / JIT 编译入口 / compile / 编译模式 / reduce-overhead / max-autotune / 编译开销
> **难度**: 中（需懂 [[Dispatcher]] + eager 模式 + [[kernel launch overhead]]）


## 1. 一句话定义

**`torch.compile`** 在运行时捕获可编译区域，并在输入与环境满足守卫条件（guards）时复用已编译代码。判断它是否有用，要分开测首次调用、稳定运行和真实输入分布下的重编译。

## 2. 为什么需要它（动机与背景）

### 2.2 三段编译流水线

默认后端下，[[TorchDynamo]] 从 Python 字节码捕获图并记录守卫，[[AOTAutograd]] 在训练中处理前向和反向图，[[Inductor]] 决定哪些操作融合、哪些调用现成算子库，并为支持的设备生成代码。融合可以减少 [[kernel launch overhead]] 和中间张量读写，收益取决于原来的瓶颈。

### 2.3 Inductor 模式

| `mode` | 适合验证的假设 |
|---|---|
| `default` | 先看默认编译能否带来稳定收益 |
| `reduce-overhead` | 对符合条件的 CUDA 图尝试重放，降低 Python 调用和提交开销，可能多占显存 |
| `max-autotune` | 给支持的算子更多时间搜索实现，GPU 上默认启用 CUDA Graphs |
| `max-autotune-no-cudagraphs` | 保留调优，关闭 CUDA Graphs，便于分离两种收益 |

## 3. 核心概念详解

### 3.1 基本用法

函数用 `compiled_f = torch.compile(f)`。模块可调用 `model.compile()`，它原地编译模块调用路径，继续使用 `model(x)`。若要导出供部署消费的图，需单独考虑 `torch.export`。

### 3.3 guard 与重编译

守卫可检查 shape、dtype、Python 常量等。仅当没有可匹配的缓存版本时才可能重编译。默认 `dynamic=None` 先尝试静态特化，检测到尺寸变化后尝试把变化的维度动态化。`True` 从一开始就尝试动态化，仍可能因约束而特化。`False` 始终特化尺寸。

### 3.4 graph break

[[graph break]] 发生在捕获过程中。默认模式允许拆成多段，中间回到 Python 执行。`fullgraph=True` 要求捕获为一张图，遇到断图会报错。后端编译失败也可能直接抛错。定位问题时先试 `backend="eager"` 检查 Dynamo 捕获，再试 `"aot_eager"` 检查 AOTAutograd，最后恢复 `"inductor"`。

### 3.8 编译缓存

Dynamo 的进程内缓存与 Inductor 的磁盘缓存分开管理。测试冷启动时可在新进程中用 `TORCHINDUCTOR_CACHE_DIR` 指定空目录，记录环境、形状序列和预热次数。只看 shape 无法判断缓存是否命中。

## 4. 数学原理 / 公式

### 4.2 编译开销 vs 运行收益

设一次性额外开销为 $C$，相同工作负载下每步净节省 $\Delta t=t_{eager}-t_{compiled}$。跑 $N$ 步累计净节省 $N\Delta t-C$。仅当 $\Delta t>0$ 时，达到收支平衡至少需要 $\lceil C/\Delta t\rceil$ 步。假设冷启动多用 12 秒，每步省 3 毫秒，需要 4000 步。若还会重编译，额外开销也要计入。

## 5. 代码示例（可选）

### 5.3 dynamic shape

下面用 CPU 和一个计数后端观察 Dynamo 对 [[dynamic shape]] 的处理。后端直接返回图的 Python 执行函数，只验证捕获与数值，不测 Inductor 性能。可设置 `TORCH_LOGS="recompiles,graph_breaks"` 查看原因。

```python
import torch

def run(dynamic):
    torch.compiler.reset()
    graphs = []

    def count_graph(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    @torch.compile(backend=count_graph, dynamic=dynamic, fullgraph=True)
    def double(x):
        return x * 2

    for length in (10, 20, 30, 10):
        x = torch.randn(length, 8)
        torch.testing.assert_close(double(x), x * 2)
    print(dynamic, len(graphs))

for setting in (False, None, True):
    run(setting)
```

本机 PyTorch 2.8.0 CPU 实测，False、None、True 分别捕获 3、2、1 张图，所有结果通过数值检查。默认设置下第三种长度复用了第二次捕获的动态图，具体次数可能随模型和版本变化。

## 6. 与其他知识点的关系

- 使用 [[Custom C++ CUDA Operator]] 时，检查算子是否注册、是否有可推导输出元数据的 FakeTensor 实现，以及训练所需的梯度公式。普通 PyTorch 操作的组合可先直接捕获。
- [[FSDP2]] 场景还要测通信和计算是否重叠。图数量、kernel 数量和端到端加速比是不同指标。

## 7. 常见误区与易错点

编译可能改变浮点运算次序。用相同输入和初始权重对比 eager 与编译后的输出、loss 和梯度，按精度与任务选容差。开启确定性算法也不保证两条路径逐位一致。做 GPU 计时时要处理异步执行，分别报冷启动和预热后的耗时。

## 8. 延伸细节

### 8.5 内容来源

[PyTorch 2.8 参数与模式](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html) · [PyTorch 2.16 API 对照](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) · [编译缓存配置](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html)

---
相关: [[torch.compile]] | [[TorchDynamo]] | [[AOTAutograd]] | [[Inductor]] | [[graph break]] | [[dynamic shape]] | [[fused kernel融合算子]] | [[kernel launch overhead]] | [[CUDA Graph与graph capture]] | [[Roofline模型]] | [[SM utilization]] | [[MFU与算术强度]] | [[Custom C++ CUDA Operator]] | [[训推不一致]] | [[Dispatcher]] | [[计算图]]
