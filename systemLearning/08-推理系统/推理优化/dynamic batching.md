# dynamic batching

> **所属章节**: [[整体目录#25. 推理优化|推理优化]]
> **所属模块**: [[整体目录#八、推理系统（Inference System）|08-推理系统]]
> **别名** 动态批处理 / 请求级凑批 / Triton dynamic batcher

## 1. 单个请求能算，为什么还要等

**动态凑批**在实例可执行时把形状和配置兼容的请求组成一次模型调用。这里以 NVIDIA Triton 的无状态模型为例。生成模型还可在每轮重新选择活跃请求，见 [[continuous batching]]。

> [!note] 解答：为什么攒成一个 batch 一起前向？一个请求不能前向吗？
> 支持 batch size 1 的模型可以直接处理一个请求。设每条只有一个样本，一次执行 $B$ 条耗时 $T(B)$ 秒，持续有积压、忽略其他开销时，单实例处理能力为 $B/T(B)$ 请求每秒。与依次执行 $B$ 次相比，只有 $T(B)<B\,T(1)$ 才节省执行时间。首个请求还可能多等一段凑批时间。
>
> 例如单条 2 ms、四条合批 5 ms，单实例执行能力从 $1/0.002=500$ 到 $4/0.005=800$ req/s。但首条若另等 1 ms，响应耗时就从 2 增至 6 ms。数字仅用于算例。

> [!note] 解答：矩阵相乘时，行数增大，计算变多而显存固定吗？
> 对 $X_{m\times d}W_{d\times d}$，权重有 $d^2$ 个元素，输入和输出各有 $md$ 个元素。每行都与同一份权重相乘，约需 $2md^2$ FLOPs。增加行数可摊薄读取权重的代价，但激活、工作区和各请求的 KV 仍要另算。实际 HBM 流量取决于分块和缓存。
>
> 行数是参与计算的 token 数。一个长提示做 prefill 也能提供很多行，常规 decode 时多个请求可各提供一行。见 [[GPU utilization]] 的算术强度推导。

## 2. Triton 什么时候发批

以下为 `config.pbtxt` 片段，假设后端支持批处理。字段按 [Triton Batchers 文档](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) 核对。

```protobuf
max_batch_size: 4
dynamic_batching {
  max_queue_delay_microseconds: 1000
  default_queue_policy {
    max_queue_size: 64
  }
}
```

- `max_batch_size` 限制一次执行的样本数。若两个请求各带两个样本，一次就能装满 4。
- `max_queue_delay_microseconds` 控制为等更多兼容请求允许额外延迟多久。实例一直忙时，总排队时间可能超过它。默认不为凑批额外延迟，仍可合并已经排队的请求。
- `max_queue_size` 限制队列中的请求数。达到容量影响新请求能否入队，**不需要排到 64 条才发批**。单个请求超时另看 queue policy。
- `preferred_batch_size` 指特定执行大小的偏好。只有实测某些大小明显更高效时再设置，例如后端有专用的优化配置。

## 3. 看一条队列

设实例空闲，所有请求各带一个兼容样本，未设偏好大小。A、B、C 分别在 0、300、700 μs 到达。若 D 在 900 μs 到达，系统可立即发四条。若 D 直到 1200 μs 才来，可在首条等到约 1000 μs 时先发三条。此时 D 还要等实例可用。

低流量时先对比零延迟和小延迟配置，记录实际 batch 分布、排队 P99 和执行时间。高流量时若队列已持续积压而批次仍小，检查输入形状、优先级、实例分流和单请求样本数。若批次已满且队列仍增长，继续扩大队列只会容纳更多等待者。容量测试见 [[batching tradeoff]]。

---
相关: [[整体目录#25. 推理优化|推理优化]] | [[continuous batching]] | [[batching tradeoff]] | [[GPU utilization]]
