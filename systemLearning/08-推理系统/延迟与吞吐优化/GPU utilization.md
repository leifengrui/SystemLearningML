# GPU utilization

> **所属章节**: [[整体目录#27. 延迟/吞吐优化|延迟与吞吐优化]]
> **所属模块**: [[整体目录#八、推理系统（Inference System）|08-推理系统]]
> **别名**: GPU utilization / GPU 利用率 / 算力利用率 / 带宽利用率

## 1. 先看“利用率”的分母

| 读数 | 实际含义 | 不能据此推断 |
|---|---|---|
| `nvidia-smi` 的 GPU-Util | 采样窗口内至少一个 kernel 正在执行的时间占比 | 有多少 SM 满载，或达到多少峰值 FLOP/s |
| `nvidia-smi` 的 Memory Utilization | 采样窗口内设备显存在读写的时间占比 | 已分配显存比例、实际带宽占峰值的比例 |
| 算力或带宽利用率 | 实测 FLOP/s 或字节/s 除以相应峰值，注明数据格式、稀疏性和内存层级 | 请求是否达标 |
| `--gpu-memory-utilization` | vLLM 单实例的设备显存预算比例 | 算力占用率、KV 独占比例 |

[NVIDIA SMI 指标定义](https://docs.nvidia.com/deploy/nvidia-smi/) 中前两项描述时间。小 kernel 连续执行也可能让 GPU-Util 接近 100%。判读 warp 驻留率和各流水线负载见 [[SM utilization]]。

## 2. 显存预算与 OOM

> [!note] 解答：gpu-memory-utilization 为何设 0.8/0.9 不设 1.0？为何 OOM 反而要降利用率？
> 先确认引擎版本和 KV 定容方式。下调比例通常会缩小自动确定的 KV 容量，给未计入预算的临时分配、共卡训练进程或后续权重同步留空间。代价是可同时驻留的 token 减少，可能引发更多抢占。若权重本身放不下、激活峰值过大或已手动指定 KV 字节数，单调低这个比例未必有用。

按 [vLLM v0.36.0 CacheConfig](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py) 和 [GPUWorker](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu_worker.py) 静态核对，未传比例时需要区分三条路径。

- **估算路径**。未指定时比例为 0.92。从实例预算减去权重、激活峰值等非 KV 内存及另计的 CUDA Graph 估计，余量用于 KV。以总显存 80 GiB、非 KV 与图合计 50 GiB 为例，显式设 0.9 时约剩 $80\times0.9-50=22$ GiB，改成 0.8 后约剩 14 GiB。可用块数还受对齐与布局影响。
- **可扩展 KV 路径**。启用时未指定比例解析为 1.0。利用设备虚拟内存预留地址范围，预热和图捕获后依据实测余量提交物理页。需核对后端、驱动和连接器支持，尤其留意其他进程随后才申请的显存。
- **显式容量**。`--kv-cache-memory-bytes` 直接指定每 GPU 的 KV 容量，覆盖按比例自动确定 KV 大小的逻辑。先检查最终生效的参数。

启动时显存读数很高，先区分已申请的池空间和正在使用的块。若启动直接失败，记录出错位置和当时可用显存。若只有长 prompt 或高并发才失败，复查批内 token 预算、并发、图捕获规格及其他进程的峰值。若池满但进程未 OOM，查 [[KV block manager]] 和抢占日志。

## 3. 算术强度和 Roofline

一个算子完成 $F$ FLOPs、跨 HBM 传输 $Q$ 字节，定义算术强度 $I=F/Q$。设相同精度下的峰值算力为 $P$、峰值带宽为 $W$。计算至少用时 $F/P$，传输至少用时 $Q/W$，总时间至少是两者中较大者。所以

$$
\frac{F}{T}\leq\min(P,WI),\qquad I_{\rm ridge}=P/W.
$$

两条上界在 $WI=P$ 处相交。低于交点时带宽上界更紧。实际还可能受算子形状、launch 和跨卡通信限制。

## 4. 为什么合批能摊薄权重读取

对 $X_{B\times d}W_{d\times d}$，每个输出要做 $d$ 次乘加，共约 $2Bd^2$ FLOPs。假设 BF16 权重从 HBM 读取一次，输入读一次，输出写一次，共 $2(d^2+2Bd)$ 字节。

$$
I\approx\frac{Bd}{d+2B}.
$$

$d=4096$ 时，$B=1$ 约 1 FLOP/Byte，$B=32$ 约 31.5 FLOP/Byte。增大 $B$ 时权重大小固定，输入、输出和各请求的 KV 读取仍会增长。这个例子只覆盖一个线性层。长上下文 decode 的注意力还需单独估算 KV 流量。prefill 往往有更多 token 行可供同时计算。

## 5. 用性能数据做选择

- GPU-Util 低且请求在排队，先看 [[torch profiler]] 时间线中的 CPU 调度、数据准备和同步空隙。
- GPU-Util 高、算力低，查 HBM 实测带宽、访存量和算子形状。若受权重流量限制，尝试合批或量化。若 KV 主导，先按上下文长度分组。
- 每次改动同时比较 [[TTFT与TPOT]]、[[P99延迟]] 和 [[goodput]]。吞吐增加时，某个请求仍可能等待更久。

---
相关: [[整体目录#27. 延迟/吞吐优化|延迟与吞吐优化]] | [[KV cache management]] | [[batching tradeoff]] | [[continuous batching]] | [[speculative decoding]] | [[torch profiler]]
