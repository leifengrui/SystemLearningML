# INT8推理

> **所属章节**: [[整体目录#5.8 推理量化与低比特计算|推理量化与低比特计算]]
> **所属模块**: [[整体目录#五、推理系统|05-推理系统]]
> **别名**: INT8 推理 / W8A8 / weight-only int8 / W8A16 / int8 量化推理 / 8-bit 定点推理
> **难度**: 中高（需懂 [[数值类型与精度]] + [[memory bandwidth]] + [[Roofline模型]] + 激活 outlier + [[FP8量化方案]] 对照 + 量化基本式）
> **关联**: 本笔记讲 INT8 推理的**两种模式**（weight-only int8 vs W8A8）、激活量化的 outlier 难点与 SmoothQuant、int8 GEMM kernel 与 FP8 的关系；与 [[AWQ]] / [[GPTQ]]（int4 weight-only）互补，与 [[FP8量化方案]]（浮点 8-bit）对照，同属 [[整体目录#5.8 推理量化与低比特计算|量化]] 体系。


## 1. 一句话定义

**INT8 推理**用 8 位整数和配套的比例（scale）、零点（zero point）近似表示实数。以线性层为例，W8A16 只量化权重，W8A8 也量化参与矩阵乘的激活。

> [!note] 三句话定位
> - 看存储，整数、比例、零点和分组布局共同决定读回值。
> - 看计算，分别确认矩阵乘的输入、累加和输出类型。
> - 看收益，在相同负载和精度要求下量吞吐、时延与显存。量化后还要重分片时，先做 §5.3 的对照。

## 2. 为什么需要它（动机与背景）

### 2.1 两种瓶颈，两种 int8 模式

设 $X$ 有 $M$ 行，线性层权重 $W$ 形状为 $K\times N$。矩阵乘约需 $2MKN$ 次运算。假设 BF16 权重只从显存读一次，且只计这 $2KN$ 字节，算术强度约为 $M$ FLOP/字节。小批量 decode 的权重复用少，可先测试 W8A16。prefill 或大批量时同一组权重服务更多行，若矩阵乘受算力限制，可测试 W8A8。

实际还要读写激活、KV，可能有跨卡通信。长上下文 decode 的瓶颈也可能在注意力，先用 [[Roofline模型]] 判断，再按 [[TTFT与TPOT]] 验证。

### 2.2 激活量化的难点：outlier

少数通道的大值会撑大整块的量化步长，使小值舍入到零。收窄量化范围又会截断大值。先查异常值集中在哪些 token 和通道，再选分组轴。

### 2.3 INT8 vs FP8

INT8 在同一比例下等距表示实数，[[FP8量化方案]] 借助指数改变间距。两者都可能需要缩放，编码、比例含义和支持的内核各有区别。

## 3. 核心概念详解

### 3.1 weight-only int8（W8A16）

FP16/BF16 权重每个元素 2 字节，INT8 整数部分每个元素 1 字节，另计比例、零点、填充和对齐。激活保留 16 位。常见实现边读取边反量化，再做浮点矩阵乘。若先在显存写出整份浮点权重再读回，额外流量可能抵消收益。

### 3.2 W8A8（权重+激活都 int8）

权重可离线量化。激活用静态比例时，通常用代表性样本校准。用动态比例时，推理中根据当前输入算比例，需计入归约和转换开销。部分层仍可保留高精度。

### 3.3 激活 outlier 与应对

- **逐 token** 给 $X$ 的每一行独立比例，隔离不同行的幅值差异。**逐输出通道** 给 $W$ 的每一列独立比例。
- 若异常值常出现在同一个输入通道，逐行缩放仍会损伤同一行里的小值。可用 SmoothQuant 调整通道幅值，或保留部分通道为高精度，比较精度和额外开销。

### 3.4 INT8 GEMM（int8 矩阵乘）

常见路径用两个 INT8 输入、INT32 累加，再按比例转到浮点或重新量化。内核对布局、对齐、累加类型和后处理有约束，需逐项核对。§5.1 用 CPU 验证数值关系。

### 3.5 与 FP8 的关系

| 要核对的项 | INT8 | FP8 |
|---|---|---|
| 表示 | 整数配合比例和零点 | 如 E4M3、E5M2，指数和尾数位数不同 |
| 主要误差 | 舍入、饱和，步长受同组极值影响 | 有限尾数与指数范围，仍可能下溢或溢出 |
| 部署 | 查有符号性、分组轴、零点与内核 | 查具体编码、缩放约定与内核 |

## 4. 数学原理 / 公式

### 4.1 int8 量化基本式（asymmetric，带 zero point）

选整数范围 $[q_{\min},q_{\max}]$，INT8 可取 $[-128,127]$，UINT8 可取 $[0,255]$。令 $a=\min(0,x_{\min})$、$b=\max(0,x_{\max})$，以下 $\operatorname{clip}$ 均限制到所选整数范围。对 $b>a$ 的块，一种仿射量化规则是

$$
s=\frac{b-a}{q_{\max}-q_{\min}},\qquad
z=\operatorname{clip}\!\left(q_{\min}-\operatorname{round}(a/s)\right).
$$

$$
q=\operatorname{clip}\!\left(\operatorname{round}(x/s)+z\right),\qquad
\hat x=(q-z)s.
$$

例如 $s=0.1,z=5,q=8$ 时读回 $0.3$。§5 改用对称窄范围 $[-127,127]$，取 $z=0$、$s=\max|x|/127$。全零块约定 $s=1,z=0$，避免除零。

### 4.2 W8A8 GEMM 的 scale 缩放

若激活第 $i$ 行用 $s^X_i$，权重第 $j$ 列用 $s^W_j$，两者零点均为零，比例在归约维 $k$ 上不变，可以先做整数点积，再乘比例。

$$
\hat Y_{ij}=s^X_i s^W_j\sum_{k=1}^{K}q^X_{ik}q^W_{kj}.
$$

比例形状为 `[M, 1]` 和 `[1, N]`，相乘得到 `[M, N]`。若零点非零，点积中要分别扣除对应零点或做等价修正。若比例沿 $K$ 分组变化，需把每组的部分和乘对应比例后再相加。重分片时也要保持这种对应关系。

### 4.3 per-tensor vs per-token 的 outlier 误差

两行激活为 $(1,1000)$、$(1,2)$。共用 $s=1000/127$ 时，1 和 2 均舍入到 0。逐行缩放后，第二行用 $2/127$，整数为 64、127，但第一行的 1 仍会丢失。

### 4.4 SmoothQuant 的迁移推导

给每个输入通道一个正因子，组成对角矩阵 $S$。在实数运算下，

$$
XW=(XS^{-1})(SW).
$$

把 $X$ 一列除以较大因子，同时把 $W$ 对应行乘上该因子，可压低该列激活的峰值。量化后两端都有误差，需用校准数据选择因子，再用独立样本验证。可与 [[AWQ]] 的通道缩放目标对照。

## 5. 代码示例（可选）

### 5.1 手写 weight-only int8 vs W8A8 + per-token 量化对比

PyTorch CPU 示例。保留激活 $X$ 的形状 `[n, d_in]`，权重 $W$ 为 `[d_in, d_out]`。每个激活行有一个比例，每个权重列有一个比例，二者相乘时广播到 `[n, d_out]`。用整型矩阵乘模拟累加，再与先反量化、后浮点乘的结果比较。这里不测低精度内核吞吐。

```python
import torch

def quant_int8_sym(x, dim):
    peak = x.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale

def gemm_int8_w8a8(x, w):
    xi, dx = quant_int8_sym(x, dim=1)  # [n, d_in] 和 [n, 1]
    wi, dw = quant_int8_sym(w, dim=0)  # [d_in, d_out] 和 [1, d_out]
    acc = xi.int() @ wi.int()
    y = acc.float() * (dx * dw)
    ref = (xi.float() * dx) @ (wi.float() * dw)
    torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)
    return y

def gemm_weightonly_int8(x, w):
    wi, dw = quant_int8_sym(w, dim=0)
    # 模拟输入按 FP16 存储，用 FP32 计算便于对照
    return x.half().float() @ (wi.float() * dw)

torch.manual_seed(0)
n, d_in, d_out = 16, 128, 64
w = torch.randn(d_in, d_out) * 0.05
x = torch.randn(n, d_in)
x[:, ::64] *= 20
x[0, :] = 0   # 检查全零行
w[:, 0] = 0   # 检查全零列
for fn in (gemm_int8_w8a8, gemm_weightonly_int8):
    y = fn(x, w)
    assert y.shape == (n, d_out) and torch.isfinite(y).all()
    assert (y[0] == 0).all() and (y[:, 0] == 0).all()
    print(fn.__name__, "MSE", (y - x @ w).square().mean().item())
```

### 5.2 vLLM / TRT-LLM INT8 配置

部署前先读模型的量化配置和各层实际加载的权重。W8A16 要确认权重的整数类型、比例和分组轴，W8A8 还要确认激活比例是运行时计算还是离线校准。FP8 和 INT8 编码不同，不能用 FP8 选项验证 INT8。转换时要从产物中确认实际应用了哪些变换，单独指定 W8A8 也不代表执行了 SmoothQuant。

### 5.3 先量化还是先重分片

在 [[RL权重同步]] 中，训练侧和生成侧可能采用不同的张量并行布局。想在传输前量化以减少字节数，先画出源量化块和目标分片，再检查目标内核读哪一份比例。下面是教学例子，代码只依赖 Python 标准库。

#### 把同一行权重切成两片

用一维权重 $w=[1,2,100,120]$。为方便手算，规定每个块单独选对称量化比例，$s=\max |w|/127$，全零块取 $s=1$。用最近整数 $q=\operatorname{round}(w/s)$ 存储，读回 $\hat w=qs$。这是一个简化的 INT8 演示，内核实际支持的轴、块长和打包格式需另核对。参见 [TensorRT 量化类型说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html)。

| 操作 | 左片的 scale | 左片整数 | 左片读回值 |
|---|---:|---|---|
| 四个数共用一块，量化后切片 | $120/127$ | 1、2 | 约 0.945、1.890 |
| 先切两片，每片独立量化 | $2/127$ | 64、127 | 约 1.008、2.000 |

两个结果都符合各自的规则。若把第一行的整数直接交给第二行的比例，左片会读成约 0.016、0.031。**重排整数时必须一起维护它们与 scale 的对应关系。**

```python
def pack(block):
    scale = max(map(abs, block)) / 127 or 1.0
    return [round(x / scale) for x in block], scale

def unpack(q, scale):
    return [x * scale for x in q]

weights = [1, 2, 100, 120]
q, shared = pack(weights)
left, local = pack(weights[:2])
assert q[:2] == [1, 2] and left == [64, 127]
assert unpack(q[:2], shared) + unpack(q[2:], shared) == unpack(q, shared)
assert unpack(q[:2], shared) != unpack(left, local)
assert max(unpack(q[:2], local)) < 0.032
assert unpack(*pack([0, 0])) == [0, 0]
```

#### 三种工程选择

1. **训练侧先量化，按块搬运**。源端能构造完整目标块，目标布局只做对应块的置换或复制时，可以一起传整数、比例和布局元数据。若源端只持有半块，需要先确定是否能跨 rank 取得同一比例。
2. **先重分片，生成侧再量化**。聚合成目标层和目标分片后再按目标布局量化，块边界容易核对。代价可能是更多传输字节及生成侧临时缓冲。
3. **源块横跨目标切分点**。若内核接受，拆分整数并把同一比例复制到各片。若目标强制另一套块划分，要么在高精度权重上重排再量化，要么承担再次量化带来的误差。先验证转置、拼接、填充与 scale 的排列。

以 1,024 个 BF16 元素为例，忽略对齐和协议开销时原始负载 2,048 字节。每 128 个元素一个 FP32 比例，INT8 负载为 $1024+8×4=1056$ 字节，只算字节约为原来的 51.6%。若重分片要复制数据、另做通信或量化未能与其他工作重叠，端到端时间不会按这个比例变化。

#### 怎样验收一次发布

- **布局**。给每个源张量标出全局坐标、切分轴、版本和量化块 ID。检查目标覆盖完整、无意外重复、比例和分片对应，不能只比较总字节数。
- **数值**。先用同一量化规则的单机结果作对照，再与原始高精度权重比较。前者抓布局错误，后者衡量数值损失。量化后字节不同本身不足以证明传错版。
- **模型**。固定输入、版本和采样参数，比较有效位置的 logits、选中 token 的 logprob 及差异分位数。若生成使用低精度，训练用高精度重算，回到 [[rollout train reference logprob一致性]] 分开查行为分布和优化分母。
- **时间**。拆开记录打包、发送、接收、重排、加载和各副本首次对外生效的时间。验收点见 [[RL权重同步]]。只有真实设备对照实验才能给出性能结论。

**自测**。目标 TP 从 2 变 4，何时能原样复用已有 scale？画出全局块与新分片的交集，确认每个目标元素能否找到原比例，以及内核是否接受该布局，再回答。

## 6. 与其他知识点的关系

先用 [[数值类型与精度]] 核对表示，再查 [[model runner]] 和 [[fused kernel融合算子]] 实际执行的路径。涉及 [[Tensor Parallel]] 切分时，按 §5.3 验证目标分片。对照 [[AWQ]]、[[GPTQ]]、[[FP4与低比特]] 时，分别记录位宽、分组与计算精度。

### weight-only int8 vs W8A8 对比表

| 维度 | weight-only int8 (W8A16) | W8A8 |
|---|---|---|
| 激活 | FP16/BF16 | 参与目标矩阵乘的激活为 INT8 |
| 常见计算 | 反量化权重后做浮点乘 | 整数乘加后缩放 |
| 优先测试条件 | 读取权重占时高 | 矩阵乘占时高且有匹配内核 |
| 额外检查 | 反量化是否融合、临时显存 | 激活校准或动态缩放、异常值误差 |

## 7. 常见误区与易错点

> [!warning] 误区 1：int8 推理一定省算力
> 线性层乘加次数不变。权重字节数、硬件峰值和端到端耗时是三个不同指标。

> [!warning] 误区 2：INT8 和 FP8 等价
> 同样 8 位，直接换解释方式会改变读回值。要核对编码和比例。

> [!warning] 误区 3：W8A8 不需校准激活
> 静态比例要验证校准集的代表性。动态比例可现场计算，若另做 SmoothQuant，仍需考虑其离线统计。

> [!warning] 误区 4：per-tensor 够 W8A8
> 用 §4.3 的例子检查同组小值损失，再看任务指标能否接受。

> [!warning] 误区 5：int8 GEMM 输出 int8
> 输出由内核和后处理决定。INT32 累加、浮点输出、再量化为 INT8 是不同环节。

> [!tip] 实践：按负载比较候选方案
> 固定输入与输出长度、并发和质量门槛，再比较 W8A16、W8A8 与 FP8 的峰值显存、首 token 时延、逐 token 时延和 [[sampling throughput]]。

> [!tip] 实践：KV cache 也可 int8
> KV 存储类型单独配置。除了 [[KV block manager]] 的块占用，还要检查长上下文质量与注意力内核开销。

## 8. 延伸细节

### 8.1 W4A8（int4 权重 + int8 激活）混合

此处指 4 位整数权重和 8 位整数激活。可能先解包权重再做整数乘加。核对打包顺序、分组比例和实际内核，尤其关注解包成本与精度。

### 8.2 硬件 INT8 Tensor Core 算力（参考）

[NVIDIA A100 80GB 规格](https://www.nvidia.com/en-us/data-center/a100/)列出稠密 INT8 峰值 624 TOPS、BF16 峰值 312 TFLOPS。[H100 SXM 规格](https://www.nvidia.com/en-us/data-center/h100/)中的 3,958 TOPS 和 1,979 TFLOPS 均带稀疏条件。比较时要统一设备型号、稀疏条件和运算计数口径。峰值无法直接换算成每秒生成的 token 数。

### 8.3 内容来源

- [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) 说明整数范围、舍入和量化粒度。[SmoothQuant（Xiao 等，2022）](https://arxiv.org/abs/2211.10438)给出通道缩放方法。
- [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) 可查 `cublasGemmEx` 的输入与累加类型。[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/features/quantization.html)、[vLLM](https://docs.vllm.ai/en/stable/features/quantization/) 与 [LLM Compressor 的 W8A8 示例](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w8a8_int8/)用于核对量化方案和部署条件。

---
相关: [[整体目录#5.8 推理量化与低比特计算|量化]] | [[AWQ]] | [[GPTQ]] | [[FP4与低比特]] | [[FP8量化方案]] | [[数值类型与精度]] | [[mixed precision training]] | [[memory bandwidth]] | [[Roofline模型]] | [[新模型接入]] | [[model runner]] | [[Tensor Parallel]] | [[fused kernel融合算子]] | [[sampling throughput]] | [[loss scaling]] | [[KV block manager]]
