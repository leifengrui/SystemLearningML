# goodput

> **所属章节**: [[整体目录#78. 推理性能指标|推理性能指标]]
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: goodput / 有效吞吐 / SLO 约束吞吐 / goodput throughput / 有效 QPS
> **难度**: 中（需懂 [[TTFT与TPOT]]、[[ITL]]、[[P99延迟]]、[[batching tradeoff]]、[[continuous batching的调度实现]]）


## 1. 一句话定义

**goodput（有效吞吐）**在指定时间窗内统计满足服务目标的有效请求数或 token 数。请求 goodput 等于达标完成请求数除以时间。token goodput 需要逐请求累计达标请求的输出 token。

> [!note] 统计口径（全文适用）
> - **请求 goodput**（req/s）与 **token goodput**（token/s）是两个量纲：只有请求吞吐与请求违规比例能直接相乘；token 长度与是否违规相关时，token goodput 必须逐请求统计（见 §1 例子）。
> - **SLO 是分布约束**（如 P99 TTFT < 2s），工程上转化为**逐请求阈值判定**；两者不可混写。
> - **Little 定律**只在稳态、守恒系统的平均量意义下成立，用于容量量级估算，不能直接当作 SLO 下的最大容量公式。

### 同一工作负载如何比较

固定压测时间窗、到达过程、并发、输入和输出长度分布、采样参数与失败处理。分别统计请求吞吐、输出 token/s、TTFT 和 TPOT 的分位数，以及每个请求是否满足约定的阈值。

例如 10 秒完成两条请求，一条输出 10 token 且达标，另一条输出 90 token 且超时。请求吞吐为 0.2 req/s，请求 goodput 为 0.1 req/s；总吞吐为 10 token/s，达标 token goodput 为 1 token/s。乘以请求达标率得到 5 token/s，无法反映上述逐请求统计。比较成本时另记 GPU 数、测量时长和资源单价，并说明采用的计费单位。相关指标见 [[TTFT与TPOT]]、[[P99延迟]]、[[batching tradeoff]]。

## 2. 为什么需要它（动机与背景）

### 2.1 单 throughput 会骗人

只看 throughput（token/s 或 req/s）会误判：增大 batch→throughput 涨→看着"性能更好"。但 batch 大→TPOT 涨（见 [[TTFT与TPOT]]）、P99 涨（见 [[P99延迟]]）→SLO 违反率涨→那些超 SLO 的请求**用户体验崩**（卡顿/超时）。这部分"吐出来但违反 SLO"的吞吐是**无效**的——用户不满意、不算达标。单 throughput 把它们也算进去→虚高。

```
B=16:   请求吞吐 50 req/s, violation=1%   -> 请求 goodput=49.5 req/s
B=64:   请求吞吐 120 req/s, violation=30% -> 请求 goodput=84 req/s   (吞吐涨2.4倍, goodput 只涨1.7倍)
B=256:  请求吞吐 150 req/s, violation=60% -> 请求 goodput=60 req/s   (吞吐涨, goodput 反降!)
  -> 单 throughput 看不出 B=256 已崩, goodput 暴露
```

（数字为示意。）注意 token goodput 不能由 token/s × 请求达标率直接得出——token 口径需逐请求累计达标请求的输出 token（见 §1 例子与 3.1）。

### 2.2 batching tradeoff 的核心矛盾

[[batching tradeoff]]：batch 大→权重读取摊销→单 token 成本降→throughput↑；但 batch 大→KV 读量大→TPOT↑→P99↑→violation↑。throughput 与 violation 同向涨，**请求 goodput = 请求吞吐 × (1 - violation_rate)**（同口径相乘）在中间有**最大值**。goodput 是这个 tradeoff 的**优化目标**——不是 throughput 也不是延迟，而是"满足 SLO 的吞吐"。找使 goodput 最大的 batch $B^*$ 是推理引擎调度核心。

### 2.3 SLO 是硬约束，违反不算数

生产 LLM 服务有 SLO（如 P99 TTFT < 2s、P99 ITL < 200ms，均为**分布约束**）。违反 SLO 的请求=体验不达标=不算有效产出（可能被客户端重试/超时/差评）。goodput 把这部分扣掉，反映"真正满足用户的有效吞吐"。是服务级 KPI，不是硬件级吞吐。

### 2.4 容量规划的依据

集群扩容决策不能按 throughput（会过估，含违反 SLO 的），要按 goodput（实际有效产出）。给定目标 goodput + SLO→反推所需 GPU 数、batch 上限、KV 预留。是 [[PD分离]] 池配比的依据（prefill 池保 TTFT SLO、decode 池保 TPOT/ITL SLO，合起来最大化 goodput）。


## 3. 核心概念详解

### 3.1 goodput 公式

$$\text{请求 goodput} = \text{请求吞吐} \times (1 - \text{violation\_rate})$$

- **请求吞吐**：完成请求数 / 时间（req/s），不问 SLO。
- **violation_rate**：违反**逐请求阈值**的请求占比（如 TTFT > 2s 或 max(ITL) > 200ms 的请求占比）。
- **(1 - violation_rate)**：请求达标率。
- **请求 goodput**：达标请求数 / 时间（req/s）。同计数单位相乘，公式严格成立。

> [!note] token 口径不能直接相乘
> **token goodput = 达标请求累计输出 token / 时间**，需逐请求统计。仅当"是否达标"与输出长度基本无关时，token goodput ≈ token 吞吐 × 请求达标率；否则该近似有偏（§1 例子即反例）。

### 3.2 violation 的定义

violation 由 SLO 阈值定义，常见形式：

```
SLO (示例, 均为分布约束):
  P99 TTFT < 2s      (见 [[TTFT与TPOT]])
  P99 ITL  < 200ms   (见 [[ITL]])

violation 判定 (逐请求, 工程实现):
  请求 r 违反 ⟺ r.TTFT > 2s OR max(r.ITLs) > 200ms OR r.TPOT > 100ms
  violation_rate = 违反请求数 / 总请求数
  TTFT/ITL 分量满足 P99 SLO ⟺ 对应 violation_rate ≤ 1%
```

> [!note] 分布约束与逐请求判定的关系
> P99 是分布统计量（"99% 请求低于此值"），不是单个请求的判定。工程实现用逐请求阈值判定，取判定阈值 = P99 SLO 值时，violation_rate ≤ 1% 与 P99 SLO 等价。两者不可混写：不能把"P99 TPOT < 100ms"直接当作"每个请求 TPOT < 100ms"（后者严得多）。详见 [[P99延迟]]。

### 3.3 batching tradeoff 下的 goodput 曲线

```
goodput
  ^
  |           goodput = throughput × (1 - violation)
  |          /\
  |        /    \          <- goodput 先升 (throughput 主导) 后降 (violation 主导)
  |      /        \           顶点 = 最优 batch B*
  |    /            \
  |  /                \
  |/____________________\_______> batch size B
  0                    B*
     throughput (↗)  ^  violation (↗)
     (throughput 涨, violation 也涨, goodput 取平衡)
```

- $B$ 小：throughput 低（摊销差），violation 低（延迟低）→goodput 受 throughput 限。
- $B$ 大：throughput 高，violation 高（延迟高）→goodput 受 violation 限。
- $B^*$：goodput 最大点，是 [[batching tradeoff]] 的最优解。

### 3.4 throughput vs goodput 对比表

| 维度 | throughput | goodput |
|---|---|---|
| 定义 | 原始吞吐（req/s 或 token/s） | 满足 SLO 的有效吞吐（请求/token 两种口径，见 3.1） |
| 公式 | 完成数 / 时间 | 请求口径：请求吞吐 × (1−violation_rate)；token 口径：逐请求累计达标 token |
| 看 SLO | 不看 | 扣违反 SLO 的部分 |
| 受 batch 影响 | 随 $B$ 增单调升（摊销） | 先升后降（violation 后主导） |
| 优化目标 | 否（会过估） | **是**（终极目标） |
| 体感 | 不反映用户满意 | 反映满足 SLO 的有效产出 |
| 用途 | 硬件峰值 benchmark | 生产服务 KPI、容量规划 |

### 3.5 Little's Law 与 goodput

Little's Law：$L = \lambda W$（系统内平均并发 $L$ = 到达率 $\lambda$ × 平均驻留 $W$）。在 LLM serving：

- $L$：在飞请求数（并发）。
- $\lambda$：到达率（req/s）。
- $W$：平均端到端延迟（含 TTFT + decode 全程）。

若并发受 KV cache 容量限制（$L \le L_{\max}$），且以**平均**驻留 $W \le W_{\text{SLO}}$ 为延迟约束，可估算稳态下可支撑的到达率量级：

$$\hat{\lambda} = \frac{L_{\max}}{W_{\text{SLO}}}$$

适用条件：系统处于稳态（到达率 = 离开率）、守恒（不丢请求）、$W$ 取平均而非分位。这是**估算**而非硬上界——若 SLO 定义在 P99 尾部，需在平均量估算上另留余量。若实际 $\lambda$ 超过系统能力→排队→$W$ 涨→violation 涨→goodput 降。

### 3.6 violation 与 P99/ITL/TTFT 的关系

violation_rate 由 SLO 阈值（常取 P99 分位值）对应的**逐请求判定**统计，作用于 [[TTFT与TPOT]]（TTFT）与 [[ITL]]（ITL）：SLO 越严→violation_rate 越高→goodput 越低；preempt/swap/调度抖动→分位延迟涨→violation 涨（见 8.2）。


## 4. 数学原理 / 公式

### 4.1 goodput 定义

请求口径（严格成立，见 3.1）：

$$\text{请求 goodput} = \text{请求吞吐} \times (1 - \text{violation\_rate})$$

decode 的 token 吞吐随 batch $B$ 展开：

$$\text{throughput}(B) = \frac{B}{\text{TPOT}(B)}$$

当"是否达标"与输出长度基本无关时，token goodput 可近似为：

$$\text{token goodput}(B) \approx \frac{B}{\text{TPOT}(B)} \times (1 - \text{violation}(B))$$

其中 violation(B) 是**请求级**违规比例。若长度与违规相关，须逐请求统计（见 §1）。下文用该近似式分析 batching tradeoff 的极值。

### 4.2 batching tradeoff 的 goodput 极值

由 [[TTFT与TPOT]] 4.4，memory-bound 时：

$$\text{TPOT}(B) \approx \frac{\text{weight\_bytes} + B \cdot \text{kv\_read}}{\text{HBM\_BW}}$$

throughput：

$$\text{throughput}(B) = \frac{B}{\text{TPOT}(B)} = \frac{B \cdot \text{HBM\_BW}}{\text{weight\_bytes} + B \cdot \text{kv\_read}}$$

- $B$ 小：分母 weight 主导，throughput $\approx B \cdot \text{HBM\_BW}/\text{weight}$（线性涨）。
- $B$ 大：分母 KV 主导，throughput $\approx \text{HBM\_BW}/\text{kv\_read}$（饱和）。

violation 随 $B$ 升——TPOT 涨→超逐请求阈值的请求占比涨。设：

$$\text{violation}(B) = f(\text{TPOT}(B), \dots)$$

即 violation 为 TPOT 等指标超阈值的**请求占比**，随 TPOT 单调升。token goodput ≈ throughput × (1 - violation)（4.1 近似）：

- $B$ 小：throughput 涨快、violation 涨慢→goodput 升。
- $B$ 大：throughput 饱和、violation 涨快→goodput 降。
- 极值 $B^*$：$\frac{d}{dB}\text{goodput}(B) = 0$。

> [!note] 推导直觉
> goodput 是 throughput（随 $B$ 升）与 (1-violation)（随 $B$ 降）的乘积，一升一降→中间有峰。$B^*$ 是乘积最大点。这是 [[batching tradeoff]] 的数学本质：吞吐与延迟（SLO 违反）的平衡。

### 4.3 Little's Law 推导

稳态系统（到达率 = 离开率 $\lambda$），平均驻留 $W$，系统内并发 $L$。Little's Law：

$$L = \lambda W$$

> [!note] 推导直觉
> 想象系统是管道：每秒进 $\lambda$ 个请求，每个驻留 $W$ 秒，则管道内同时有 $\lambda W$ 个。是守恒律，对任何分布成立。

LLM serving 中 $L$ 受 KV cache 容量限（见 [[KV block manager]]）：

$$L_{\max} = \frac{\text{KV\_cache\_total\_blocks}}{\text{avg\_blocks\_per\_req}}$$

若以平均驻留 $W \le W_{\text{SLO}}$ 为约束，可得稳态估算：

$$\hat{\lambda} = \frac{L_{\max}}{W_{\text{SLO}}}$$

适用条件：稳态（到达率 = 离开率）、守恒（不丢请求）、$W$ 取**平均**而非分位——若 SLO 定义在 P99，需另留尾部余量。它是容量量级的**估算基准**，不是硬上界：若实际 $\lambda$ 超出系统能力→$L$ 超 $L_{\max}$（KV 不够）→preempt/排队→$W$ 涨→violation 涨→goodput 降。

### 4.4 实例计算

设 7B 模型，A100，decode 阶段：

- weight_bytes = 14GB（FP16）
- kv_read_per_req = $2 \times 32 \times 2048 \times 4096 \times 2$ bytes ≈ 1.07GB/req（2=K+V，32 层，上下文 2048，hidden 4096，FP16）
- HBM_BW = 1.5TB/s
- SLO: 逐请求 TPOT < 100ms（violation 当 r.TPOT > 100ms）

```
B=1:   TPOT = (14+1.1)/1500 = 0.0100s = 10.0ms  (<100ms, violation=0)
       throughput = 1/0.0100 = 100 tok/s
       goodput = 100 × 1.0 = 100
B=16:  TPOT = (14+17.2)/1500 = 0.0208s = 20.8ms  (violation=0)
       throughput = 16/0.0208 = 770 tok/s
       goodput = 770 × 1.0 = 770
B=64:  TPOT = (14+68.7)/1500 = 0.0551s = 55.1ms  (violation=0)
       throughput = 64/0.0551 = 1160 tok/s
       goodput = 1160 × 1.0 = 1160
B=128: TPOT = (14+137.4)/1500 = 0.1010s = 101.0ms (>100ms, violation=1.0 全违反, 临界刚超)
       throughput = 128/0.1010 = 1268 tok/s
       goodput = 1268 × 0.0 = 0   (SLO 全崩)
       (实际 violation 是渐变的, 此处简化为阶跃)
```

$B^*$ 约在 64 附近（goodput 峰）。超 $B^*$ throughput 仍涨但 violation 涨更快→goodput 崩。是 [[batching tradeoff]] 的实例。此处 goodput 为 token 口径：阶跃 violation 取 0/1 时数值精确（全达标→等于总吞吐；全违反→0），渐变时按 4.1 近似。

（数字为简化模型量级，待核实。趋势：goodput 先升后降有峰。）


## 5. 代码示例（可选）

### 5.1 算 goodput（throughput + violation）

```python
def goodput(throughput, violation_rate):
    """请求口径: goodput = 请求吞吐 × (1 - violation_rate)。
    下例 throughput 为 token/s、violation 为请求级, 仅在"达标与输出长度无关"时近似成立(见 3.1)。"""
    return throughput * (1 - violation_rate)

# 模拟不同 batch 下的 throughput 与 violation
configs = [
    # (B, throughput_tok/s, violation_rate)
    (1,   100,  0.00),
    (16,  770,  0.00),
    (64,  1160, 0.05),
    (128, 1268, 0.30),
    (256, 1329, 0.60),
]
print(f"{'B':>4} {'throughput':>12} {'violation':>10} {'goodput':>10}")
for B, thr, vio in configs:
    g = goodput(thr, vio)
    print(f"{B:>4} {thr:>12} {vio:>10.2f} {g:>10.1f}")
# goodput 先升后降, 找最大 = B*
```

### 5.2 批量测 violation（基于 ITL/TTFT）

```python
import numpy as np

def compute_violation_from_latencies(ttft_list, itl_lists,
                                     slo_ttft=2.0, slo_itl=0.200):
    """从测得的 TTFT 与各请求 ITL 序列算请求级 violation_rate。
    判定阈值为逐请求 max(ITL) 与 TTFT（阈值取 P99 SLO 值, 见 3.2）。
    ttft_list: 每请求 TTFT (s)
    itl_lists: 每请求的 ITL 序列 (list of list, s)
    """
    n = len(ttft_list)
    violations = 0
    for ttft, itls in zip(ttft_list, itl_lists):
        max_itl = max(itls) if len(itls) > 0 else 0
        if ttft > slo_ttft or max_itl > slo_itl:
            violations += 1
    return {
        "violation_rate": violations / n,
        "n": n,
        "n_violated": violations,
    }

# 模拟 100 请求
rng = np.random.default_rng(0)
ttfts = rng.normal(0.3, 0.1, 100)
itls = [rng.normal(0.030, 0.005, 64) for _ in range(100)]
# 注入 5 个违规 (TTFT 超大)
ttfts[:5] += 3.0
r = compute_violation_from_latencies(ttfts, itls)
print(f"violation_rate = {r['violation_rate']:.2%}  ({r['n_violated']}/{r['n']})")
# 请求吞吐需另测 (完成请求数 / total_time), 请求 goodput = 请求吞吐 × (1 - violation_rate)
```


## 6. 与其他知识点的关系

- **上游（依赖）**: [[TTFT与TPOT]]（TTFT/TPOT 定 SLO 阈值）、[[ITL]]（ITL 定 violation）、[[P99延迟]]（P99 SLO 定 violation 阈值）、[[batching tradeoff]]（batch 影响 throughput 与 violation）、[[continuous batching的调度实现]]（batch 动态进出影响 goodput）。
- **下游（应用）**: 推理服务 KPI、容量规划（按 goodput 反推 GPU 数）、[[PD分离]] 池配比（prefill/decode 池合最大化 goodput）、调度优化（找 $B^*$）。
- **对比 / 易混**:
  - **goodput vs throughput**：见 3.4 对比表。前者扣 SLO 违反，后者不扣。goodput 是终极目标。
  - **goodput vs [[P99延迟]]**：P99 是延迟分位（定 violation 阈值），goodput 是有效吞吐（受 P99 约束）。前者是约束，后者是受约束的目标。
  - **goodput vs [[batching tradeoff]]**：batching tradeoff 是 batch 大小吞吐与延迟的矛盾，goodput 是该矛盾的优化目标（找 $B^*$）。
  - **goodput vs Little's Law**：Little's Law 给稳态容量的量级估算（$\hat{\lambda} = L_{\max}/W_{\text{SLO}}$，平均口径，见 4.3），goodput 是实际有效吞吐（受 violation 扣）。前者是估算基准，后者是实际产出。


## 7. 常见误区与易错点

> [!warning] 误区 1：goodput = throughput
> 不等。goodput 扣违反 SLO 的部分。throughput 高但 violation 高→goodput 低。单 throughput 过估。

> [!warning] 误区 2：batch 越大 goodput 越高
> 不。batch 大→throughput 升但 violation 升更快→goodput 先升后降。有最优 $B^*$。超 $B^*$ goodput 崩。见 4.4 实例。

> [!warning] 误区 3：violation 只看 TTFT
> 不。violation 由 TTFT、ITL、TPOT 任一超**逐请求阈值**判定（阈值常取 P99 SLO 值）；SLO 本身是分布约束。流式场景 ITL 是关键（见 [[ITL]]）。

> [!warning] 误区 4：goodput 高就万事大吉
> goodput 是综合指标，但仍要看单项（TTFT/ITL/P99）分布。goodput 高但 P999 极差→极端用户体验差。需综合看。

> [!tip] 实践：调度器优化 goodput
> goodput 导向调度见 DistServe、SARATHI-serve（按 SLO attainment 最大化 goodput，见 8.4）。[[vLLM scheduler]] 本身不内置 goodput 目标函数（待核实），但 `vllm bench serve` 支持对 ttft/tpot/e2el 设 SLO 并输出请求 goodput。benchmark 时报 goodput（带 SLO），不只报 throughput。

> [!note] 补充：goodput 与 SLA
> SLA（服务级协议）常用 goodput 做承诺（如"goodput ≥ 1000 tok/s 且 P99 < 2s"）。违反 SLA 有赔付。goodput 是商业指标。


## 8. 延伸细节

### 8.1 goodput 在 PD 分离中的作用

[[PD分离]] 后 prefill 池与 decode 池各保各 SLO（TTFT / TPOT-ITL），合起来最大化总 goodput。池配比（prefill:decode GPU 数）按 goodput 反推。是 PD 分离的优化目标。

### 8.2 goodput 与抢占式调度

[[KV block manager]] 的 preempt 会拉爆 P99→violation↑→goodput↓。降 preempt（加 KV 预留、chunked prefill 增量分配）直接提 goodput。是 goodput 优化的关键杠杆。

### 8.3 数字待核实

文中 throughput/violation/goodput 数值为简化模型量级，待核实。实际值随模型/卡/SLO 场景变。SLO 阈值（P99 TTFT<2s、ITL<200ms）为常见经验值待核实。

### 8.4 内容来源

- **DistServe**（OSDI'24，arXiv 2401.09670）：定义 request goodput 为"满足给定 SLO（如 TTFT/TPOT，attainment ≥99%）的最大可持续请求速率"，即本文请求口径的出处。
- **vLLM**：`vllm bench serve` 支持对请求级指标 ttft/tpot/e2el 设 SLO 约束并输出请求 goodput（定义沿用 DistServe）；token 级 goodput 截至撰写时未内置（vllm issue #60414），待核实。
- SARATHI-serve、DeepSpeed-FastGen 同为 SLO-aware serving 论文；口径讨论另见 arXiv 2410.14257（Revisiting SLO and Goodput Metrics in LLM Serving）。
- Google SRE 书与 NVIDIA Triton 的 goodput 概念**待核实**。Little's Law 见排队论基础。batching tradeoff 见 [[batching tradeoff]]。P99 见 [[P99延迟]]。

---
相关: [[整体目录#78. 推理性能指标|推理性能指标]] | [[TTFT与TPOT]] | [[ITL]] | [[P99延迟]] | [[batching tradeoff]] | [[continuous batching的调度实现]] | [[vLLM scheduler]] | [[PD分离]] | [[KV block manager]] | [[chunked prefill]] | [[GPU utilization]] | [[memory bandwidth]]
