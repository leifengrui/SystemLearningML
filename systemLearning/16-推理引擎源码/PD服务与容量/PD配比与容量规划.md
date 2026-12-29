# PD配比与容量规划

> **所属章节**: [[整体目录#73+. PD 服务与容量|PD服务与容量]]（§73+）
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: PD 配比 / P D ratio / 容量规划 / capacity planning / 最大持续到达率 / goodput 容量
> **难度**: 中高（需懂 [[PD分离]] + [[PD分离的KV传输与首token路径]] + [[goodput]] + [[P99延迟]]）

固定总卡数 $N$，若两侧吞吐随卡数线性增长，忽略传输和延迟约束，则吞吐最优的连续解为 $N_P^*=Na/(a+d)$。算完再枚举可部署的整数配比，加入链路和延迟约束，最后用同一到达序列比较 [[goodput]]。以下均为合成算例，未做服务实测。

## 1. 符号与公式

| 符号 | 含义 | 单位 |
|---|---|---|
| $N=N_P+N_D$ | 固定总卡数 | 卡 |
| $\lambda$ | 请求到达率 | req/s |
| $T_{\rm in}, T_{\rm out}$ | 输入/输出长度（输入按**未命中**部分计） | token |
| $c_P, c_D$ | 每卡 prefill / decode 产能（各自参考 batch 下） | token/s/卡 |
| $a=T_{\rm in}/c_P,\; d=T_{\rm out}/c_D$ | 每请求 P / D 卡时 | 卡·s |
| $M$ | 每请求交接 KV 字节数（[[PD分离]] §4：$M=2LTH_{kv}d_hb$，$d_h$ 为头维度） | B |
| $B$ | KV 链路有效带宽 | B/s |
| $\tau=M/B$ | 每请求传输时长 | s |

**四条界**（谁小谁定容量）：

$$
\lambda_{\rm P}=\frac{N_P}{a},\qquad
\lambda_{\rm D}=\frac{N_D}{d},\qquad
\lambda_{\rm link}=\frac{B\cdot h}{M}\;(h<1\ \text{为链路利用率上限}),\qquad
\lambda_{\rm lat}(\text{见下}).
$$

吞吐最优配比的推导：$\lambda=\min(N_P/a,\,N_D/d)$ 在两侧利用率相等时最大，即 $N_P/a=N_D/d$，联立 $N_P+N_D=N$ 解得

$$
N_P^*=\frac{Na}{a+d},\qquad
\lambda_{\max}=\frac{N}{a+d}.
$$

长输入且低命中时增加 P 的需求，长输出增加 D 的需求。不同实例并行度、缓存命中和批次大小都会改变每卡产能。

**延迟近似**。假设 P 返回首 token，暂时忽略其他耗时。为演示计算，把整个 P 池等效成一台先到先服务的 M/M/1 队列，平均服务时间 $s_P=a/N_P$，到达率 $\lambda<1/s_P$。这个简化假定泊松到达和指数服务。稳态下系统内请求数服从几何分布，混合对应数量的指数服务时间，得到包含排队和服务的逗留时间尾概率 $P(T>t)=\exp[-(1/s_P-\lambda)t]$。令尾概率为 0.01，首 token 预算为 $b$ 秒，则

$$
T_{99}=\frac{\ln 100}{1/s_P-\lambda},
\qquad \lambda\le 1/s_P-\frac{\ln 100}{b}.
$$
若右侧非正，该模型下没有满足预算的正到达率。若 KV 交接在首 token 之前且固定耗时为 $\tau<b$，用 $b-\tau$ 代替 $b$。真实服务有并行副本、组批和变长请求，需逐请求实测 TTFT 和首个 ITL，不能把各段 P99 直接相加。见 [[PD分离的KV传输与首token路径]]。

> [!warning] 两个不能反推的地方
> 不能把 P99 阈值代入 Little 定律（均值口径，见 [[goodput]] §4）反推最大速率，也不能用单点压测证明容量上限——[[goodput]] 的 DistServe 口径（给定 SLO 与达标率下每 GPU 最大请求速率）必须扫描负载得到。

## 2. 自洽示例（全部为示例数字，未实测）

模型沿用 [[PD分离]] §4：80 层、8 个 KV 头、$d_h=128$、FP16，每 token KV $=2\times80\times8\times128\times2=327{,}680$ B。负载：$T_{\rm in}=1024$、$T_{\rm out}=256$、无前缀命中。产能（示例）：$c_P=2000$ token/s/卡，$c_D=800$ token/s/卡（参考批 64 序列/卡，单步 80 ms）。$N=16$ 卡，$B=100$ GB/s。

- $a=1024/2000=0.512$、$d=256/800=0.32$ 卡·s；$N_P^*=16\times0.512/0.832=9.85$。
- 整数配比吞吐界（req/s）：8:8→15.63，9:7→17.58，**10:6→18.75**（理论 19.23 的 97.6%），12:4→12.5。
- 10:6 时 $s_P=0.0512$ s，预算 400 ms，延迟约束给出 $1/0.0512-\ln(100)/0.4\approx8.02$ req/s，低于吞吐界。12:4 时该值升到约 11.92 req/s，仍低于 D 的 12.5 req/s。加入延迟约束后，最优配比可能改变。
- $M=1024\times327680\approx0.336$ GB，$\tau\approx3.36$ ms。按 8.02 req/s 估算，链路利用率约 2.69%。
- 命中率 50% 时，整数吞吐最优为 7:9，约 27.34 req/s。若保持无命中、改为输出 2048 token，整数吞吐最优为 3:13，约 5.08 req/s。此时模型中的 P 侧 P99 即使在极低负载下也接近 786 ms，超过预算。应测试其他配比并检查指数服务假设。

```python
from math import isclose, log

TOK_KV = 2 * 80 * 8 * 128 * 2          # B/token，同 PD分离.md §4 模型
assert TOK_KV == 327_680
c_P, c_D, N, B = 2000, 800, 16, 100e9   # token/s/卡, token/s/卡, 卡, B/s（示例）

def plan(T_in, T_out, hit=0.0, budget=0.4, d_hit=0.0):
    assert T_in > 0 and T_out > 0 and 0 <= hit < 1 and 0 <= d_hit <= 1 and budget > 0
    a = T_in * (1 - hit) / c_P          # P 每请求卡·秒
    d = T_out / c_D                     # D 每请求卡·秒
    lam_max = N / (a + d)               # 吞吐界（连续配比）
    cand = range(1, N)  # 示例按单卡分配，实际按实例粒度枚举
    splits = {f"{p}:{N-p}": min(p / a, (N - p) / d) for p in cand}
    best = max(splits, key=splits.get)  # 整数最优
    n_p = int(best.split(":")[0])
    s = a / n_p                         # P 池等效服务时间
    lam_lat = max(0.0, 1 / s - log(100) / budget)
    # D 侧已有 KV 的比例单独指定。P 侧命中不代表免传。
    tau = T_in * (1 - d_hit) * TOK_KV / B
    def feasible(p):
        return max(0.0, min(p / a - log(100) / budget, (N - p) / d,
                            0.8 / tau if tau else float("inf")))  # 链路利用率上限取 80%
    return dict(a=a, d=d, lam_max=lam_max, best=best, splits=splits,
                lam_lat=lam_lat, tau_ms=tau * 1000, best_slo=max(cand, key=feasible))

r = plan(1024, 256)
assert isclose(r["a"], 0.512) and isclose(r["d"], 0.32)
assert isclose(r["lam_max"], 16 / 0.832, rel_tol=1e-9)
assert r["best"] == "10:6" and isclose(r["splits"]["10:6"], 18.75)
assert isclose(r["lam_lat"], 8.02, abs_tol=0.01) and isclose(r["tau_ms"], 3.36, abs_tol=0.01)
assert r["best_slo"] == 12
r2, r3 = plan(1024, 256, hit=0.5), plan(1024, 2048)
assert r2["best"] == "7:9" and isclose(r2["lam_max"], 27.78, abs_tol=0.01)
assert r3["best"] == "3:13" and isclose(r3["splits"]["3:13"], 5.08, abs_tol=0.01)
assert r3["lam_lat"] == 0 and r2["tau_ms"] == r["tau_ms"]
for x in (r, r2, r3):
    print(x["best"], round(x["splits"][x["best"]], 2), round(x["lam_lat"], 2), x["best_slo"])
```

（Python 3 标准库，CPU 可跑；产能、长度、带宽均为示例输入，换负载要重测。）

## 3. 固定到达率 vs 固定并发：两种压测口径

| 口径 | 怎么发压 | 过载表现 | 能回答什么 |
|---|---|---|---|
| 固定到达率（open-loop） | 按计划时刻发出，独立于响应 | 查排队增长、超时、限流和拒绝 | 在外部给定负载下检验可持续性 |
| 固定并发（closed-loop） | 收到响应后补发请求 | 请求变慢时实际到达率可能下降 | 给定并发下的吞吐与延迟 |

固定并发下，稳定系统满足 $L=\lambda W$。并发增加时吞吐和平均延迟都可能变化。开环回放要同时记录计划和实际发送时刻，检查压测端能否跟上。过载可能表现为持续积压，也可能表现为限流和拒绝。

## 4. 过载时路由回退减少是否有收益：goodput 裁决

回退指路由在 P 池无合适目标时把请求送回 collocated 混合实例（或直接拒）。过载时收紧回退，效果有两种可能：

| 方案 | 完成速率（req/s） | 完成请求中的达标率 | goodput（req/s） |
|---|---:|---|---:|
| 回退宽松，30 个完成中 18 个超标 | 30 | 40% | 12 |
| 回退收紧：25 完成全部达标 | 25（低） | 100% | 25（高） |

在相同时间窗内，逐请求检查成功状态、TTFT 和首 ITL，达标数除以窗口时长得到 goodput。另按全部到达请求报告错误率和超时率，比较队列是否持续增长。若积压仍在扩大，当前 goodput 不能代表长期可持续产出。

## 5. 回放实验设计（未实测，本机无 GPU）

固定总卡数 16，按相同种子回放泊松到达序列，$\lambda$ 从 2 扫到 20 req/s。示例输入均值 1024 token，输出均值 256。先跑无命中基线，再单独测试 50% 请求共享 512-token 前缀。每次只改变一个因素，包括配比（8:8、10:6、12:4 或共置 16 卡）、路由、准入阈值和回退开关。

- **指标**：逐请求 TTFT、首 ITL、后续 ITL、错误率；P99 与"99% 请求同时满足 TTFT ≤ 400 ms 且首 ITL ≤ 200 ms"的联合达标率；goodput（[vLLM bench serve 口径](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py)）；P 队列轨迹、D 空转率、传输链路利用率。SLO 数值与负载是示例，换场景重定。
- **待验证的假设**。输入复用增加可能减少 P 负载。若 D 侧无法复用 KV，传输压力可能仍在。低载和高载下分别测量混合组批与拆池的尾延迟。
- **偏离预期时的检查顺序**
  1. 实测最优配比偏离模型时，核对组批、每卡产能、握手、接收槽预分配和传输序列化。
  2. 回退减少但 goodput 不升时，逐请求核查等待转移到了哪个阶段，同时看拒绝和超时。
  3. 固定并发与固定到达率的结果不同时，先对齐实际到达率和长度分布。两种口径没有固定的大小顺序。

## 6. 与真实部署对照（方向性，非验证）

[DeepSeek-V3 报告](https://arxiv.org/html/2412.19437v1) 描述了预填充与解码的最小部署单元。最小单元约束了能枚举的配比，实际可部署多个单元。仅凭两种单元的卡数比无法反推出每请求卡时比或最优部署。

## 内容来源

- 公式框架：[DistServe](https://arxiv.org/abs/2401.09670)（OSDI'24，per-GPU goodput 与 P/D 配比问题设定）；[[goodput]] §4 的压测口径与 Little 定律约束
- 实现现状：[[PD分离的KV传输与首token路径]] §3（vLLM v0.36.0 / SGLang v1.0.1 / Mooncake / DeepSeek，查新 2026-12-28）
- 部署对照：[DeepSeek-V3 技术报告 §3.4](https://arxiv.org/html/2412.19437v1)（32:320 GPU 部署单元）；[SGLang PD 路线图 #21703](https://github.com/sgl-project/sglang/issues/21703)
- 示例数字：本文自拟（标注"示例"），Python 断言自检；本机无 GPU，全部未实测

---
相关: [[PD分离]] | [[PD分离的KV传输与首token路径]] | [[goodput]] | [[TTFT与TPOT]] | [[ITL]] | [[P99延迟]] | [[vLLM scheduler]] | [[请求生命周期]] | [[prefix caching]] | [[chunked prefill]] | [[PD与RL流水线性能排查]] | [[continuous batching]]
