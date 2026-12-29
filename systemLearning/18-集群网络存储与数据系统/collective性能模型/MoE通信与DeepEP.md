# MoE通信与DeepEP

> **所属章节**: [[整体目录#92. collective 性能模型|collective性能模型]]
> **所属模块**: [[整体目录#十八、集群网络、存储与数据系统|18-集群网络存储与数据系统]]
> **别名**: MoE all-to-all / dispatch-combine / DeepEP / low-latency kernel / 专家冗余 / MoonEP
> **难度**: 高（依赖 [[专家并行]]、[[MoE token dispatcher]]、[[alpha-beta性能模型]]、[[InfiniBand]]、[[NVLink与NVSwitch]]）
> **来源**: DeepEP 仓库（github.com/deepseek-ai/DeepEP，V1 README 基准 + V2.6 现状，2026-12-28 联网核对）；MoonEP 仓库（github.com/moonshotAI/moonep）；DeepSeek-V3 技术报告（arXiv:2412.19437）。本文手算示例均未实测。

## 1. 一句话定义

**MoE 通信** 指 [[专家并行]]（EP）下每个 MoE 层的两条 all-to-all：**dispatch**（把 token 按路由发往持有目标专家的卡）与 **combine**（把专家输出按原路发回）。通信量口径沿用库内统一约定：**每 token 发给其 top-$k$ 个专家所在的 $r$ 张卡（$1\le r\le k$，目标卡去重数），每 rank 派发量 $\propto r\cdot T\cdot d$**。**DeepEP** 是 DeepSeek 开源的 MoE all-to-all 通信库：发布时（2025-02）分 **normal（高吞吐，训练/prefill，节点内 NVLink 转发 + 节点间 RDMA 两段式）** 与 **low-latency（低延迟，推理 decode，纯 RDMA + 预分配缓冲 + hook 重叠）** 两套 kernel；2026-04 起 V2 版把两套 API 统一为 `EPBuffer`，后端从 NVSHMEM 换成 NCCL GIN。**核心工程事实：all-to-all 的完成时间由最慢的 rank 决定（尾部），路由倾斜不改发送总量、只放大接收与专家计算的尾部**——负载均衡（aux-loss-free）与专家冗余（replica）都是冲着尾部去的。

## 2. 工程问题：这一层 all-to-all 到底传多少、谁卡住它

回答三个问题（本章后续全部围绕它们）：

1. **量**：一个 MoE 层 dispatch/combine 各传多少字节？——由 $T\cdot r\cdot d$ 决定，与倾斜无关。
2. **时间**：all-to-all 何时算完？——**最慢 rank 的接收队列传完才算完**（尾部），倾斜时由热点专家所在 rank 决定。
3. **对策**：DeepEP 压的是时间常数（带宽利用率、SM、延迟）；负载均衡/专家冗余压的是尾部形状。两者正交。

## 3. 从路由分布推每 rank 收发字节

### 3.1 记号

| 记号 | 含义 | 示例值（下文手算） |
|---|---|---|
| $N$ | EP rank 数 | 16（2 节点 × 8 卡） |
| $E$ | 专家总数，均分（每 rank $E/N$ 个） | 64（4 个/卡） |
| $T$ | 每 rank 本地 token 数 | 2048 |
| $k$ | top-k 路由 | 4 |
| $r\le k$ | 每 token 目标卡数（去重） | $\approx k=4$（专家散布时） |
| $d$ | hidden 维 | 4096 |
| $b$ | 每元素字节（FP8 dispatch=1，BF16 combine=2） | 1 |
| $p_e$ | 专家 $e$ 的全局被选概率（均匀 $1/E$，倾斜为 Zipf 类） | — |
| $B$ | 链路有效带宽（节点内 NVLink 或节点间 IB，单向 payload） | 160 / 43 GB/s |

两个口径（与库内 [[专家并行]] §4.1、[[MoE token dispatcher]] §4.6 一致）：

- **容量口径（发送侧，按 $r$ 去重）**：每 rank 发送
$$S \approx T\cdot \bar r\cdot d\cdot b$$
$\bar r$ 是本地 token 的平均目标卡数。DeepSeek-V3 $k=8$ 时漏掉 $r$ 因子会把通信量低估近一个数量级——这是 node-limited routing 存在的理由。
- **到达口径（接收侧，按 (token, expert) 对）**：每个被选专家都要拿到该 token，全局共 $T\cdot N\cdot k$ 份。rank $j$ 收到
$$R_j = \sum_{e\in j} C_e\cdot d\cdot b,\qquad C_e = (\text{全局选中专家 } e \text{ 的 (token,expert) 数}) \propto p_e$$

两口径只在"同一 token 的多个被选专家落在同一卡"时有差（差 $\le k/r$）。DeepEP 缓冲按 `num_topk` 预留（README 源码观察），即按到达口径备量；带宽估算按 $r$ 口径取下界。**结论：发送总量对倾斜不敏感（每 token 固定发 $\bar r$ 份），倾斜全部体现在接收分布 $R_j$ 上。**

### 3.2 均匀路由：均值即尾部

均匀 $p_e=1/E$ 时，每 rank 接收 $T\cdot k$ 份（token 副本），dispatch 尾部时间：

$$T_{\text{dispatch}}\approx \alpha + \frac{T\cdot k\cdot d\cdot b}{B}\quad(\text{均匀，到达口径})$$

与 [[alpha-beta性能模型]] 的 all-to-all 公式（$(N-1)\alpha + M/B$，$M$ 为每 rank 收发量）衔接：all-to-all 不像 all-reduce 有对称的固定通信量公式，**量由路由矩阵决定**，alpha-beta 里只把 $M$ 换成本节的 $R_j$。

### 3.3 倾斜路由（Zipf 类）：尾部爆炸

设 $p_e\propto 1/e^{s}$（Zipf 指数 $s$），专家按序放置（热专家集中在前几张卡——最坏情况）。则最重 rank 的接收：

$$R_{\max} = N\cdot T\cdot k\cdot \max_j\Big(\sum_{e\in j} p_e\Big)\cdot d\cdot b,\qquad
T_{\text{dispatch}}\approx \alpha + \frac{R_{\max}}{B}$$

**尾部时间被两个东西相乘放大**：路由倾斜度（$\max_j\sum p_e$，均匀时 $=1/N$）× 热点 rank 的容量因子。同时热点专家要算 $C_{\max}\propto p_{\max}$ 个 token，**计算尾部**与通信尾部同源。combine 是 dispatch 的镜像：接收最重的 rank 在 combine 时发送也最重，尾部同样 $6\times$ 起步。

### 3.4 手算示例（自洽、未实测）

参数取 §3.1 表：$N=16, T=2048, k=4, d=4096$，FP8 dispatch（$b=1$）。

**均匀**：每 rank 发/收 $2048\times4=8192$ 份 × 4096 B = **33.6 MB**。节点内 NVLink 160 GB/s → 尾部 ≈ **0.21 ms**；节点间 IB 43 GB/s → **0.78 ms**。

**Zipf s=1**（专家按序放置，模拟实测值，见 §4）：最重 rank 收 50,166 份 = **205.5 MB**，NVLink 尾部 **1.28 ms**、IB **4.78 ms**——**是均匀的 6.1 倍**。最热专家被选 20,769 次（均匀期望 2048 的 10.1×），若单专家吞吐 2048 份/0.2 ms，仅该专家 grouped GEMM 就要 ~2 ms——**计算尾部反超通信尾部**，此时加速网络没有意义，必须动路由或专家分布。

带宽口径提醒（库内纪律）：IB 标称 400 Gb/s 是线速，÷8 得 50 GB/s payload，DeepEP 实测 43–58 GB/s（扣协议开销）；NVLink 160 GB/s 为 DeepEP README 给出的 H800 节点内可用单向带宽（不是 datasheet 峰值）。

## 4. 纯 Python 模拟（实跑，含断言）

模拟 $N$ rank 各 $T$ token 的 top-k 路由，统计发送（$r$ 去重口径）与接收（(token,expert) 口径）分布。运行环境：macOS 本机 Python 3.9 + numpy 2.0.2，无 GPU，2026-12-28 实跑通过。

```python
import numpy as np

def simulate(E, N, T, k, zipf_s, seed=7):
    assert E % N == 0
    rng = np.random.default_rng(seed)
    if zipf_s == 0.0:
        p = np.ones(E) / E                      # 均匀路由
    else:                                        # Zipf(s) 类倾斜
        w = 1.0 / np.arange(1, E + 1) ** zipf_s
        p = w / w.sum()
    gumbel = rng.gumbel(size=(T * N, E))         # Gumbel-top：按 p 采 k 个不同专家
    topk = np.argsort(np.log(p)[None, :] + gumbel, axis=1)[:, -k:]
    expert_of_rank = np.arange(E) // (E // N)    # 专家按序放置（最坏情况）
    ts = np.sort(expert_of_rank[topk], axis=1)
    distinct = 1 + (np.diff(ts, axis=1) != 0).sum(axis=1)
    send = distinct.reshape(N, T).sum(axis=1)    # 每 rank 发送份数（r 去重口径）
    recv_expert = np.bincount(topk.reshape(-1), minlength=E)
    recv = recv_expert.reshape(N, E // N).sum(axis=1)
    return send, recv, recv_expert

E, N, T, k, d, b = 64, 16, 2048, 4, 4096, 1
B_nv, B_ib = 160e9, 43e9
for s in (0.0, 0.5, 1.0):
    send, recv, recv_expert = simulate(E, N, T, k, s)
    assert recv.sum() == T * N * k               # 副本守恒
    assert send.sum() <= T * N * k               # 去重发送 <= 到达口径
    ratio = recv.max() / recv.mean()
    if s == 0.0: assert ratio < 1.05             # 均匀：尾部≈均值
    else:        assert ratio > 1.2              # 倾斜：尾部显著放大
    print(f"s={s}: max/mean recv = {ratio:.2f}x, 尾部 {recv.max()*d*b/1e6:.1f} MB, "
          f"NVLink {recv.max()*d*b/B_nv*1e3:.2f} ms / IB {recv.max()*d*b/B_ib*1e3:.2f} ms")
```

实跑输出（即 §3.4 数字来源）：

```text
Zipf s=0.0 | 发送/rank≈7616份(去重) | 接收 max/mean=8327/8192 = 1.02x | 尾部字节=34.1 MB | 尾部时间(NVLink)=0.21 ms (IB 0.79 ms) | 最热专家=2146 份 (均匀期望 2048)
Zipf s=0.5 | 发送/rank≈7429份(去重) | 接收 max/mean=23987/8192 = 2.93x | 尾部字节=98.3 MB | 尾部时间(NVLink)=0.61 ms (IB 2.28 ms) | 最热专家=8468 份 (均匀期望 2048)
Zipf s=1.0 | 接收 max/mean=50166/8192 = 6.12x | 尾部字节=205.5 MB | 尾部时间(NVLink)=1.28 ms (IB 4.78 ms) | 最热专家=20769 份 (均匀期望 2048)
全部断言通过
```

> [!note] 模拟里的一个反直觉
> 倾斜加剧时**发送总量反而略降**（7616→6542 份）：热 token 的多个被选专家更常落在同一张卡，去重后的 $\bar r$ 变小。即：**倾斜不增加发送带宽需求，它把伤害全部集中在接收尾部与专家计算尾部**。所以"监控各 rank 发送字节"看不到倾斜，必须看接收/专家负载。

## 5. DeepEP：机制、适用条件、现状

### 5.1 发布时两套 kernel（V1 口径，基准数字来自 V1 README，H800）

| | **normal（高吞吐）** | **low-latency** |
|---|---|---|
| 面向 | **训练 + prefill**（batch 大，~4096 tokens） | **推理 decode**（batch 小，~128 tokens/rank） |
| 传输路径 | **两段式**：节点内走 NVLink 转发（asymmetric-domain forwarding，NVLink 域 → RDMA 域），节点间走 RDMA | **纯 RDMA**（不经 NVSHMEM 大缓冲路径，最小化延迟） |
| SM 占用 | 占 SM，`Buffer.set_num_sms()` 可控 | hook 式重叠：**收到的 tensor 只在调用返回的 `hook()` 时才落地**，RDMA 在两个 micro-batch 计算的背后跑，不占 SM |
| 缓冲 | 按 NVLink/RDMA size hint 分配；dispatch 有隐式 CPU 等 GPU 计数信号（CUDA graph 不兼容，除非 `num_worst_tokens`） | **预分配** per-expert QP 缓冲（`get_low_latency_rdma_size_hint()`），QP 数=本地专家数，`num_max_dispatch_tokens_per_rank` 建议 ≤256（低延迟缓冲比 normal 费显存）；**兼容 CUDA graph** |
| 实测（H800，NVLink ~160 GB/s，400 Gb/s CX7 IB） | EP=8 节点内 dispatch 153 / combine 158 GB/s；EP=16/32/64 节点间 43–58 GB/s | EP=8：dispatch 77 µs、combine 114 µs；EP=128：192/369 µs；EP=256：194/360 µs |

配置：4096 tokens/batch（normal）/ 128 tokens（low-latency），hidden 7168，top-8 专家，FP8 dispatch + BF16 combine。这些是**发布时 README 自报基准**，非本文复测。

**与"EP 通信量 ∝ r·N·d"口径的关系**：DeepEP 不改变通信**量**（量由 $r\cdot T\cdot d$ 与路由决定），它优化**时间常数**——节点内/节点间分段利用各自的物理带宽（避免跨机流量走 NVLink 域或反之）、FP8 dispatch 把 $b$ 减半、SM/hook 重叠把通信藏进计算、低延迟路径压 $\alpha$。 §3 的尾部模型在 DeepEP 下依然成立，只是 $B$ 取到实测瓶颈带宽、$\alpha$ 更小。

### 5.2 仓库现状（2026-12-28 联网核对）

- **2025-02**：Open Source Week 首发，NVSHMEM（IBGDA）后端，Ampere/Hopper。
- **2026-04（PR #605，"EPv2"）**：后端从 NVSHMEM 换成 **NCCL GIN**（GPU Direct、VA signal、RDMA）；新增 Blackwell（SM100）；新同步原语（显式 pre/post-sync barrier 替代双缓冲 ping-pong）；新增 Engram/PP/CP 原语与 all-gather/reduce-scatter；internode dispatch 支持 CUDA graph。（时间线日期取自 zread.ai DeepEP 更新页，其记 PR #605 为 2026-04-26；main README news 区无日期，**待核实**。）该更新页并称同月发布的 DeepSeek-V4（Pro 1.6T / Flash 285B）使用 DeepEP 作 MoE all-to-all——**此为第三方源码解读，官方未声明（待核实）**：vLLM V4 day-0 博客（2026-04-24）全文未提 DeepEP（MoE kernel 只列 FlashMLA/FlashInfer，规划项为 DeepGEMM MegaMoE），DeepEP 官方 README 亦无"被 V4 采用"的声明。
- **2026-05–07**：多机 combine 数值修复、复用 PyTorch NCCL communicator 省显存、Hopper 兼容回归修复、NVSHMEM/NCCL wheel 兼容修复。（zread.ai 更新页记 #637 为 2026-05-21，其余为 2026-06/07 条目；main README 无日期，**待核实**。）
- **V2.5**：彻底移除 V1（含 NVSHMEM 后端与旧 API）。**V2.6（当前 main）**：高吞吐与低延迟 API **统一为单一 `EPBuffer` 接口**（hybrid=NVLink+RDMA 与 direct=纯 RDMA 两模式保留）；`EPBuffer.resize`、可选 FP32 combine 输出、128 元素对齐、copy-engine 集合的 CUDA graph 捕获；**冗余专家支持入主线**（NVLink 权重预取 `lb_prefetch_weights`、FP32 梯度归约 `lb_reduce_grads`、跨 scale-out EP 组的 `lb_get_redundancy_mapping`）。
- **要求**：Hopper 及以上、CUDA 13.1+（DeepJIT 编译）、PyTorch 2.10+、NCCL 2.32.3+；节点内 NVLink + 节点间 RDMA（IB 实测，RoCE 理论兼容）。
- **生态**：DeepEP-Ascend（昇腾 950，同 API）；实验分支：Hybrid-EP（TMA/PCIe/NVFP4）、AntGroup-Opt（SM-free RDMA、LL-SBO）、Mori-EP（ROCm）、nvDev（Compute Fabric Transport）、Zero-copy（腾讯 PR #453）、Eager（RDMA-atomic RTT 降延迟，PR #437）。
- 注意：V2.6 README 明确 **"EP dispatch/combine 需要占 GPU SM，zero-SM RDMA EP 不支持"**（仅 NVLink-only 的 bucket all-gather/ring 走 copy engine `num_sms=0`）——V1 时代"hook 不占 SM"的说法在 V2 主线上已变，SM-free 仅存在于实验分支。低延迟机制本身（纯 RDMA、预分配、CUDA graph 兼容）仍在。

## 6. 什么时候能压住尾部：冗余与均衡的适用边界

尾部根源只有一个：**热点专家的 $C_e$ 与热点 rank 的 $R_j$**。四种手段各压一段：

| 手段 | 机制 | 何时有效 | 代价 / 失效条件 |
|---|---|---|---|
| **aux-loss-free 路由均衡**（[[MoE token dispatcher]] §3.4，DeepSeek-V3） | router 加非学习 bias，每步按历史负载调，把长期 $p_e$ 拉平 | **训练**、负载缓变场景；压统计倾斜（把 $\max_j\sum p_e$ 拉回 ~1/N） | 步级时间尺度，救不了**瞬时 burst**（一个 batch 内的突发热点）；bias 换向过快影响路由质量 |
| **EPLB / expert 重排**（推理侧） | 逻辑专家 ID → 物理 ID 重映射，把热专家散开 | 推理负载分布已知且稳定（可离线统计） | 重排有窗口期；**逻辑 ID ≠ 物理 ID** 是回放/训推对齐的著名坑（[[专家并行]] §7 误区 5） |
| **专家冗余（replication，E×R）** | 热专家多副本放不同 rank，dispatch 就近选副本 | **高倾斜、重负载**；训练（MoonEP）与推理（DeepEP V2.5+ lb 系列）都在用 | 显存 ×R（每 rank 持 E·R/N 个槽）；权重预取与梯度归约加通信；**需要提前预取**（副本权重先到位才能接 token） |
| **capacity + token dropping** | 超容量 token 直接丢弃走残差 | 只求不 OOM / 不拖尾部的场景 | 丢 token 损精度（[[专家并行]] §3.4） |

**MoonEP**（moonshotAI，"A Perfectly Balanced Expert Parallelism Library"，GitHub 仓库无独立论文）：动态冗余专家的代表。在线规划（GPU 上跑、近零开销的规划 kernel）从当前 router 输出挑一小撮冗余专家，**在专家计算前预取权重**到目标 rank，使**每 rank 恒处理 $S\times K$ 个 token**（$S$=每 rank 槽位、$K$=每槽 token 数），静态形状零拷贝、消灭每层 host 同步；反向时冗余副本梯度归约回宿主 rank。H20 EP=8、按 `maxvio`（最大/平均负载比）扫描的基准：通信时间全区间低于 DeepEP v2，高倾斜下端到端迭代时间持平而 DeepEP OOM。**适用边界**：面向训练（有 backward 归约路径）、倾斜重的负载；代价是冗余显存与权重预取带宽。同类生态：Echo、UltraEP、AcclEP（MoonEP README 致谢）。DeepEP V2.5+ 的 `lb_*` 系列把同类冗余机制带进了 DeepEP 主线。

**手算直觉（未实测）**：§3.4 Zipf s=1 场景，若给最热 8 个专家各加 1 个副本放到冷 rank，热点 rank 接收从 50,166 份近似减半（~25,000 份，3× 均匀），尾部 1.28→0.64 ms；再叠加 aux-loss-free 长期把 $s$ 压向 0.5，尾部回到 0.6 ms 附近。**冗余救 burst，均衡救稳态，两者叠加才接近均匀理想。**

## 7. 常见误区

> [!warning] 误区清单
> 1. **"倾斜会增加 all-to-all 通信量"**——不会。发送总量 ∝ $T\cdot\bar r\cdot d$ 与分布无关（甚至因同卡合并略降）；倾斜放大的是**接收尾部**与**专家计算尾部**。排障要监控 per-rank 接收字节与 per-expert 负载，不是发送。
> 2. **"all-to-all 完成时间 ≈ 平均通信量/带宽"**——错。all-to-all 无 all-reduce 那种对称收尾，完成 = 最慢 rank 传完。均匀时均值≈尾部，倾斜时差 6× 起（本篇模拟实测）。
> 3. **算带宽用双向或线速**——400 Gb/s 是线速，÷8≈50 GB/s payload；NVLink 用单向可用带宽（H800 节点内实测 ~160 GB/s，非 datasheet 峰值）。见 [[InfiniBand]] §7 误区 1、[[alpha-beta性能模型]] §7 误区 1。
> 4. **漏 $r\le k$ 因子**——每 token 发 $\bar r$ 份不是 1 份；DeepSeek-V3 $k=8$ 时差近一个数量级。库内统一口径，见 [[专家并行]] §4.1。
> 5. **"DeepEP low-latency 不占 SM 所以推理免费"**——V1 的 hook 机制如此，但 V2.6 主线明确 dispatch/combine 占 SM（zero-SM 仅在实验分支）；且 low-latency 缓冲比 normal 费显存（`num_max_dispatch_tokens_per_rank` ≤256 的建议正因此）。
> 6. **"加了冗余专家就完了"**——副本权重必须**先预取到位**才能接 token（MoonEP/DeepEP lb 的 prefetch 都为此存在），否则预取本身成为新尾部；训练还有梯度归约回宿主的额外通信。

## 8. 延伸细节与来源

- V1 基准数字取自 MooreThreads/MT-DeepEP README 镜像（develop-v1 分支，与 deepseek-ai 首发 README 同源）；V2/V2.5/V2.6 现状取自 deepseek-ai/DeepEP main 分支 README 与 zread.ai 更新页（2026-12-28 核对）。DeepEP 官方无版本 tag/release 页面可考，版本号以 README news 区为准（**待核实**：V2.5/V2.6 的确切发布日期）。"V4 采用 DeepEP"一说仅见于 zread.ai 更新页与第三方源码书（yangyitao.com），证据类型为**第三方解读**，非官方声明。
- DeepEP 相关源码解读：[DeepSeek V4 源码剖析第 16 章](https://www.yangyitao.com/books/deepseek-v4/chapters/16-deepep)（2026-04）、[CNBlogs 代码解读](https://www.cnblogs.com/CQzhangyu/p/18741625)（2025-02）。
- MoonEP：[github.com/moonshotAI/moonep](https://github.com/moonshotAI/moonep)（MIT，2026）。
- 本篇模拟脚本实跑于本机（numpy 2.0.2，seed=7）；手算示例全部**未实测**，仅自洽推演。

---
相关: [[专家并行]]、[[MoE token dispatcher]]、[[alpha-beta性能模型]]、[[MoE]]、[[MoE路由]]、[[负载均衡损失]]、[[grouped GEMM]]、[[NVLink与NVSwitch]]、[[InfiniBand]]、[[RDMA与GPUDirect]]、[[NCCL通信拓扑]]、[[集群拓扑感知placement]]、[[EP TP DP CP组合规则]]、[[TP PP DP EP推理]]
