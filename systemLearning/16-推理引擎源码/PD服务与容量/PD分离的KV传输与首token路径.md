# PD分离的KV传输与首token路径

> **所属章节**: [[整体目录#73+. PD 服务与容量|PD服务与容量]]（§73+）
> **所属模块**: [[整体目录#十六、推理引擎源码|16-推理引擎源码]]
> **别名**: KV 传输 / KV handoff / KV transfer / 首 token 路径 / disaggregated prefill / PD 分离实现
> **难度**: 中高（需懂 [[PD分离]] + [[请求生命周期]] + [[KV block manager]] + [[TTFT与TPOT]] + [[ITL]]）

**先找首 token 在哪里采样，再查客户端何时收到它。** P 采样后立即转发，后续 KV 交接可能拉长首个 [[ITL]]。若客户端要等 D 完成交接才收到首 token，未被掩盖的等待会增加 [[TTFT与TPOT|TTFT]]。代理缓冲、资源预留和传输重叠都可能改变归属。

## 1. 首 token 的采样与交付路径

| 实现 | 首 token 发出方 | KV 交接落点 | 证据（版本/日期见 §3） |
|---|---|---|---|
| DistServe 论文设计 | P 生成首 token | 若立即转发，后续交接影响首 ITL | 另查部署时的网关转发策略 |
| SGLang 的 P 侧采样路径 | P 采样 | 取决于首包转发时刻 | 采样位置不能单独证明客户端已收到输出 |
| vLLM 的 D 侧响应路径 | D 的响应到达客户端 | 首次响应依赖 KV 时影响 TTFT | 核对路由器、连接器和网关事件 |
| Mooncake | 核对具体服务 | 分块传输可与计算重叠 | 论文描述了 KV 传输流程，首包以部署时间线为准 |
| DeepSeek 自营引擎 | 未公开（待核实） | — | V3 报告只给部署单元划分，不描述首包路径 |

> [!warning] 误区
> P 侧采样也可能先等 D 端分配资源。测量同一请求在网关、两个工作池和客户端的事件，才能把 TTFT 上升归因到具体阶段。

## 2. 跟一条请求走时间线

假设 P 直接回传首 token，以下串行示意中只计入尚未被其他阶段覆盖的等待。

```text
t_arr 到达网关
 → P 排队 W_P（含 P 侧准入与 token 预算，见 [[vLLM scheduler]]）
 → 前缀命中：命中共用前缀后只重算未命中的后缀（命中长度还有 -1 与页对齐的细节，见 [[vLLM与SGLang推理对照]]）
 → prefill 计算 s_P（剩余未命中 token 决定）
 → P 采样并返回 token 1：t_1 = t_arr + W_P + s_P + t_回传
 → KV 交接 Δ（分块并行传输，见 §3）
 → D 侧等 KV 到齐 + 等 D 调度空位（D 预分配了目标槽位）
 → 第一个 decode 步出 token 2：t_2 = t_1 + Δ_未掩盖 + W_D + t_decode
```

- **首个 ITL = $t_2-t_1$**，包含未被掩盖的交接时间。若 P 边算边分层推送（Mooncake、SGLang layerwise 路线图项），最后一块可用时刻才决定 Δ。
- **TTFT**。上例 $t_1-t_{\rm arr}$ 从网关接收请求起算。若要算客户端 TTFT，应从客户端发出请求起算。首包发出前依赖的 KV 传输可能计入 TTFT。
- **前缀命中改变的不只是计算**。命中的前缀若已全局可复用（Mooncake 全局 KV 池、vLLM MooncakeStore/LMCache 共享池），P 只重算后缀、也只传后缀 KV；D 端是否已有可复用块要单独核对，不能拿 P 命中率扣减传输量（[[PD分离]] §2）。
- 多轮对话场景 vLLM 提供 `bidirectional_kv_xfer`：prefill 反向从 D 拉回上轮 KV，只算新 token。

## 3. 逐实现现状（查新 2026-12-28，区分稳定版/开发分支/论文）

### vLLM：稳定版 v0.36.0（2026-12-25），disagg 仍标 experimental

- **架构四层**：GPU-less render（`vllm launch render`，/render 与 /derender，分词/模板/CPU 解析离开 GPU 节点）→ prefill（`kv_role: kv_producer`）→ decode（`kv_consumer`）→ 路由。官方不内置生产路由，指定 llm-d、NVIDIA Dynamo、production-stack（vllm-stack）等承载；代码在 `vllm/distributed/kv_transfer`，调度侧连接器排传输、worker 连接器与 attention 模块逐层 store/load。
- **拉模式为主**：官方指南原句 "decode pulls the blocks over NIXL before it generates"。配套 `kv_lease_duration`（默认 30 s，P 持块时长）与 `kv_load_failure_policy`（`fail`/`recompute`）。连接器九种：NixlConnector（异步，UCX/GDS 后端）、MooncakeConnector/MooncakePullConnector、LMCacheConnectorV1/LMCacheMPConnector、OffloadingConnector、MultiConnector（`load_policy: range_aware` 分段前缀装载）、FlexKVConnectorV1、MoRIIOConnector（ROCm）、ExampleConnector 与 bench 连接器；生产推荐 NIXL/Mooncake。
- **量级证据**（官方博客 2026-09-29，Llama-3.1-70B）：10k-token 提示交 D 约 3 GB，"all of it lands on TTFT"；无 P2P 的 PCIe L40S 上 8k 提示传约 1.3 s。同箱对照（作者自测 L40S）：collocated p99 ITL 169 ms @ 0.4 req/s vs P/D 25–52 ms；单机 8 卡 AMD MI300X 场景另有 MoRI-IO 博客，goodput 约 2.4 倍。
- **近一年实质变化**：v0.34（2026-11-16）可扩展 KV cache 与分层 offload 打底；v0.35（2026-12-08）`prefill_context_kv_only`（prefiller 只留上下文 KV）与 Kimi K3.1 Pro PD 支持；v0.36 连接器无关的 KV 校验（`enable_kv_checksum`）、NIXL 传输钩子、Mooncake KV 复用、Anthropic 端点 PD 转发；2026-11-28 起 Mooncake EP 作为 MoE all-to-all 后端。vLLM Router（2025-12-13 博客，Rust，SGLang 网关分支）支持 NIXL 与 NCCL（ZMQ 发现）两种分离后端。

### SGLang：稳定版 v1.0.1（2026-12-22），PD 为生产特性

- **P 采样首 token**（文档原句见 §1）。单 token 请求（`max_new_tokens` ≤1）由 P 直接回答、不传 KV，路由用 `--pd-one-token-on-prefill-only` 识别 `prefill_answers_alone`。
- **传输**：`--disaggregation-transfer-backend` 可选 mooncake（默认，`mooncake-transfer-engine-cuda13==0.3.14`）、mooncake_tcp、nixl（UCX 默认/libfabric，GB200/GB300 NVL72 走 MNNVL）、mori、ascend。KV 分块进并行传输队列（`SGLANG_DISAGGREGATION_QUEUE_SIZE` 默认 4）；D 侧预分配目标槽，策略 `--disaggregation-decode-allocation-policy`（`early`/`prefill_complete`/`prefill_start`，后两者避免长 prefill 占槽）。握手走 P 的 bootstrap 端口 + 心跳（默认 5 s × 2 次失败判离线）。
- **近一年实质变化**：v0.5.21（2026-10-02）运行时角色热切换（不用重启改 P/D）；v0.5.22（2026-10-19）长提示负载 PD 吞吐 +27%、p95 TTFT 减半；v1.0.0（2026-12-04）Rust 版 sgl-router，DeepSeek-V4.1-Flash PD（GB300，agentic 多轮）每卡吞吐 +59%；v1.0.1 FA3 draft KV 环 + NIXL PD 传输接入投机解码。路线图（issue #21703，2026-03-30）：optimistic prefill、layerwise/流水线传输、D 侧 RadixCache、HiCache 增量预取。已知问题：#23272（2026-04-20）持续负载下 Mooncake+网关不稳；2026-10-26 修复 drain ack 提前释放的安全缺陷。

### Mooncake（Kimi 服务底座，FAST'25 最佳论文）：推式、分块、与计算重叠

- **KVCache-centric**：CPU/DRAM/SSD 组成全局 KV 池，Conductor 全局调度为每个请求选一对 (P, D) 实例，论文流程三步——先把可复用 KV 尽量传给 P（用传输换重算）；P 以 chunk/layer 完成 prefill、**边算边把输出 KV 流式推给 D**；D 装载后进 continuous batching 生成后续 token。长上下文 prefill 用 CPP（chunked pipeline parallelism）跨节点切分。
- **传输引擎（TE）实测口径**（论文/repo，40 GB 突发）：4×200 Gbps RoCE 87 GB/s、8×400 Gbps RoCE 190 GB/s；支持 TCP/RDMA/EFA/Slingshot/NVMe-oF/NVLink/CXL/Ascend。Kimi K2 在 128 张 H200 上 224k token/s prefill、288k token/s decode（平台方自报口径）。
- **2026 演进**：2026-02-12 加入 PyTorch 生态；2026-11-25 TorchTitan RL 用 TE 做权重同步、Store 做跨 worker KV 复用；2026-12-18 PyTorch 2.16 将 TE 作为 `torch.distributed._transport` 后端。

### DeepSeek：引擎未开源，设计见报告、周边开源

- V3 报告 §3.4：prefill 与 decode 按约 1:10 的卡数比划分部署单元（展开与容量含义见 [[PD配比与容量规划]] §6），prefill 侧设 32 个冗余专家均衡 MoE 负载，MTP 模块兼做投机解码。谁发首 token 未公开（待核实）。
- 开源的传输相关件是 **DeepEP**：normal dispatch（吞吐型）配 prefill、**DeepEP-Lo** 低延迟 kernel 配 decode（预分配固定内存、CUDA Graph 兼容）。注意这是 MoE 的 dispatch/combine 通道，不是 KV 交接；两者在 DeepSeek 风格 EP 部署里并行存在。
- 社区复现（LMSYS 2025-05-05，SGLang，12 节点 96 张 H100）：D 预分配 KV → 握手 → P 计算 → RDMA 非阻塞传输（队列对 + SGE）；每节点 52.3k input token/s、22.3k output token/s（2k 输入，2k 输出，其自报口径），TTFT 2–5 s 是其承认的短板。

## 4. 排查顺序

| 观测 | 先查 | 依据 |
|---|---|---|
| 首 ITL 尖峰只出现在个别请求 | 该请求 KV 传输起止、D 等待、分块队列深度 | 逐请求时间戳（沿 [[PD与RL流水线性能排查]] §3 的 8 个标记点） |
| 首 ITL 尖峰成批出现 | D 侧批次构成、抢占、D 预分配策略 | [[ITL]] §4 |
| 分离后 TTFT 上升（vLLM 式） | 传输链路（"check the transfer before you benchmark anything else"，官方指南原话） | 有效带宽与 P2P 拓扑（`nvidia-smi topo -p2p r`） |
| 输出偶发串字/语义错乱 | KV 块是否传错或 lease 过期 | `enable_kv_checksum`；vLLM issue #43094（思维链模板丢 thinking 段致块错位） |
| 升级滚动后部分请求失败 | 两端连接器版本/策略是否一致 | SGLang 文档：新版拒绝 policy/peer-layout 不匹配，旧版不拒绝 |

> [!note] 补充：本页是机制与证据对照，全部数字为文档/论文口径或官方博客自报，非本机实测（本机无 GPU）。容量与配比推演见 [[PD配比与容量规划]]。

## 内容来源

- vLLM [Disaggregated Prefilling (experimental)](https://docs.vllm.ai/en/latest/features/disagg_prefill/)（latest，查新 2026-12-28）；[vLLM Releases](https://github.com/vllm-project/vllm/releases)（v0.36.0=2026-12-25，v0.35.0=2026-12-08，v0.34.0=2026-11-16）
- vLLM 博客 [Taking vLLM Apart: A Practical Guide to Disaggregated Serving](https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide)（2026-09-29，Martin Hickey/IBM）；[vLLM Router Release](https://vllm.ai/blog/2025-12-13-vllm-router-release)（2025-12-13）
- SGLang [PD Disaggregation 文档](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)；[SGLang Releases](https://github.com/sgl-project/sglang/releases)（v1.0.1=2026-12-22，v1.0.0=2026-12-04）；[PD 路线图 issue #21703](https://github.com/sgl-project/sglang/issues/21703)（2026-03-30）
- Mooncake [GitHub](https://github.com/kvcache-ai/Mooncake)（查新 2026-12-28）与 [FAST'25 论文](https://arxiv.org/abs/2407.00079)（论文文本自行解压核对，请求流程三步与 CPP 为原文摘录）
- [DistServe](https://arxiv.org/abs/2401.09670)（OSDI'24）；[DeepSeek-V3 技术报告 §3.4](https://arxiv.org/html/2412.19437v1)；[LMSYS DeepSeek 部署复现](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)（2025-05-05）

---
相关: [[PD分离]] | [[PD配比与容量规划]] | [[goodput]] | [[TTFT与TPOT]] | [[ITL]] | [[P99延迟]] | [[请求生命周期]] | [[vLLM scheduler]] | [[vLLM与SGLang推理对照]] | [[KV block manager]] | [[chunked prefill]] | [[prefix caching]] | [[PD与RL流水线性能排查]]
