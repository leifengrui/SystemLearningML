# ITL

> **所属章节**: [[整体目录#5.2 请求生命周期与服务指标|请求生命周期与服务指标]]
> **所属模块**: [[整体目录#五、推理系统|05-推理系统]]
> **别名**: ITL / inter-token latency / token 间延迟 / 逐 token 间隔 / inter-token delay / token-to-token latency

**ITL（Inter-Token Latency）** 是同一请求相邻输出 token 的到达间隔。用户抱怨“中途停了一下”时，保留每个间隔的发生时间，才能查出平均速度掩盖的停顿。

## 1. 一次停顿怎样被均值掩盖

沿用 [[TTFT与TPOT]] 的 10 秒样本。请求 B 在发送后 200、210、220、330、340 ms 收到 5 个 token。相邻时刻相减得到 10、10、110、10 ms。第一个 200 ms 属于 TTFT。

对 $n>1$ 的逐 token 输出，记第 $i$ 次到达为 $t_i$。间隔 $d_i=t_i-t_{i-1}$ 从 $i=2$ 开始，累加时中间时刻抵消，所以

$$
\frac{\sum_{i=2}^{n}d_i}{n-1}=\frac{t_n-t_1}{n-1}=\mathrm{TPOT}.
$$

B 平均 35 ms，最大 110 ms。若要求平均不超过 40 ms，B 达标。若还要求任一次停顿不超过 80 ms，B 就不达标。两种口径的成本差异见 [[goodput]]。

## 2. 聚合前先选统计单位

| 问题 | 对这批样本怎么计算 |
|---|---|
| 一条多 token 请求平均多快？ | 先算各请求 TPOT，再对 A、B、C 等权平均，$(40+35+20)/3\approx31.7$ ms |
| 随机一个后续间隔多长？ | 合并 13 个间隔，$(80+140+140)/13\approx27.7$ ms。长输出权重更大 |
| 有多少请求曾卡顿超过 80 ms？ | 在有后续间隔的三条成功请求中按最大间隔判断，只有 B，即 $1/3$ |

D 只有一个 token，E 失败，都没有后续间隔。若按所有尝试统计，需另说明这两类请求的处理。

## 3. 流式块和 token 怎么区分

[vLLM v0.36.0 的 OpenAI Completions 客户端](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/lib/endpoint_request_func.py) 记录相邻有效流式块的时间差。若 B 的后四个 token 合并为两个块，在 220、340 ms 到达，则客户端只能量到 20、120 ms。后续四个 token 的平均时间仍可按总时长估算，原始四个间隔已无法恢复。

记录请求 ID、块序号、单调时间戳、每块新增 token 数（若可得）和累计输出长度。无 token 明细时报告块间隔。投机解码、代理缓冲与客户端批量读取都可能改变块边界。

## 4. 用同一时段的证据定位尖峰

- **仅一条请求慢**。查该请求在 [[vLLM scheduler]] 的调度记录，是否暂停、被抢占、恢复后重算。对比 [[KV block manager]] 的块余量。
- **同一实例多个请求同时慢**。对齐慢轮次的 decode 序列数、[[chunked prefill]] token 数和执行耗时。RL rollout 还应核对 [[RL权重同步]] 起止时间。
- **服务端生成平稳、客户端成批到达**。继续拆网关 flush、网络和消费线程。若无服务端时间戳，单凭尖峰形状无法归因。

[关于流式体验与 SLO 的研究](https://arxiv.org/abs/2410.14257) 还讨论了用更贴近用户感知的连续输出要求评价系统。

---
相关: [[整体目录#5.2 请求生命周期与服务指标|推理性能指标]] | [[TTFT与TPOT]] | [[P99延迟]] | [[goodput]] | [[continuous batching的调度实现]] | [[chunked prefill]] | [[KV block manager]] | [[cache eviction与swap offload]] | [[vLLM scheduler]] | [[PD分离]] | [[autoregressive decoding]]
