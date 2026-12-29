# TTFT与TPOT

> **所属章节**: [[整体目录#5.2 请求生命周期与服务指标|请求生命周期与服务指标]]
> **所属模块**: [[整体目录#五、推理系统|05-推理系统]]
> **别名**: TTFT / TPOT / time to first token / time per output token / 首 token 延迟 / 每 token 生成时间 / 首 token 时延 / 单 token 时延

**TTFT（首 token 延迟）**回答“从发出请求到首次输出等了多久”。**TPOT（后续每个输出 token 的平均耗时）**回答“开始输出后平均多久多出一个 token”。同一条请求可以启动快、中途却卡顿。

## 1. 从时间戳算起

在客户端用同一个单调时钟记录发送时间 $t_0$、首个输出 token 到达时间 $t_1$、最后一个到达时间 $t_n$ 和流关闭时间 $t_{\rm end}$。对成功输出 $n$ 个 token 的请求，

$$
\mathrm{TTFT}=t_1-t_0,\qquad
\mathrm{TPOT}=\frac{t_n-t_1}{n-1}\quad(n>1).
$$

首 token 已经计入 TTFT，后面还剩 $n-1$ 个间隔。相加得 $t_n-t_0=\mathrm{TTFT}+(n-1)\mathrm{TPOT}$。若量到流关闭还需加 $t_{\rm end}-t_n$。只有一个输出时 TPOT 记为缺失，失败请求单列。

## 2. 同一组请求

以下是 10 秒窗口中的合成记录。时间相对各自发出时刻，单位 ms。为便于还原 [[ITL]]，假定每个有效流式块恰好对应一个输出 token，所有请求都在窗口内结束。

| 请求 | 输入 token | 输出到达时刻 | 输出 token | TTFT | TPOT | 最长间隔 |
|---|---:|---|---:|---:|---:|---:|
| A | 128 | 100、140、180 | 3 | 100 | 40 | 40 |
| B | 128 | 200、210、220、330、340 | 5 | 200 | 35 | 110 |
| C | 2048 | 500 起，每 20 一次，直到 640 | 8 | 500 | 20 | 20 |
| D | 128 | 200 | 1 | 200 | — | — |
| E | 128 | 超时，无输出 | 0 | — | — | — |

B 的 TPOT 为 $(340-200)/4=35$ ms，低于 A，却出现了 110 ms 的停顿。C 启动最慢，后续输出最快。[[goodput]] 提供整批 CPU 复算代码。

## 3. 先核对测量边界

- 客户端 TTFT 可含网络、排队、分词、prefill、首 token 采样和回传。服务端从入队起算会漏掉前面的耗时。跨机器按请求 ID 对齐阶段耗时，避免直接相减未同步的时钟。
- [vLLM v0.36.0 的 OpenAI Completions 接收逻辑](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/lib/endpoint_request_func.py) 在首个有效 choices 块触发 TTFT，即便文本为空。若产品关心首个可见字符，还需补记首次可渲染内容到达时间。
- [同版本 calculate_metrics](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py) 使用减去 TTFT 后的延迟除以输出长度减一。优先看服务返回的输出 token 数，必要时按 tokenizer 复算，不能用流式回调次数替代。

## 4. 排查顺序

| 观测 | 先拆分 | 接着核对 |
|---|---|---|
| TTFT 随并发上升 | 排队与实际 prefill 时间 | 同输入长度下的队列深度、调度 token 预算、[[prefix caching]] 命中 token 数 |
| 长输入 TTFT 高 | 总输入与实际重算长度 | 缓存命中后，未命中的后缀仍要访问已有 KV |
| TPOT 随上下文增长 | 活跃序列数和已缓存长度 | 每轮 KV 读取量、显存带宽、跨卡同步和新 prefill 混入 |
| 分离部署后延迟变化 | 首 token 在哪一侧发出 | [[PD分离]] 的 KV 传输与接收端排队可能落在 TTFT 内，也可能拖慢首个后续间隔 |

增大 batch 可让更多请求共用一次权重读取，但每个请求仍要等待这轮执行结束。整机 token/s 的倒数不能当作单请求延迟。系统案例见 [Sarathi-Serve](https://arxiv.org/abs/2403.02310) 和 [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671)。

---
相关: [[整体目录#5.2 请求生命周期与服务指标|推理性能指标]] | [[autoregressive decoding]] | [[ITL]] | [[P99延迟]] | [[goodput]] | [[batching tradeoff]] | [[continuous batching的调度实现]] | [[PD分离]] | [[KV cache]] | [[prefix caching]] | [[vLLM scheduler]] | [[整体目录#5.8 推理量化与低比特计算|量化]] | [[GPU utilization]] | [[SM utilization]] | [[memory bandwidth]]
