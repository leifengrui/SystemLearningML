# Transformer与新型架构适配

> **所属章节**: [[整体目录#104. 新型架构适配|新型架构适配]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名**: 训推框架对 SSM/Mamba 的支持 / SSM 系统适配 / Mamba serving / 新架构引擎改造 / vLLM Mamba / SGLang Mamba

## 1. 先看模型类，再看缓存类型

对自回归的 [[Mamba]] 和 [[Hybrid架构]]，prefill 消费已知输入，decode 继续逐步采样。[[continuous batching的调度实现]] 仍需管理请求进出。关键变化是同一请求可能同时拥有逐位置增长的 KV 和原地更新的递归状态。

以下是固定版本的源码观察，不能直接推出目标设备、量化组合或推理吞吐。

| 核对点 | 证据及边界 |
|---|---|
| vLLM v0.36.0 | [注册表](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/registry.py#L149) 中有 `Mamba2ForCausalLM`、`NemotronHForCausalLM`。`JambaForCausalLM`、`MambaForCausalLM`、`FalconMambaForCausalLM` 位于[历史支持表](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/registry.py#L985-L988)，标为 0.34.0。后面三类若走其他后端，需要单独验证 |
| SGLang v0.5.6 | [Nemotron-H](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/models/nemotron_h.py#L313-L353) 中的 `NemotronHMambaDecoderLayer` 使用 `MambaMixer2` 和 `Mamba2AttnBackend`。该路径仅说明这个具体架构的实现 |
| mamba-ssm v2.2.4 | [作者 CUDA 安装说明](https://github.com/state-spaces/mamba/tree/v2.2.4#installation) 列出 Linux、NVIDIA GPU、PyTorch 1.12+ 与 CUDA 11.6+。其他框架的自带内核各有要求 |

## 2. 一份状态有多大

按作者参考实现逐张量计数。固定一个请求、一层、一个未分片模型。$W$ 为卷积宽度，$N$ 为状态维度，$b_c,b_s$ 为卷积和 SSM 状态每元素字节数。

- [Mamba-1](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba_simple.py#L236-L248) 的内部宽度为 $D$。卷积保存每通道 $W$ 个值，SSM 保存每通道 $N$ 个值，共 $DWb_c+DNb_s$ 字节。
- [Mamba-2](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba2.py#L326-L338) 有 $H$ 个 SSM 头，每头宽 $P$，$G$ 个分组。SSM 张量形状为 $(H,P,N)$。卷积还覆盖分组的 $B,C$ 两路，各宽 $GN$。故总量为 $(HP+2GN)Wb_c+HPNb_s$ 字节。

当前状态大小与已消费长度无关。多个请求、层、快照需要按实际份数累加。[[Hybrid架构]] 中还要加上注意力层的 [[KV cache]]。具体引擎可能采用不同卷积布局、状态精度和页对齐。

[vLLM v0.36.0 CacheConfig](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py#L294-L321) 将 `mamba_cache_dtype` 与 `mamba_ssm_cache_dtype` 分开，另有页填充和前缀检查点设置。做预算时应记录实际生效的精度与页大小，避免把逻辑字节数直接当成分配量。

## 3. 调度与正确性检查

| 场景 | 要保留的语义 | 可做的对照 |
|---|---|---|
| [[chunked prefill]] | 同一请求从上一块的卷积历史和递归状态继续。打包不同请求时要在边界重置 | 同一输入整段与分块，比较尾部 logits |
| 动态组批 | 物理行号可变，状态必须跟随请求。结束或取消后复用槽位要初始化 | 交换两条请求的批内顺序，再与单独运行对比 |
| 前缀共享 | KV 与状态应对应同一逻辑位置。分支写入不能破坏共享快照 | 两个相同前缀、不同后缀的请求，分别开关前缀复用 |
| 抢占或投机回退 | 原地更新后，只改序列长度不能回到旧状态。可恢复快照后重算缺失段 | 强制回退若干 token，与从头计算接受前缀的结果比较 |

比较时固定权重、输入、位置与 dtype，关闭随机采样，按精度设置数值容差。先查首次偏离的位置，再看 TTFT 和吞吐。SSM 本身带有顺序依赖，混合模型的注意力层仍要按训练配置处理 [[位置编码]]。

## 4. 训练如何切序列

递推跨块存在依赖，但上下文并行有多种实现。[Megatron Core 0.16.0 的 MambaContextParallel](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.16.0/megatron/core/ssm/mamba_context_parallel.py#L129-L190) 在卷积与 SSM 前通过 all-to-all 将序列分片重排为隐藏维分片，计算后再反向重排。各 rank 能处理完整时间轴上的部分通道。分析通信时要看重排的激活量，不能只算一个边界状态。

例如两卡、序列长 1024、隐藏宽 4096，忽略批维和分组复制。每卡的 $512\times4096$ 可重排为 $1024\times2048$。两种布局元素总数相同，但重排涉及跨卡传输。真实实现还要处理分组、头数整除和序列顺序。

对比 [[Diffusion LLM缓存与调度]] 时，先确认历史位置是否会随下一轮输入改变。因果递推可接续已经确定的前缀，双向去噪则需要单独验证缓存是否仍有效。

---
相关: [[整体目录#104. 新型架构适配|新型架构适配]] | [[Mamba]] | [[Hybrid架构]] | [[新模型接入]] | [[KV cache]] | [[PagedAttention]] | [[continuous batching的调度实现]] | [[autoregressive decoding]] | [[CUDA stream与event]] | [[位置编码]] | [[RoPE]] | [[FlashAttention]] | [[chunked prefill]]
