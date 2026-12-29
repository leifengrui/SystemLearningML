# MLA

> **所属章节**: [[整体目录#6. LLM结构|LLM结构]]
> **所属模块**: [[整体目录#二、Transformer & LLM核心结构|02-Transformer与LLM核心结构]]
> **别名**: Multi-head Latent Attention / 多头潜在注意力 / latent KV compression / low-rank KV joint compression / MLA
> **难度**: 高（依赖 [[多头注意力]]、[[KV cache]]、[[自注意力]]、[[RoPE]]）
> **来源** [DeepSeek-V3 技术报告](https://arxiv.org/pdf/2412.19437) · [DeepSeek-V3.2 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) · [vLLM 的 FP8 缓存布局](https://blog.vllm.ai/2025/09/29/deepseek-v3-2.html)

## 1. 一句话定义

**MLA（Multi-head Latent Attention）让多头共用一份低维 KV 表示。** 以 DeepSeek-V3 为例，解码可缓存每层每位置 512 维的 KV 潜向量和 64 维的旋转位置键。它们合计 576 个元素。用上投影恢复每个头的 K/V，或者调整矩阵乘法顺序直接使用潜向量，都能完成注意力计算。

## 2. 工程问题：MLA 到底改了哪些张量、缓存与带宽约束

| 项 | MHA / GQA | MLA | 工程后果 |
|---|---|---|---|
| 缓存内容 | 每个 KV 头的 K、V | 每层每位置共用的潜向量和位置键 | 按实际布局计入量化参数 |
| 每 token 每层 cache 元素数 | MHA $2n_{kv}d_h$（V3 尺寸 32,768）；GQA-8 2,048 | **576** | 显存账见 §4 手算：vs MHA 压 56.9×，vs GQA-8 压 3.56× |
| 投影权重 | 分别投影 Q、K、V | KV 联合下投影，各头再上投影 | 可利用矩阵乘法结合律调整计算顺序 |
| decode 每步的缓存读取 | 正比于 $2n_{kv}d_h t$ | 完整扫描时正比于 $576t$ | 还需单独统计权重读取 |
| attention kernel 形状 | 标准多头 | 权重式=标准多头；吸收式=**MQA 形状**（1 个"头"，头维 512+64） | prefill/decode 两套 kernel（V3.2: FlashAttention/Triton prefill + FlashMLA decode） |
| 与 TP 的交互 | KV 按 kv-head 切分 | latent 被所有头共享，**TP 切头不切 latent**（cache 按 TP rank 复制而非 1/N 分摊） | SGLang 为此引入 **DP attention**（注意力维数据并行，避免 KV 复制；细节待核实版本） |

## 3. 机制：两条计算路径

### 3.1 压缩与解耦（前向结构）

$$c_{KV,t}=W_{DKV}h_t,\qquad k_t^R=\mathrm{RoPE}_t(W_{KR}h_t).$$

需要真 K/V 时上投影：$K_{t,i}=[\,W_{UK,i}\,c_{KV,t}\;;\;k_t^R\,]$、$V_{t,i}=W_{UV,i}\,c_{KV,t}$（每头 $i$ 有自己的 $W_{UK,i},W_{UV,i}$，但从**同一个** latent 出发——这是"latent 共享、头私有上投影"的结构）。Q 侧对称地低秩化：$c_{Q,t}=W_{DQ}h_t\in\mathbb{R}^{1536}$，再上投影出每头 query。

固定位置时，[[RoPE]] 是线性旋转。关键在于不同历史位置使用不同旋转矩阵。若对内容键直接施加 $R_s$，分数中就有 $q_t^\top R_s W_{UK}c_s$，移到查询侧得到的 $W_{UK}^\top R_s^\top q_t$ 随历史位置 $s$ 变化，无法只算一次复用。解耦的位置键单独参与打分。

### 3.2 权重式（prefill，compute-friendly）

将各位置的潜向量展开为逐头 K、V，拼入位置键，再执行多头注意力。prefill 的多个查询可以复用展开结果，代价是额外的中间激活。

### 3.3 吸收式（decode，data-movement friendly）

对查询位置 $t$、历史位置 $s$ 和头 $i$，令 $c_s=c_{KV,s}$。内容分数利用结合律把键的上投影移到查询侧，旋转部分另算。以下略去缩放与掩码。

$$z_{t,s,i}=q_{t,i}^\top W_{UK,i}c_s+(q_{t,i}^{R})^\top k_s^R=(W_{UK,i}^\top q_{t,i})^\top c_s+(q_{t,i}^{R})^\top k_s^R.$$

令 $\alpha_{t,s,i}$ 是沿历史位置归一化后的注意力权重。利用线性性，值上投影可移到加权求和之后。

$$o_t=\sum_i W_{O,i}\sum_s\alpha_{t,s,i} W_{UV,i}c_s=\sum_i W_{O,i} W_{UV,i}\left(\sum_s\alpha_{t,s,i}c_s\right).$$

每个头仍有自己的查询和权重。所有头共用潜向量，无需为每个历史位置、每个头都展开 K/V。这里的吸收是代数变换，实现可分步计算投影。

> [!tip] 什么时候用哪条
> 预填充和解码的查询数、历史长度和可用内核不同。应对目标形状比较展开成本、投影耗时、访存和临时显存。

## 4. 显存 / 带宽账（手算，未实测）

设 61 层，对照模型有 128 个查询头，普通 MHA/GQA 的 K、V 头维均取 128。这是按相同层数构造的对照。MLA 采用 512+64 维。FP8 示例布局含 512 B 内容、16 B 缩放参数和 128 B bf16 位置键，不含 DSA 索引缓存。

**每 token 全模型 cache**（61 层）：

| 方案 | 每 token/层 | 每 token 全模型 | 32K 上下文单请求 | vs MHA |
|---|---:|---:|---:|---:|
| MHA（$n_{kv}=128$） | 65,536 B | 3.81 MiB | 122 GiB | 1× |
| GQA-8 | 4,096 B | 244 KiB | 7.62 GiB | 16× |
| MLA bf16 | 1,152 B | 68.6 KiB | 2.14 GiB | **56.9×** |
| MLA 混合精度主缓存 | 656 B | 39.1 KiB | 1.22 GiB | 99.9× |

推导：MHA 每层 $2\times128\times128=32{,}768$ 元素；MLA 576 元素；比值 $32768/576=56.9$。GQA-8 比值 $2048/576=3.56$。32K 列 = 每 token 值 × 32,768（如 MHA $65{,}536\times61\times32{,}768\approx1.31\times10^{11}$ B ≈ 122 GiB）。

**单步每层完整读取历史缓存的逻辑字节量**（单请求，32,768 个历史位置，每个条目读一次）

- MHA：$65{,}536\times32{,}768\approx 2.15$ GB/层/步。
- MLA bf16 为 $1152\times32768=37.75$ MB。两者比值 56.9，仅比较缓存读取。
- 比较实际解码速度时，两边都要加上各自的投影、权重读取、缓存命中和调度耗时。启用 [[NSA稀疏注意力|DSA]] 后还需要统计索引键的读取量。

> [!warning] 误区：MLA 比 MQA 更省 cache
> 若 MQA 只有一个 KV 头且 K、V 维度都是 128，每位置共 256 个元素，比此处 MLA 的 576 个更少。头数、维度、精度和任务质量都应列明。

## 5. 估算服务实际能放多少请求

- 在上表的单份逻辑缓存基础上，计入 [[KV block manager]] 的块对齐、[[prefix caching]] 的共享量以及索引缓存。可用显存要扣除权重和运行时峰值。
- 若 TP 仅切分查询头，每个 rank 都可能持有相同的潜向量。按真实缓存映射检查复制份数，避免直接除以 TP。
- [[MTP多token预测]] 的验证可能临时写入多条 KV，未接受位置需要失效。压测时分别记录峰值块数与验证结束后的有效块数。

---
相关: [[多头注意力]]、[[KV cache]]、[[自注意力]]、[[RoPE]]、[[NSA稀疏注意力]]、[[MTP多token预测]]、[[decoder-only architecture]]、[[FlashAttention]]、[[KV cache management]]、[[TP PP DP EP推理]]、[[投机解码演进与源码导学]]
