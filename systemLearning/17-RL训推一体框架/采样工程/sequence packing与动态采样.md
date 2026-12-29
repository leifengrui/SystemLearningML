# sequence packing与动态采样

> **所属章节**: [[整体目录#85. 采样工程|采样工程]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名**: sequence packing / 序列打包 / padding→packing / 变长样本负载均衡 / Dynamic Sampling / 动态采样 / DAPO 动态采样 / 过滤全对全错组 / timely rollout / RL 采样工程优化
> **难度**: 中高（需懂 [[trajectory generation]]、[[synchronous与asynchronous rollout]]、[[GRPO]]、[[DAPO]]、[[advantage function]]、[[batching strategy]]、[[continuous batching的调度实现]]、[[chunked prefill]]、[[reward hacking]]）

> **所属小节**: §85


## 1. 一句话定义

**Sequence packing** 将变长序列打包，降低 padding 开销，并保留样本边界与位置语义。**DAPO Dynamic Sampling** 过滤组内准确率全 0 或全 1 的 prompt 组，继续采样以填满训练批次。

> [!note] 两篇分工
> 本篇管**样本组织**（packing：注意力边界、位置编码、mask 实现、轨迹记账），动态采样只保留读懂动机所需的最短版本。**过滤条件、补采（resample）、实现边界（组边界、版本混用、容量释放）** 见 [[DAPO动态采样与AsyncFlow实现对照]]。

## 2. 为什么需要它（动机与背景）

### 2.1 RL rollout 变长：padding 浪费严重

LLM-RL 的 response 长度**极度不均**：数学题有的 200 token 解完、有的写到 4096 token 还在推。传统做法把一个 batch 的 response **padding 到最长那条** $L_{max}$ 对齐后堆叠成 `[B, L_max]` tensor 送 forward。短样本被 pad 大量无用 token。

设 batch $B$ 条，长度 $L_1,\ldots,L_B$，$L_{max}=\max_i L_i$。padding 后总 token $=B\cdot L_{max}$，有效 token $=\sum_i L_i$。

**padding 浪费率**：

$$
\text{waste}=1-\frac{\sum_i L_i}{B\cdot L_{max}}=1-\frac{\bar L}{L_{max}}
$$

若 $\bar L=L_{max}/2$，padding 占 token 槽位的 50%。实际算力、显存和带宽节省取决于算子是否跳过 padding、attention 实现及序列分布。

### 2.2 全对/全错组：advantage=0 梯度信号消失

GRPO（[[GRPO]]）对同一 prompt 采 $G$ 条 response，用组内相对差当 advantage $\hat A_i=(r_i-\bar r)/\sigma_r$。二元 reward 的一组回答全对或全错时 $\sigma_r=0$，该组 advantage 取 0、不贡献策略梯度（推导见 §4.3）。DAPO 论文实测随训练进行 accuracy=1 的 prompt 比例上升，有效 prompt 数下降（arXiv:2503.14476 §3.2，Figure 3(b)）。过滤与补采的完整机制见 [[DAPO动态采样与AsyncFlow实现对照]]。

### 2.3 两个浪费的本质：算力 vs 信号

| 浪费 | 性质 | 解法 |
|---|---|---|
| padding 浪费 | **算力/带宽**浪费（pad token 做无用 FLOPs） | sequence packing（拼真实 token 消除 pad） |
| 全对/全错组 | **梯度信号**浪费（advantage=0 无更新） | Dynamic Sampling（丢弃重采，凑有效样本） |

两者正交：packing 治"算力浪费"（本篇），动态采样治"信号浪费"（[[DAPO动态采样与AsyncFlow实现对照]]）。常联合用（partial 凑够就训 + 动态过滤 + packing 提密度）。

### 2.4 为何 RL 中 packing 的收益取决于实际长度分布与实现

预训练和 RL 都需要明确样本边界。若目标是保持独立样本的条件概率，packing 需要隔离跨样本 attention，并按实现正确设置位置与 loss mask。RL 还需按 trajectory 对齐 reward、advantage、行为 logprob 和策略版本。边界可由 block-diagonal mask 或变长 attention 的序列边界元数据表达。 [Transformers padding-free 文档](https://huggingface.co/docs/transformers/v5.14.0/padding_free)


## 3. 核心概念详解

### 3.1 padding → packing

```
padding (传统, 浪费):
  batch = [ resp1(200 tok) | pad.... | resp2(4096 tok) ]   ← 短的被 pad 到 4096
  [B, L_max=4096]: 有效 token 密度 = (200+...+4096)/(B·4096) ≈ 50% (浪费 ~50%)

packing (拼进定长):
  seq = [ resp1(200) | resp2(300) | resp3(1500) | ... ]   ← 多条短 response 拼满 4096
  block-diagonal mask: resp1 只 attend resp1, resp2 只 attend resp2, ... (隔离)
  token 密度提高（取决于打包与边界）, 同样算力跑更多有效 token
```

- **padding**：每条 response pad 到 $L_{max}$，`[B, L_max]`。短样本浪费 $(L_{max}-L_i)$ pad token。
- **packing**：把多条变长 response **拼进一个定长序列**（长度 = packing unit，如 4096/8192），用 **block-diagonal attention mask** 让各 trajectory 只 attend 自己（A 的 token 不看 B）。可减少 padding，实际密度取决于长度分布与打包策略。
- 长短样本**混 pack** 做负载均衡——短样本凑满一个 pack，长样本单独或与短样本凑 pack，避免长尾拖死整 batch（与 [[synchronous与asynchronous rollout]] 的 partial 思路一致）。

### 3.2 RL packing 的 per-trajectory 隔离（与 pretraining packing 的区别）

| 维度 | 预训练 packing | RL packing |
|---|---|---|
| 内容 | 文档或样本 | prompt 和 response 等轨迹 |
| attention 边界 | 根据训练目标决定是否隔离文档 | 要复现独立采样条件分布时隔离轨迹 |
| 记录 | token、位置、loss mask 等 | 额外按轨迹对齐 reward、advantage、行为 logprob 和版本 |
| 边界错误 | 可能改变上下文和训练目标 | 可能改变 logprob、ratio 或 reward 归属 |

RL packing 必须保证：
1. **attention 隔离**：block-diagonal mask，trajectory A 的 token 不 attend B（否则 logp 被污染，详见 [[rollout train reference logprob一致性]]）。
2. **reward/advantage 分段**：每条 trajectory 保留自己的 outcome reward $r_i$、GRPO advantage $\hat A_i$、`old_log_prob`，loss 按 trajectory 分段算 $\frac1{\sum|o_i|}\sum_t\min(\rho_{i,t}\hat A_{i,t},\text{clip}\cdot\hat A_{i,t})$。
3. **position id 重置**：每条 trajectory 在 pack 内从 position 0 重新编号（RoPE position 不跨 trajectory 累加），否则位置编码错位。

### 3.3 Dynamic Sampling（DAPO）：过滤全对/全错组（最短版）

**解法**是 over-sample + 过滤：对每个 prompt 采 $G$ 条后，若该 group **全对或全错**（组内 reward 无差异），**整组丢弃**，**继续采直到凑够"有效 prompt"**（满足 $0<|\{o_i|\text{正确}\}|<G$，advantage 非零）。这保持每 batch 的有效 prompt 数不随训练退化。

> [!note] 分工
> 过滤条件的数学根（$\sigma_r=0\Rightarrow$ advantage 无定义）见本篇 §4.3；过滤时机（pre/post-filter）、补采循环、verl 公开实现的组边界 / 补采额度 / 容量释放 / 版本混用边界，全部集中在 [[DAPO动态采样与AsyncFlow实现对照]]。

### 3.4 过滤时机：pre-filter vs post-filter（最短版）

- **pre-filter**（rollout 阶段当场过滤）：采完一个 group 立刻判 reward、全对/全错当场丢，不浪费训练算力；代价是 rollout 端必须能算 reward（verifier 集成在 rollout 侧）。
- **post-filter**（成 batch 后过滤）：实现简单，但被丢样本的**采样算力**已浪费。

两种时机都要生成候选，丢弃比例与补采方式共同决定开销；DAPO 论文未规定过滤所在进程。对照与实现证据见 [[DAPO动态采样与AsyncFlow实现对照]]。

### 3.5 padding vs packing 算术强度对比

LLM 推理/训练的线性层是 **memory-bound**（权重加载是瓶颈，算术强度 AI = FLOPs/bytes $\propto$ token 数）。详见 [[continuous batching的调度实现]]、[[chunked prefill]] 的算力带宽分析。

- **padding**：处理 $B\cdot L_{max}$ 个 token，但只有 $\sum L_i$ 个有效。权重加载次数不变，但 **pad token 做无用 FLOPs**、占无用带宽。**有效算术强度** $=\sum L_i / (\text{weight bytes})$ 被 pad 稀释。
- **packing**：把同样显存/算力预算填满**有效 token**（无 pad），**有效算术强度** $\to L_{max}/(\text{weight bytes})$（满载）。同样算力跑更多有效 token。

在假设每个 token 槽位成本相同且完全填满的理想模型中，有效 token 槽位比例可提高至 $1/(1-\text{waste})$ 倍。实际吞吐收益必须测量。详见 §4.2。

### 3.6 为何 RL 需要 packing（rollout 变长 vs 预训练定长）

预训练的 sequence length 常固定（如 2048/4096），doc 拼接后切等长，padding 少。**RL rollout 变长且不可预测**（§2.1），同一 group 的 $G$ 条 response 长度都可能差 10×，padding 对齐到最长浪费尤其严重，故 RL 中 packing 的收益取决于实际长度分布与实现。混长短 pack 均衡负载见 §3.1。

### 3.7 mask 与位置编码的实现路径（verl 源码，commit `1ec15fed`，2026-11）

保留样本边界有两条实现路径，数学上等价于 block-diagonal + 因果 mask：

| 路径 | 做法 | 出处 |
|---|---|---|
| **稠密 mask** | 构造 $[L,L]$ 的 block-diagonal mask 显式传入 attention | 本篇 §5.1 示例；适合调试与不支持 varlen 的后端 |
| **varlen（变长）路径** | 不传 attention mask，把多条序列拼成 `[1, total_nnz]`，配 `cu_seqlens`（每条序列的起止偏移）与重置的 `position_ids`，由 flash-attention varlen kernel 按段计算——段内因果、段间隔离，不物化 $[L,L]$ mask | verl FSDP/Megatron 引擎的 `use_remove_padding` 路径 |

verl（[verl 源码](https://github.com/verl-project/verl/tree/1ec15fed25f3fbdb79b15b8e4213292d9038e2d3)，主库 commit `1ec15fed`）的静态源码观察：

- **batch 组装**：`verl/utils/dataset/dataset_utils.py` 的 `collate_variable_batch` 把变长样本收进 **jagged nested tensor**，1-D 字段（`input_ids`、`position_ids`）的样本边界由 `offsets()`（即 cu_seqlens）保留。
- **forward**：`verl/workers/engine/fsdp/transformer_impl.py`（`pad_mode == NO_PADDING`）从 `input_ids.offsets()` 取 `packed_cu_seqlens`，传 `attention_mask: None` + `input_ids` + `position_ids` 以启用 varlen attention（源码注释明确写 "only pass input_ids and position_ids to enable flash_attn_varlen"），可选把 `cu_seqlens` 一并传给模型。
- **position_ids 重置**：rollout 侧每条 request 用 `compute_position_id_with_mask`（`verl/utils/model.py`，`clip(cumsum(attention_mask)-1, min=0)`）生成——按样本各自算，天然从 0 起；packing 路径里 `verl/models/mcore/util.py` 对每段直接写 `torch.arange(seqlen)`，段与段互不累加。尾部补偿 padding（`pad_packed_inputs`，`verl/workers/engine/utils.py`）的 position 也从 0 重新起算，**pad 自成一段**而不是延长最后一条真实序列。
- **位置编码语义**：verl 在 packed 布局中保留 3-D position_ids（mRoPE，视觉模型）与 1-D 两种形态，均按段重置。

同一事实的另一种表述：**"packing 正确性 = mask 边界 + 位置重置 + 分段记账三件事一起做"**，verl 的 varlen 路径把前两件合并进 cu_seqlens + position_ids 的约定里（推导见 §4.4，代码见 §5）。


## 4. 数学原理 / 公式

### 4.1 推导：padding 浪费率

设 batch $B$ 条 response，长度 $L_1,\ldots,L_B$，$L_{max}=\max_i L_i$，均值 $\bar L=\frac1B\sum_i L_i$。

padding 对齐到 $L_{max}$，总 token $N_{pad}=B\cdot L_{max}$，有效 token $N_{useful}=\sum_i L_i=B\bar L$。

**浪费率**：

$$
\boxed{\;\text{waste}=1-\frac{N_{useful}}{N_{pad}}=1-\frac{B\bar L}{B\cdot L_{max}}=1-\frac{\bar L}{L_{max}}\;}
$$

- $\bar L=L_{max}$（等长）：waste=0（无浪费）。
- $\bar L=L_{max}/2$（高度变长）：waste=0.5（**浪费一半**）。
- $\bar L=L_{max}/4$（极端变长，长尾主导）：waste=0.75（浪费 3/4）。

实际浪费率由工作负载中的长度分布决定。

### 4.2 推导：packing 的有效吞吐提升

memory-bound 线性层：算术强度 $\text{AI}=\text{FLOPs}/\text{bytes}\propto$ token 数（权重加载一次，跑 $N$ 个 token）。**有效吞吐** $\propto$ 有效 token 数 / 时间。

设同算力预算（同卡同时间 $T$）能处理的**总 token 上限** $N_{budget}=T\cdot\text{throughput}$（受带宽/算力上限）。

- **padding**：处理 $B\cdot L_{max}\le N_{budget}$ 个 token，其中有效 $\sum L_i=B\bar L$。受 $B\cdot L_{max}\le N_{budget}$ 约束 → $B\le N_{budget}/L_{max}$ → 有效 token $\le (N_{budget}/L_{max})\bar L=N_{budget}\cdot(\bar L/L_{max})$。

- **packing**：处理全是有效 token，$\sum L_i\le N_{budget}$ → 有效 token $\le N_{budget}$。

**有效吞吐提升**：

$$
\boxed{\;\text{speedup}_{\text{useful}}=\frac{N_{budget}}{N_{budget}\cdot(\bar L/L_{max})}=\frac{L_{max}}{\bar L}=\frac{1}{1-\text{waste}}\;}
$$

- waste=0.5：speedup=2×（有效吞吐翻倍）。
- waste=0.75：speedup=4×。

该比值是等 token 槽位成本、完全填满且执行路径不变时的理想上限示例。实际 attention、padding 跳过、调度、packing 不完全以及核函数实现都会改变性能；应使用同一工作负载实测。

### 4.3 推导：全对/全错组 advantage=0（Dynamic Sampling 的数学根）

GRPO 的 advantage $\hat A_i=(r_i-\bar r)/\sigma_r$。设 group $G$ 条 reward $r_1,\ldots,r_G$。

**全对**（accuracy=1，$r_1=\ldots=r_G=1$）或**全错**（accuracy=0，$r_1=\ldots=r_G=0$）：

$$
\bar r=\frac1G\sum_j r_j=r\ (\text{常数}),\quad \sigma_r=\sqrt{\frac1G\sum_j(r_j-\bar r)^2}=\sqrt{0}=0
$$

$$
\hat A_i=\frac{r_i-\bar r}{\sigma_r}=\frac{0}{0}\ \text{（无定义）}\ \Rightarrow\ \hat A_i:=0\ \text{（工程取 0）}
$$

PPO/GRPO 的 advantage 加权策略目标中，$\hat A_t=0$ 时该组的对应梯度为 0。批次中的有效样本数因此减少；独立的 KL 和其他损失项仍可能产生梯度。**Dynamic Sampling 的约束** $0<|\{o_i|\text{正确}\}|<G$ 保证 $\sigma_r>0$ → advantage 非零 → 有梯度信号。基于此数学根的过滤与补采工程见 [[DAPO动态采样与AsyncFlow实现对照]]。

### 4.4 推导：RL packing 的 block-diagonal mask 与 per-trajectory 隔离

设一个 pack 内拼了 $K$ 条 trajectory，第 $k$ 条长 $L_k$，pack 总长 $L=\sum_k L_k$。token $i$ 属于 trajectory $\tau(i)$（其起止 $[s_{\tau(i)},e_{\tau(i)}]$）。

**block-diagonal attention mask**（让 trajectory 内自回归 attend、跨 trajectory 不 attend）：

$$
M_{ij}=\begin{cases}0,&\tau(i)=\tau(j)\text{ 且 }j\le i\ (\text{同 trajectory, 因果})\\-\infty,&\text{否则}(\text{跨 trajectory 或 }j>i,\ \text{屏蔽})\end{cases}
$$

即 $M_{ij}=0$（允许 attend）当且仅当 $i,j$ 同属一条 trajectory 且 $j\le i$；否则 $=-\infty$（屏蔽）。

**per-trajectory 记账**：第 $k$ 条 trajectory 的 token 级 ratio/advantage：

$$
\rho_{k,t}=\frac{\pi_{\theta_{new}}(o_{k,t})}{\pi_{\theta_{old}}(o_{k,t})},\quad \hat A_{k,t}=\frac{r_k-\bar r_k}{\sigma_{r,k}}\ (\text{GRPO 组内, }r_k\text{ 是该 trajectory 的 outcome reward})
$$

loss 按 trajectory 分段：

$$
L=\frac{1}{\sum_k L_k}\sum_k\sum_{t=1}^{L_k}\min(\rho_{k,t}\hat A_{k,t},\ \text{clip}(\rho_{k,t},1-\varepsilon,1+\varepsilon)\hat A_{k,t})
$$

**关键**：若 mask 没 block-diagonal（trajectory A token attend B），则 $\log\pi_{\theta}(o_{A,t})$ 被污染（混入 B 的 KV）→ ratio $\rho_{A,t}$ 失真 → IS 修正错（与 [[rollout train reference logprob一致性]] 的 logp 污染同构）；reward $r_k$ 若归属错位（A 的 reward 算给 B）→ advantage $\hat A_{k,t}$ 错。故 RL packing 的 mask + 分段记账是正确性的前提，不止 throughput 优化。

**分段记账的落地**（verl 主库 commit `1ec15fed` 静态观察）：`old_log_probs`、`advantages`、`response_mask` 等字段与 token 一一对应，以 nested tensor 进 worker，`verl/workers/utils/losses.py` 里 `data.select(...).to_padded_tensor()` 还原成 `[B, L]` 逐 token 记账；归一化由 `verl/trainer/ppo/core_algos.py` 的 `agg_loss` 按 `loss_agg_mode` 聚合（`token-mean` 除以全 batch 有效 token 数 `batch_num_tokens`，另有 `seq-mean-token-sum` 等序列级口径）。也就是说：**样本隔离靠 mask/位置，归属正确靠逐 token 字段对齐，归一口径靠 loss_agg_mode 显式选择**——三者共同保证 packing 后 loss 与逐条独立 forward 等价（在 `token-mean` 口径下）。


## 5. 代码示例（可选）

### 5.1 sequence packing 的 attention mask 构造

```python
import torch

def build_block_diagonal_mask(lengths, L_max):
    # lengths: 每条 trajectory 的长度 [L_1, L_2, ...], sum <= L_max
    # 返回 [L_max, L_max] 的 attention mask, block-diagonal (trajectory 间不 attend)
    mask = torch.full((L_max, L_max), float('-inf'))
    offset = 0
    for L in lengths:
        # 该 trajectory 占 [offset, offset+L), 内部自回归 (下三角允许 attend)
        mask[offset:offset+L, offset:offset+L] = torch.triu(
            torch.full((L, L), float('-inf')), diagonal=1
        )  # diagonal=1: 上三角(不含对角)屏蔽 -> 自回归
        offset += L
    # pack 尾部 padding 位 (offset:L_max) 全屏蔽 (-inf)
    return mask  # 0=允许 attend, -inf=屏蔽

# 例: 3 条 trajectory 拼进 L_max=8, 长度 [2, 3, 1], 尾部 2 位 pad
mask = build_block_diagonal_mask([2, 3, 1], L_max=8)
# block 0 (traj1, idx0-1) 只 attend 自己, block 1 (traj2, idx2-4) 只 attend 自己,
# block 2 (traj3, idx5) 只 attend 自己, idx6-7 (pad) 全屏蔽 -> 隔离 + 无 pad 浪费
```

CPU 验证通过（2026-11-23，torch 2.x）：断言了 traj1 因果（`mask[1,0]==0`、`mask[0,1]==-inf`）、跨 traj 屏蔽（`mask[3,0]==-inf`）、pad 行列全屏蔽。

同一边界的 varlen 表达（生产路径，见 §3.7 verl 证据）：

```python
# cu_seqlens = [0, 2, 5, 6] 编码与上例相同的 3 段边界; flash_attn_varlen_func(cu_seqlens=...)
# 段内因果 + 段间隔离, 与 block-diagonal mask 数学等价, 无需物化 [L, L] mask
lengths = [2, 3, 1]
cu_seqlens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)))  # [0,2,5,6] (已验证)
packed_position_ids = torch.cat([torch.arange(L) for L in lengths])     # [0,1,0,1,2,0] (每段重置, 已验证)
```

### 5.2 RL packing 的 per-trajectory 分段记账（概念示意，非可运行）

```python
def packed_rl_loss(packed_tokens, lengths, rewards, old_logps, theta_new):
    # packed_tokens: [L] 拼接的 token, lengths: 各 trajectory 长 [L_k], rewards: 各 outcome [r_k]
    new_logps = theta_new.logp(packed_tokens)          # 一次性 forward 整个 pack (省算力)
    # 按 trajectory 分段算 ratio/advantage (不能混)
    offset = 0
    loss, n_tok = 0.0, 0
    r_mean = rewards.mean(); r_std = rewards.std() + 1e-8  # GRPO group baseline
    for k, L in enumerate(lengths):
        sl = slice(offset, offset + L)
        ratio = (new_logps[sl] - old_logps[k]).exp()       # 该 trajectory 的 ρ
        adv = (rewards[k] - r_mean) / r_std                 # 该 trajectory 的 advantage
        adv = adv.expand(L)                                   # sequence-level advantage 广播到 token
        loss_k = (-torch.min(ratio * adv,
                             ratio.clamp(1-EPS, 1+EPS) * adv)).sum()  # PPO clip
        loss = loss + loss_k; n_tok += L; offset += L
    return loss / n_tok   # token-level 归一 (呼应 DAPO Token-Level Loss)
```

### 5.3 Dynamic Sampling 的过滤循环

过滤 + 补采的算法循环、误区与 verl 实现证据已集中到 [[DAPO动态采样与AsyncFlow实现对照]]（避免两篇重复维护）。


## 6. 与其他知识点的关系

- Packing 后仍需用原目标函数的有效 token 或序列数归一化，见 [[梯度累积与有效batch]]。

- **上游（依赖）**: [[trajectory generation]]（采的就是变长 response）、[[sampling throughput]]（packing 提有效吞吐）、[[batching strategy]]（packing 是 batch 组成策略）、[[continuous batching的调度实现]]（rollout 端变长混合调度）、[[chunked prefill]]（变长混合的算力带宽分析）、[[GRPO]]（group sampling + group-mean baseline，全对/全错组失效）、[[verifier与function reward]]（Dynamic Sampling 靠 rule-based verifier 判全对/全错）。
- **下游（应用）**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]] 采样工程、[[DAPO]]（Dynamic Sampling 是其四技术之一）、[[synchronous与asynchronous rollout]]（partial 常配动态采样 + packing）、[[整体目录#79. GRPO 体系|GRPO体系]]（GRPO 的采样补丁）。
- **对比 / 易混**:
  - **RL packing vs 预训练 packing**：两者都要遵守目标要求的注意力边界；RL 还需按 trajectory 记录 reward、advantage、行为 logprob 和版本。详见 §3.2。
  - **Dynamic Sampling vs [[rollout worker]] 端 continuous batching**：前者是**样本有效性**过滤（丢无信号组）；后者是**采样吞吐**调度（请求动态进出）。正交，常联合（边采边筛）。
  - **Dynamic Sampling vs Overlong Reward Shaping**：前者丢"无信号"组（advantage=0）；后者处理"超长截断"样本的 reward 噪声。两者都是 DAPO 技术，治不同浪费。
  - **本条 vs [[DAPO动态采样与AsyncFlow实现对照]]**：本条管**样本组织**（packing 的 mask、位置、记账），后者管**样本选择**（过滤条件、补采、组边界/版本/容量实现边界）。
  - **本条 vs [[synchronous与asynchronous rollout]]**：后者讲采训**时序**（同步/异步/partial），本条讲采好后怎么组织 forward。partial（凑够就训）常配 dynamic sampling（凑的是有效样本）+ packing（凑的是高密度 token）。

- **三篇互链**: [[synchronous与asynchronous rollout]]（partial + 动态采样 + packing 联合）、[[verifier与function reward]]（verifier 判 reward 决定动态采样过滤）、[[DAPO动态采样与AsyncFlow实现对照]]（本条的样本选择侧姊妹篇）。


## 7. 常见误区与易错点

（"packing 就是简单拼接""position id 跨 trajectory 累加"两个误区已分别在 §2.4/§3.2/§4.4、§3.2 必须保证第 3 条展开；"post-filter 等价 pre-filter"及动态采样的另两个误区移至 [[DAPO动态采样与AsyncFlow实现对照]]。）

> [!warning] 误区 2：packing 一定提速 2×
> 仅 memory-bound 场景且 waste 高时。compute-bound 场景（算力是瓶颈）packing 收益小（pad token 也耗算力但权重已加载，省的是带宽不是算力）。且 packing 有 mask 构造/分段记账开销。极端等长（waste=0）packing 反增开销。收益 $\propto 1/(1-\text{waste})$，看变长程度。详见 §4.2。

> [!warning] 误区 4：varlen 路径没有 mask，所以没有样本隔离
> 有。隔离从稠密 $[L,L]$ mask 转移进了 `cu_seqlens` + 重置的 `position_ids` 的约定里：varlen kernel 按段计算，段间不 attend、段内因果，与 block-diagonal mask 数学等价（见 §3.7、§4.4）。删掉 mask 张量 ≠ 删掉隔离语义；漏传 cu_seqlens 或 position 不重置才是真错误。


## 8. 延伸细节

### 8.1 packing 与 continuous batching / chunked prefill 的关系

rollout 端（vLLM/SGLang）的采样吞吐受 [[continuous batching的调度实现]]（请求动态进出）+ [[chunked prefill]]（长 prompt 切块与 decode 混）影响。packing 是**训练/重算侧**的变长优化（把采好的多条 response 拼进 forward 序列），与 rollout 端的 continuous batching 正交——一个管"怎么采"，一个管"采好后怎么 forward"。两者都解决变长，但层面不同。详见 [[continuous batching的调度实现]]、[[chunked prefill]]。

### 8.2 DAPO 四技术与本条的耦合

DAPO（arXiv:2503.14476）四技术中与本条（样本组织）直接相关的是 **Token-Level Policy Gradient Loss**：loss 按**总 token 数** $\sum|o_i|$ 归一（而非 GRPO 的 sample-level 先 per-sequence mean 再平均），长样本的每个 token 等权贡献——与 packing 的"按 trajectory 分段、token 级归一"天然契合。本篇 §5.2 的 `loss/n_tok` 即 token-level 归一；verl 的对应配置是 `loss_agg_mode="token-mean"`（`agg_loss` 除以全 batch 有效 token数，见 §4.4）。其余三项技术（Dynamic Sampling、Clip-Higher、Overlong Reward Shaping）见 [[DAPO动态采样与AsyncFlow实现对照]] 与 [[DAPO]]。

### 8.3 timely rollout 的工程含义

最短版：pre-filter 要求 reward 在采样时就可得（verifier 集成在 rollout 侧，详见 [[verifier与function reward]]）。verl V1 甚至在配置层强制了这一前提——`algorithm.filter_groups` 开启时 assert "requires the reward metric at sampling time"（colocated reward model 只在采样后算 reward，不被允许）。完整时机对比与实现证据见 [[DAPO动态采样与AsyncFlow实现对照]]。

### 8.4 内容来源

- packing 的 mask / position_ids / 分段记账的 verl 源码证据：主库 commit `1ec15fed`（2026-11-09）静态阅读，未运行 GPU 训练；文件与行级出处见 §3.7、§4.4。
- padding 浪费率与吞吐推导为理想模型（§4.1、§4.2 均已标明假设）。
- DAPO 动态采样的定义见 [DAPO 论文](https://arxiv.org/abs/2503.14476)；过滤与补采的实现对照集中在本小节 [[DAPO动态采样与AsyncFlow实现对照]]。

---
相关: [[整体目录#85. 采样工程|采样工程]] | [[DAPO动态采样与AsyncFlow实现对照]] | [[trajectory generation]] | [[sampling throughput]] | [[batching strategy]] | [[continuous batching的调度实现]] | [[chunked prefill]] | [[GRPO]] | [[DAPO]] | [[synchronous与asynchronous rollout]] | [[verifier与function reward]] | [[rollout train reference logprob一致性]] | [[reward hacking]]
