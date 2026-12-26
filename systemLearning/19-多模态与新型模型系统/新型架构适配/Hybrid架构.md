# Hybrid架构

> **所属章节**: [[整体目录#104. 新型架构适配|新型架构适配]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名**: Hybrid SSM-Attention / Transformer-Mamba 混合 / attention+SSM hybrid / Jamba-style 架构 / eidetic+fading memory

## 1. 哪一部分随上下文增长

混合模型将 [[Mamba]] 与 [[自注意力]] 分配到不同层或不同头。SSM 通过定长状态压缩历史，全局注意力可以逐位置读取保留的键值。读配置时先数全局注意力层，再看每层有多少 KV 头。能访问某个位置也不保证模型会准确找回它。

设有 $L_a$ 层全局注意力和 $L_s$ 层 SSM，序列长度为 $T$。固定宽度，忽略投影与 FFN。因果全局注意力的第 $t$ 个位置访问 $t$ 个键，累加为 $T(T+1)/2$。每个 SSM 层扫描 $T$ 步。因此

- prefill 的序列混合计算量是 $O(L_a T^2+L_s T)$。只要保留全局注意力层，长序列仍有二次项。
- 增量 decode 每步需读取全局层的历史 KV，序列混合计算量是 $O(L_a T+L_s)$。滑窗注意力则将每层读取长度限制在窗口内。
- [[MoE]] 决定哪些专家参与计算，与哪几层存 KV 是两个维度。未被本 token 选中的专家也可能驻留显存。

## 2. 从 Jamba 配置算缓存

原始 [Jamba 论文 `3.1](https://arxiv.org/html/2403.19887v1) 和 [Jamba-v0.1 配置](https://huggingface.co/ai21labs/Jamba-v0.1/blob/main/config.json) 给出 32 层、每 8 层中有 **1 层注意力和 7 层 Mamba**。按零起始的 `attn_layer_offset=4` 和 `attn_layer_period=8`，注意力层号是 4、12、20、28。每隔两层使用一次 MoE。

设单请求、无分片，KV 元素各 2 字节。隐藏维 4096 除以 32 个查询头，得到头维 128。每个位置只需存 8 个 KV 头的 K 和 V。于是四层合计每个 token 占

$$
4\times 2\times 8\times128\times 2=16384\ \text{bytes}.
$$

当 $T=256\times1024$，KV 为 4 GiB。同配置 32 层全部改成全局注意力，KV 为 32 GiB。**8 倍比例只适用于这项 KV**。

假设 28 层 Mamba 按参考实现保留卷积宽度 4、状态维度 16、内部宽度 $2\times4096$，两类状态也各用 2 字节。每个通道存 $4+16$ 个数。以下 Python 3 算例仅统计一份当前状态和有效 KV，排除页对齐、前缀副本、权重与工作区。

```python
layers = range(32)
attn = [i for i in layers if i % 8 == 4]
tokens = 256 * 1024
kv = len(attn) * tokens * 2 * 8 * (4096 // 32) * 2
ssm = (len(layers) - len(attn)) * (4096 * 2) * (4 + 16) * 2
assert attn == [4, 12, 20, 28]
assert kv / 2**30 == 4
assert ssm / 2**20 == 8.75
```

### 单卡能否放下

原版 Jamba 约 52B 总参数，每个 token 激活约 12B。全量 BF16 权重粗算 $52\times10^9\times2$ 字节，约 96.9 GiB。原论文的单张 80 GB GPU 方案有 int8 权重前提。部署还需加量化元数据、并发缓存和峰值工作区。

[Jamba-1.5](https://arxiv.org/abs/2408.12570) 的 Large 和 Mini 分别激活 94B 和 12B 参数。论文中 Large 处理 256K 上下文的配置使用 ExpertsInt8 和 8 张 80 GB GPU。这里引用论文配置，未实测容量或速度。

## 3. 相似名称下的结构差异

| 例子 | 要核对的位置 |
|---|---|
| [Falcon-Mamba-7B](https://huggingface.co/tiiuae/falcon-mamba-7b) | 纯 Mamba，可作为无注意力层的对照 |
| [Hymba](https://arxiv.org/abs/2411.13676) | 在层内并列注意力头与 SSM 头，不能按整层替换比例估 KV |
| [SISA](https://arxiv.org/abs/2606.02332) | 将状态转移相关的重要性项写入注意力分数，仍需考察注意力的历史访问 |
| [B'MOJO](https://arxiv.org/abs/2407.06324) | 用显式保留的历史与衰减记忆解释混合结构，具体容量取决于保留策略 |

接入引擎时，先核对精确的 `architectures` 名称，再查 [[Transformer与新型架构适配]] 的版本与缓存说明。

---
相关: [[整体目录#104. 新型架构适配|新型架构适配]] | [[Mamba]] | [[自注意力]] | [[Transformer与新型架构适配]] | [[MoE]] | [[位置编码]] | [[RoPE]] | [[KV cache]] | [[FlashAttention]] | [[autoregressive decoding]]
