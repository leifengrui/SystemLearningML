# 多模态sequence packing

> **所属章节**: [[整体目录#101. 多模态 batching|多模态batching]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 多模态 sequence packing / 跨样本注意力隔离 / varlen

## 1. 两套边界

一条样本可含多张图和一段对话。[[ViT与vision encoder]] 处理不同图时，按图或模型指定的视觉单元隔离注意力。语言模型接收图文后按**样本**隔离，同一对话里的回答仍需看到之前的多张图。两边的序列长度和分界点通常不同。

以图像向量直接插入文本的模型为例。第一条有两张图，各占 256 个位置，另有 88 个文本及特殊位置，合计 600。第二条含一张图，占 256 个位置，另有 44 个位置，合计 300。解码器的累计长度是 `[0, 600, 900]`。三张图在合并前若各有 1024 个 patch，视觉侧逐图边界则是 `[0, 1024, 2048, 3072]`。

## 2. 打包时要同步改什么

| 对象 | 操作与检验 |
|---|---|
| 注意力 | 普通因果解码器只允许位置 $i$ 读取同一样本的 $j\le i$。全局下三角会让后一个样本读到前一个。若模型另有视觉双向区间，仍按原模型生成样本内规则 |
| 位置编码 | 保留每条独立前向产生的位置语义。使用多轴位置编码时，保留时间、高、宽三轴与原网格的映射，单个全局 `arange` 无法表达 |
| 图像映射 | 按打包后的样本顺序重排媒体、网格、占位符和特征。每张图逐一核对，防止总数匹配却串图 |
| 训练标签 | 只监督配方指定的目标。常见指令微调屏蔽图片、提示和填充。若 loss 内部执行 next-token shift，将每个样本的首个 label 置为忽略值，避免前一条末尾预测下一条开头 |
| 归一化 | 按实际监督位置或有效序列数聚合，见 [[token-level与sequence-level objective]]。RL 还需同步重排旧 logprob、优势、组 ID 和动作 mask |

[FlashAttention v2.7.4.post1](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/flash_attn/flash_attn_interface.py) 的 varlen 路径通过累计长度提供分段信息。普通自注意力时 Q/K 的累计长度相同，还需正确设置因果标记。显式构造 $900\times900$ 稠密 mask 可做正确性对照，但内核若仍算完整矩阵，未必节约计算。

## 3. 算清节约量

补齐到 600 时需要 $2\times600=1200$ 个槽位，其中 $300/1200=25\%$ 为填充。按完整方阵计，原来是 $2\times600^2$ 对，按段计算则为 $600^2+300^2$ 对。若只统计因果可见对，每段应改用 $n(n+1)/2$。这些是理论计数。若原实现已去填充，或瓶颈在媒体解码，实际收益会不同。

## 4. CPU 验证

PyTorch 2.8，比较分开计算与打包计算的输出，再扰动第一条样本。布尔 mask 中 True 表示允许访问，这是 `scaled_dot_product_attention` 的约定。

```python
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

torch.manual_seed(0)
x = torch.randn(1, 1, 5, 4)
ids = torch.tensor([0, 0, 0, 1, 1])
allow = (ids[:, None] == ids[None, :]).tril()
parts = x.split([3, 2], dim=2)
ref = torch.cat([sdpa(t, t, t, is_causal=True) for t in parts], dim=2)
packed = sdpa(x, x, x, attn_mask=allow)
torch.testing.assert_close(packed, ref)
x[:, :, :3] += 10
after = sdpa(x, x, x, attn_mask=allow)
torch.testing.assert_close(after[:, :, 3:], ref[:, :, 3:])
```

实际模型还需在关闭 dropout 后比较逐样本 logits、有效标签数和梯度。推理时 [[continuous batching的调度实现]] 还要分别管理每个请求的 KV 块、进度和结束条件，不能把打包序列当作同一个请求。

[NaViT 视觉侧 packing](https://arxiv.org/abs/2307.06304) · [PyTorch 2.8 SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)

---
相关: [[整体目录#101. 多模态 batching|多模态batching]] | [[sequence packing与动态采样]] | [[batching strategy]] | [[dynamic batching]] | [[continuous batching的调度实现]] | [[ViT与vision encoder]] | [[projector]] | [[动态分辨率与视觉token]] | [[多模态MoE路由]] | [[VLM RL与多模态reward]] | attention mask | [[位置编码]] | [[自注意力]] | [[early与late fusion]] | [[新模型接入]]
