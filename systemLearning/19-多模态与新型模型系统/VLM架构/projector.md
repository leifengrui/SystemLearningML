# projector

> **所属章节**: [[整体目录#99. VLM 架构|VLM架构]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 视觉投影层 / connector / patch merger / resampler

## 1. 先看输入输出形状

视觉编码器输出 $N$ 个 $D_v$ 维向量，语言模型每个输入位置需要 $D_l$ 维向量。连接器学习把视觉特征映射到模型可用的表示。记录前后形状 $[N,D_v]\to[M,D_l]$，分别判断**宽度变换**和**位置数变化**。

| 做法 | 输出长度 $M$ | 机制 |
|---|---:|---|
| Linear 或逐位置 MLP | $N$ | 对每个输入位置共享同一组权重 |
| 空间合并再投影 | $N/m^2$ | 同一时间组内相邻 $m\times m$ 个向量拼接，宽度变成 $m^2 D_v$，再映射到 $D_l$ |
| 固定查询重采样 | 查询数 $Q$ | 由查询读出视觉信息。若逐帧或逐块执行，应乘实际调用次数 |

[Transformers v4.57.1 的 LLaVA](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llava/modeling_llava.py#L74-L96) 连接器使用两层线性变换和激活函数。去掉 CLS、切图或移除填充等操作也会改变长度，排查时先定位发生在哪一步。

[Qwen2-VL 的 PatchMerger](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L230-L249) 依赖空间分组后的输入顺序。例如 $32\times32$ 网格按 $2\times2$ 合并得到 256 个位置。若直接将普通行优先序列每四个向量拼接，取到的是同行四列，形状正确也会破坏邻域。见 [[动态分辨率与视觉token]]。

[BLIP-2](https://arxiv.org/abs/2301.12597) 的 Q-Former 用可学习查询从冻结视觉编码器提取信息。[Flamingo](https://arxiv.org/abs/2204.14198) 用 Perceiver Resampler 产生视觉表示，再经交叉注意力送入文本模型。估算 KV 开销时先确认模型是否把每个视觉向量插入文本序列。

## 2. 参数量与计算量

带偏置线性层有 $D_v D_l$ 个权重和 $D_l$ 个偏置。若两层 MLP 的中间宽度为 $D_h$，总参数数为 $(D_v+1)D_h+(D_h+1)D_l$。参数在各位置共享，所以位置数翻倍不会让参数量翻倍，但逐位置投影运算量约翻倍。

固定查询的单层交叉注意力需要 $QN$ 个查询与键的配对。压缩后可减少语言模型处理的位置，仍需支付视觉编码和重采样成本。比较性能时拆开记录视觉编码、连接器、语言模型 prefill 和 decode。

## 3. 最小排查

1. 检查视觉编码器输出层、CLS 处理、网格和合并顺序。用行列编号替换像素特征，验证每组是否来自相邻区域。
2. 比较每张图的输出行数和对应占位符数量，再核对最后一维、dtype 和设备。只比较全批总行数无法发现两张图互换。
3. 训练时分别查看视觉编码器、连接器、语言模型的可训练参数和梯度。可按 [LLaVA-1.5 的训练方式](https://arxiv.org/abs/2310.03744) 先对齐连接器再做指令微调，具体冻结范围要按配方核对。

---
相关: [[整体目录#99. VLM 架构|VLM架构]]、[[ViT与vision encoder]]、[[early与late fusion]]、[[动态分辨率与视觉token]]、[[多模态sequence packing]]、[[多模态MoE路由]]
