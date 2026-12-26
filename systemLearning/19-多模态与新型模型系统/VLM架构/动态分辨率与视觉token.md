# 动态分辨率与视觉token

> **所属章节**: [[整体目录#99. VLM 架构|VLM架构]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 动态分辨率 / 视觉 token 预算 / NaViT / 切图

## 1. 一张图片占几个位置

先看 **processor 输出的网格**，再看视觉编码器和 [[projector]] 怎么合并。原图像素、ViT patch 数、语言模型输入位置数各自对应不同的计算和显存开销。

以 Qwen2-VL 和 Qwen3-VL 为例，`image_grid_thw` 的三项是时间组数 $T$、高方向 patch 数 $h$、宽方向 patch 数 $w$。每个空间位置覆盖 $P\times P$ 像素。若处理后尺寸为 $H\times W$，则 $h=H/P,w=W/P$。视觉侧有 $Thw$ 个 patch 位置。每 $m\times m$ 个相邻位置合并成一个向量，所以送入语言模型的视觉位置数为

$$
N_\text{vis}=T(h/m)(w/m).
$$

单图通常 $T=1$。下表假设图像**经过缩放后**仍为 $448\times448$，不含视觉起止标记。

| 官方模型配置 | $P$ | $m$ | 视觉网格 | 语言模型中的图像位置 |
|---|---:|---:|---|---:|
| [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/blob/main/preprocessor_config.json) | 14 | 2 | 1 × 32 × 32 | 256 |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/preprocessor_config.json) | 16 | 2 | 1 × 28 × 28 | 196 |

同一模型中，高和宽各翻倍且未触发像素上限，位置数变为四倍。先确认预处理配置的像素上下限和对齐倍数。多张图片逐张求和。视频的 $T$ 已包含采样和时间分组的影响，不能再次除以时间 patch 大小。

## 2. 三种保留细节的办法

- **可变网格**。保留宽高比并按预算缩放，长文档可以分配更多位置。[NaViT](https://arxiv.org/abs/2307.06304) 将多张图的 patch 序列打包，隔离各图注意力。语言模型端还有独立的 [[多模态sequence packing]] 边界。
- **切图**。[InternVL2-8B](https://huggingface.co/OpenGVLab/InternVL2-8B) 示例将图片分成固定大小的 tile。开启缩略图且切成多块时还会附加一张全图。若每块输出 $K$ 个位置，4 块加缩略图共 $5K$。LLaVA-NeXT 等实现还需核对去填充、换行和全局图处理。
- **压缩特征**。空间合并保留网格大小对输出长度的影响。固定数量的查询则可把输出压到指定长度，细节信息可能受限。两者都可能发生在视觉编码之后，不能据此把整个视觉端的耗时按同一比例缩短。

## 3. 上下文与显存怎么算

假设模型把视觉向量插入自回归序列，每层使用标准全注意力，KV 不分片、未量化。每个位置在每层保存 K 和 V 两组向量，每组有 $n_{kv}$ 个头、每头 $d$ 个元素、每元素 $b$ 字节。$L$ 层的图像增量为 $N_\text{vis}\times 2L n_{kv}db$。这只估计 [[KV cache]] 的有效载荷，分块尾部、共享前缀、视觉侧中间量和模型权重另计。

Python 3 标准库，以下层数和头数是示意配置。

```python
def positions(grid, merge):
    t, h, w = grid
    assert h % merge == w % merge == 0
    return t * (h // merge) * (w // merge)

assert positions((1, 32, 32), 2) == 256
assert positions((1, 28, 28), 2) == 196
per_position = 2 * 32 * 8 * 128 * 2  # K/V、层、KV 头、头维、字节
assert 256 * per_position == 32 * 2**20  # 32 MiB
```

算上下文时，若 `input_ids` 已经展开图像占位符，直接用未填充长度加计划生成量。重复加 $N_\text{vis}$ 会高估需求。排查细节见 [[image video audio processor]]。

## 4. 核对依据

按 Transformers v4.57.1 的 [Qwen2-VL 图像网格](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L255-L278)、[占位符展开](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/processing_qwen2_vl.py#L144-L157) 和 [Qwen3-VL 处理器](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/processing_qwen3_vl.py#L173-L207) 核对。更换模型或处理器时，以实际配置和网格为准。

---
相关: [[整体目录#99. VLM 架构|VLM架构]]、[[ViT与vision encoder]]、[[projector]]、[[多模态sequence packing]]、[[多模态MoE路由]]、[[image video audio processor]]、[[新模型接入]]
