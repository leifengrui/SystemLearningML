# image video audio processor

> **所属章节**: [[整体目录#100. 多模态 processor|多模态processor]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 多模态 processor / 图像、视频与音频预处理 / 时序对齐

## 1. 从媒体到模型输入

processor 把媒体和对话转成模型约定的张量、网格与占位符。先保存模型和 processor 的版本、模板及输入参数，拿同一条样本对比训练端和服务端。

| 媒体 | 关键操作 | 最先核对 |
|---|---|---|
| 图像 | 解码、方向处理、颜色通道、缩放、归一化、分块 | 处理后尺寸和数值范围，是否重复除以 255，是否多出缩略图 |
| 视频 | 时间采样、解码、空间处理、时间分组 | 实际采样的帧索引与时间戳、尾帧补齐、时间网格 |
| 音频 | 声道处理、重采样、分帧、频谱特征或原始波形 | 采样率、有效时长、填充和特征步长 |

同一张图片在 CLIP、SigLIP、不同版本的 Qwen-VL 上可能使用不同的缩放与归一化配置。用模型随附的配置和实际输出做对照。预处理产生的 patch 或声学帧还要经过编码器与 [[projector]]。

## 2. 图像与视频占位符

[Transformers v4.57.1 的 Qwen2-VL](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/processing_qwen2_vl.py#L144-L157) 依据每项媒体的网格展开占位符。若视频网格为 $(4,32,32)$，空间合并大小为 2，则每个时间组占 $32\times32/4=256$ 个位置，合计 1024。这里的 4 是时间网格长度，不能再按原始帧数重复相乘。

[Qwen3-VL 同版本实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/processing_qwen3_vl.py#L173-L219) 还按时间组构造时间戳文本和视觉边界。两段视频即使视觉位置数相等，实际输入长度也可能不同。预算以最终模板展开后的有效输入为准，见 [[动态分辨率与视觉token]]。

遇到“视觉特征数和占位符数不一致”，依次比较媒体顺序、每项网格、每项输出向量数和提示里的占位符区段。最后检查文本截断是否切入视觉区段。不要直接裁掉多出的特征来使形状吻合。

## 3. 音频与时间对齐

[Whisper 特征提取器 v4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/whisper/feature_extraction_whisper.py#L40-L90) 默认采样率 16000 Hz、帧移 160 个采样点。每帧相距 $160/16000=0.01$ 秒，30 秒窗口对应 3000 个特征时间步。实际语音可能只占其中一段。特征时间步数与编码器输出长度、语言模型位置数要分别统计。

音视频联合输入先确定同一个时间原点，用采样时间戳对齐字幕和声学帧。可变帧率或非均匀抽帧时，帧序号不能直接按一个固定帧率换算。长片分段还要记录窗口起点与重叠区，避免重复计入同一事件。

## 4. 同图再次提问，哪些计算可以复用

- **媒体预处理结果**依赖内容和处理参数。相同 URL 的内容可能变化，调试时记录内容标识与配置。
- **视觉特征**还依赖编码器、连接器及其权重。模型或适配器更新时要确认缓存是否仍然有效。
- **语言模型 KV 前缀**依赖该位置之前的输入。以 [vLLM v0.11.0 的前缀缓存设计](https://github.com/vllm-project/vllm/blob/v0.11.0/docs/design/prefix_caching.md) 为例，完整块的键包含父块、当前 token 和额外标识。[多模态键的实现](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/kv_cache_utils.py#L393-L452) 会考虑媒体信息。同一套占位符换图时，不能沿用旧图对应的 KV。图片前的文字变化，即使复用视觉特征，也可能无法复用后续 KV。

排查 [[TTFT与TPOT]] 时，把媒体读取、预处理、视觉编码、排队和语言模型 prefill 分开记录。比较同图同前缀、同图换前缀、换图同模板三组输入，并记录各级命中率。具体部署可能只实现上述缓存中的一部分。

---
相关: [[整体目录#100. 多模态 processor|多模态processor]]、[[ViT与vision encoder]]、[[tokenization]]、[[动态分辨率与视觉token]]、[[多模态sequence packing]]、[[整体目录#101. 多模态 batching|多模态batching]]、[[新模型接入]]、[[VLM RL与多模态reward]]
