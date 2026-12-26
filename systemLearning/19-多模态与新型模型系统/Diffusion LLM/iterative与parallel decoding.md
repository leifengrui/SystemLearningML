# iterative与parallel decoding

> **所属章节**: [[整体目录#103. Diffusion LLM|Diffusion LLM]]
> **所属模块**: [[整体目录#十九、多模态与新型模型系统|19-多模态与新型模型系统]]
> **别名** 迭代去噪 / 并行解码 / 半自回归采样 / 置信度门控

## 1. 一轮前向不等于一轮提交

**迭代**描述多次更新序列。**并行**描述同一轮同时预测或确定多个位置。两者可以同时发生。一次算出所有 mask 的 logits，只提交其中置信度最高的一个位置，也完全可行。

以 [LLaDA 作者代码的 generate](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py) 为例，提示词固定，回答区先填 mask。参考实现的半自回归模式从左到右处理各块，块内位置可以跳着填。

1. 将总的去噪轮数分给各块。块长越小，每轮可同时确定的位置越少。
2. 对当前序列做前向，给掩码位置生成候选词元。低置信度重遮蔽模式按候选词元的概率排序，保留高分位置。随机模式改用随机分数。
3. 只把本轮选中的位置写回，再用新上下文预测剩余位置。按块限制提交顺序，并不会自动改变注意力可见范围。

## 2. 手算提交配额

设回答区长度 $L=16$，块长 $B=8$，总轮数 $S=6$。有 $L/B=2$ 块，每块 $s=3$ 轮。每块初始有 $M=8$ 个掩码。令 $q=\lfloor M/s\rfloor$，$r=M\bmod s$，前 $r$ 轮各填 $q+1$ 个，余下各填 $q$ 个。这样合计 $sq+r=M$。

Python 3，复现 `get_num_transfer_tokens` 的整数分配。在没有提前结束、重复遮蔽或再次选中 mask 词元时，这就是计划提交数。

```python
def schedule(length, block, steps):
    assert 0 < block <= length and length % block == 0
    blocks = length // block
    assert steps > 0 and steps % blocks == 0
    rounds = steps // blocks
    q, r = divmod(block, rounds)
    return [q + (i < r) for i in range(rounds)] * blocks

assert schedule(16, 8, 6) == [3, 3, 2, 3, 3, 2]
assert schedule(128, 32, 128) == [1] * 128
```

第二个例子每轮只填一个位置。对比总步数时还要看调用层级。作者文件的 `var_generate` 逐块调用 `generate`，传给内层的 `steps` 是每个调用自己的预算。

## 3. 为什么高并行会损失质量

固定当前可见上下文，假设两个位置的真实联合分布只允许 `AA` 和 `BB`，各占一半。两个边缘分布都给 A、B 各一半概率。独立并行采样会给四种组合各四分之一，其中 `AB` 和 `BA` 占一半，与联合分布冲突。先填一个位置再前向，第二个位置就能利用第一个位置的结果。

- **固定配额**容易预估轮数，低置信度时也可能被迫提交。
- **置信度门控**让高分位置一起提交。低分位置密集时要有保底进度和最大轮数。边缘概率高也不保证联合约束成立。
- **显式约束**。[有限自动机方法](https://arxiv.org/abs/2607.07026) 对可用有限自动机表达的约束，在给定的因子化后验上做受约束采样。这里的精确性限于这个后验和约束类别。

## 4. 怎样读提速数字

[dParallel](https://arxiv.org/abs/2509.26488) 通过蒸馏改变模型置信度收敛过程，报告 LLaDA-8B-Instruct 在 GSM8K 的解码步数由 256 降至 30。$256/30\approx8.53$ 是轮数比。若每轮处理长度、缓存策略或硬件不同，需要比较实际时间与同一任务的准确率。

[[speculative decoding]] 中，按目标分布正确验收草稿可保留自回归目标分布。掩码扩散每轮直接选择多个位置，没有这一步保证。输出到客户端还要区分内部已填位置和**从开头连续、不会再修改的前缀**。例如已填位置 1、3、4，位置 2 仍未定，只能稳定流出位置 1。

---
相关: [[整体目录#103. Diffusion LLM|Diffusion LLM]] | [[Diffusion LLM训练目标]] | [[Diffusion LLM缓存与调度]] | [[autoregressive decoding]] | [[speculative decoding]] | [[采样策略]] | [[KV cache]] | [[自注意力]]
