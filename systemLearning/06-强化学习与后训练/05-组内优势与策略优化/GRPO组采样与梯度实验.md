# GRPO组采样与梯度实验

> **所属章节**: [[整体目录#6.5 组内优势与策略优化|组内优势与策略优化]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **实测范围**：两个代码块均在 Python 3.9、PyTorch 2.8.0 CPU 环境独立通过。使用合成回包和人工指定的对数概率，不加载模型或启动分布式服务。

一个训练 batch 有 4 条回答，是否已经够算一组 GRPO 优势？先用数据回答，再看反向传播。两个实验可独立运行，第一个只用 Python 标准库，第二个使用 PyTorch CPU。

## 实验一 四条已就绪，为什么还取不到一组

用 [[GRPO]] 对一道题采样。提示为「计算 2+3，只返回含一个整数键值对的 JSON 对象，键为 answer。」期望一题四答，按槽位 0 到 3 排列。评分规则同时检查结构和答案，空格不影响得分。

| 槽位 | 回答 | 得分 | 原因 |
|---|---|---:|---|
| 0 | `{"answer":4}` | 0 | 算错 |
| 1 | `5` | 0 | 没有对象和指定键 |
| 2 | `{"answer":5}` | 1 | 通过 |
| 3 | `{ "answer": 5 }` | 1 | 通过 |

下面模拟乱序到达、重复投递、另一题混入和缺失槽位晚到后补齐。示例用 `(uid, slot)` 标识一次逻辑回答，假设重复投递携带相同内容。冲突重试应由上游裁决，不能取两次奖励。

```python
import json
import statistics as st
from math import isclose, sqrt

def score(text):
    try:
        pairs = json.loads(text, object_pairs_hook=lambda xs: ("object", xs))
    except ValueError:
        return 0
    if not isinstance(pairs, tuple) or len(pairs[1]) != 1:
        return 0
    key, value = pairs[1][0]
    return int(key == "answer" and type(value) is int and value == 5)

G = 4
rows = {}
def receive(uid, slot, text):
    if not 0 <= slot < G:
        raise ValueError("未知槽位")
    if rows.setdefault((uid, slot), text) != text:
        raise ValueError("重试内容冲突")

def ready(uid):
    return all((uid, i) in rows for i in range(G))

receive("A", 2, '{"answer":5}')
receive("A", 0, '{"answer":4}')
receive("A", 1, '5')
receive("B", 0, '3')
receive("A", 2, '{"answer":5}')
assert len(rows) == G and not ready("A") and not ready("B")
receive("A", 3, '{ "answer": 5 }')
assert ready("A") and not ready("B")
r = [score(rows["A", i]) for i in range(G)]
assert r == [0, 0, 1, 1]
assert all(score(t) == 0 for t in ['{"answer":5.0}', '{"answer":5,"answer":5}', 'bad'])

def relative(rewards, std=st.pstdev):
    mu, scale = st.mean(rewards), std(rewards)
    return [(x - mu) / scale if scale else 0.0 for x in rewards]

assert relative(r) == [-1, -1, 1, 1]
assert relative([1] * G) == [0] * G
assert isclose(relative(r, st.stdev)[2], sqrt(3) / 2)
print(r, relative(r), round(relative(r, st.stdev)[2], 6))
```

**怎么看结果**。先到的 4 条唯一记录是 A 的 3 条和 B 的 1 条。只有 A 的最后一条也到达，才有一整组。若 A3 永远不到，应按约定重试、补采或丢弃整组并清理占用。直接把 B0 移入 A 会同时污染奖励基线和分组统计。

- 总体标准差为 $0.5$，优势是 $[-1,-1,1,1]$。用样本标准差时，分母变成 $\sqrt{1/3}$，绝对值约为 $0.866025$。这里为便于手算，非零分母未加稳定项。
- 实现中还要看标准差的分母、数值保护项和零方差处理。[PyTorch 2.8 的 torch.std](https://docs.pytorch.org/docs/2.8/generated/torch.std.html) 使用 `correction=0` 计算这组的总体标准差，`correction=1` 对应样本标准差。
- 这里仅模拟**业务完整性**。实际 [[TransferQueue源码导读|队列]] 还要核对索引、消费状态、必需列与版本筛选。[[verifier与function reward]] 解释怎样把格式失误、答错和判题失败分开统计。

## 实验二 哪些 token 还在推动策略更新

假设只观察每条回答的两个位置，用 0 表示屏蔽的占位位置。这里用人工构造的 logprob，**直接求损失对所选 token 的 logprob 的导数**，不加载模型。固定分母为旧策略概率 0.20，前两个回答的优势为负，后两个为正。先对每条回答的有效 token 取均值，再对回答取均值。为隔离裁剪效果，KL 权重取 0。

```python
import torch

p = torch.tensor([[.26, .20], [.14, .20], [.26, .20], [.14, .20]],
                 dtype=torch.float64)
logp = p.log().requires_grad_()
old = torch.full_like(p, .20).log()
mask = torch.tensor([[1, 0], [1, 1], [1, 1], [1, 0]], dtype=torch.bool)
adv = torch.tensor([[-1.], [-1.], [1.], [1.]], dtype=p.dtype)
ratio = (logp - old).exp()
gain = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
length = mask.sum(1)
assert torch.all(length > 0)
per_answer = (gain * mask).sum(1) / length
loss = -per_answer.mean()
loss.backward()
g = logp.grad
assert torch.allclose(per_answer, p.new_tensor([-1.3, -.9, 1.1, .7]))
assert torch.allclose(loss, p.new_tensor(.10))
assert torch.allclose(g[:, 0], p.new_tensor([.325, 0., 0., -.175]))
assert (g[~mask] == 0).all()
token_loss = -(gain * mask).sum() / mask.sum()
assert torch.allclose(token_loss, p.new_tensor(1/30))
print(round(loss.item(), 6), round(token_loss.item(), 6), g[:, 0].tolist())
```

| 第一列 | ratio | 优势 | 裁剪后实际选中的收益 | 梯度下降的作用 |
|---|---:|---:|---:|---|
| A0 | 1.3 | −1 | −1.3 | 压低该位置所选 token 的概率 |
| A1 | 0.7 | −1 | −0.8 | 该项进入平坦区 |
| A2 | 1.3 | +1 | +1.2 | 该项进入平坦区 |
| A3 | 0.7 | +1 | +0.7 | 提高该位置所选 token 的概率 |

**三个容易混淆的结果**

1. 相同样本按回答平均得到 0.10，按全部有效 token 平均得到约 0.03333。短回答在前者中占比更高。跨 DP rank 聚合也要核对分母，尤其是各 rank 有效 token 数不同的情况。
2. A2 的第一项梯度为 0，同一回答第二个有效位置仍有梯度。模型参数共享，KL、熵项和别的样本也可改变这个 token 的概率。
3. 若参考概率是 0.25，$0.26/0.25=1.04$ 是与参考策略的比值。上述 clip 用的是 $0.26/0.20=1.3$。两者在 [[rollout train reference logprob一致性]] 中各有用途。这里直接给出 old，异步训练需要先追溯 old 和实际采样行为策略的来源。

## 接到系统里

设采样权重为 v97，消费前训练权重为 v100。版本差是 3，单凭这个数算不出比值，也无法判断样本是否会被接收。先查看 [[rollout train reference logprob一致性]] 中的行为概率和固定旧概率来自哪一次前向，再查 [[verl V1样本队列与版本追踪]] 中取样、版本与重试的边界。

**复练**。把 A3 的奖励改成 0，重新算一遍优势。只有 A2 得 1，总体标准差为 $\sqrt{3}/4$，A2 的优势为 $\sqrt{3}$，其余均为 $-1/\sqrt{3}$。每条回答的优势都变了，按回答平均的归约权重仍为 $1/4$。

---

相关: [[GRPO]] · [[PPO clipped objective]] · [[token-level与sequence-level objective]] · [[verifier与function reward]] · [[rollout train reference logprob一致性]]
