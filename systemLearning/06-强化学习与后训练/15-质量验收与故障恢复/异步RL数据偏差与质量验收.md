# 异步RL数据偏差与质量验收

> **所属章节**: [[整体目录#6.15 质量验收与故障恢复|质量验收与故障恢复]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **别名**: partial rollout bias / 消费偏差 / 组淘汰偏差 / data skew / 质量验收 / 达标时间验收
> **难度**: 高（需懂 [[AsyncFlow一题多答与训练排障]]、[[verl V1样本队列与版本追踪]]、[[synchronous与asynchronous rollout]]、[[DAPO动态采样与AsyncFlow实现对照]]、[[rollout train reference logprob一致性]]）
> **来源**: verl 主库 main `8fcf000b` 本地源码静态核对；verl-recipe AsyncFlow 固定提交 `81d7827`；AReaL `10cecc02`；模拟为本机 CPU 合成（见 §4，标注"模拟，非实测"）

**开门见山回答两个问题。** 加快就绪组消费后，长轨迹和多工具任务**会被系统性少采**——前提是消费语义带"选择性过滤器"（年龄淘汰、截断、背压丢弃），异步本身不引入偏差。同一评测门槛下**是否更早达标取决于评测构成**：评测以短任务为主时更早达标，门槛含长/多工具任务时收益被侵蚀甚至反转。§4 的模拟把这两种结局都复现了出来。

## 1. 三个选择性过滤器各打在哪类样本上

"先取就绪组"提高吞吐的同时，把丢弃决策变成了对样本构成的隐式选择。三个过滤器的作用对象不同：

| 过滤器 | 作用机制 | 系统性打在谁身上 | 框架证据（源码静态核对） |
|---|---|---|---|
| **组超时（年龄淘汰）** | 终态组按入队步算跨度，超过阈值整组逐出并补采 | **完成耗时接近或超过阈值的组**：年龄从提交起算，长轨迹/多工具组完成时年龄已高，一进就绪队列就贴着阈值 | verl V1 `drop` 默认阈值 8、按 $g-p+1$ 判跨度（[[verl V1样本队列与版本追踪]] §2）；main `8fcf000b` 在 [`streaming_dataloader.py`](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L835-L839) 显式警告"rollout 快过训练时 steady-state staleness 会触到淘汰阈值" |
| **版本配额拒绝** | 累计派出量受 $(s+1)B$ 封顶，落后版本的任务先被拒 | **跨多个权重版本的长任务**：在途时间越长越容易撞配额 | AReaL [`staleness_manager.py#L79-L166`](https://github.com/areal-project/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/infra/staleness_manager.py#L79-L166) 的 capacity 回调（[[AReaL与verl异步对照]]）；`dynamic_bs` 下拒绝也计入尝试次数 |
| **截断** | `max_new_tokens`/响应长度上限截断生成 | **长轨迹**：只有长答案会碰到上限，截断样本 reward 偏低或按 overlong shaping 罚 | DAPO 的 Overlong Reward Shaping 见 [[DAPO]]；截断破坏回放一致性的边界见 [[sandbox与轨迹回放]] §4.5 |
| **背压** | 在途额度/容量封顶，提交端等待 | **所有新提交一起变慢**（对两类任务的提交侧是对称的），但长组**占用在途槽更久**，单位时间实际产出的长组更少 | verl main `watermark_batches=2`/`max_outstanding_batches=4`（[同文件 #L803-L834](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L803-L834)）；AsyncFlow FCQ 容量 $(s+1)B$（[recipe 提交门控](https://github.com/verl-project/verl-recipe/blob/81d782765e6ddcd3d0371d64acee3a1d5645ef73/async_flow/async_flow_trainer.py#L482-L517)，见 [[AsyncFlow一题多答与训练排障]] §3） |

另有第四个与难度相关的过滤器：**同分/全对全错过滤**（DAPO 组过滤）。高难度题全错的组同样被淘汰，补采取新 prompt 不承诺重试原题（[[verl V1样本队列与版本追踪]] §3），因此高难度题的消费比例也会系统性走低。它与年龄淘汰正交：一个按"完成快慢"筛，一个按"组内是否有学习信号"筛，两者都偏向易题。

## 2. 两种消费语义下，提交/消费/丢弃如何偏移

- **有序消费（等整组/整批）**：消费构成 ≈ 提交构成，丢弃近乎为零；代价是批墙钟由最慢组决定，吞吐低。慢组长轨迹只是拖慢大家，不会被丢。
- **先取就绪组（partial rollout 语义）**：吞吐高、丢弃集中在慢组，**消费分布 ≠ 提交分布**。偏差还会形成反馈环：消费偏短 → 策略学到偏好短答 → 输出长度分布整体变短 → 长任务组进一步变少。输出长度分布随训练漂移是判断反馈环是否已启动的直接信号。

单条轨迹侧还有一个叠加源：续跑（partial rollout 中断重试）拼出的多段轨迹可能混用多个权重版本（[[synchronous与asynchronous rollout]] §5、[[V1 async trainer]] §2.4），版本差本身不能推出概率比大小，但会反映到消费端 ratio 分布的展宽上（§5）。

## 3. 排查口径

回答"有没有被系统性少采"不靠总吞吐，靠**分桶记账**：按轨迹长度桶 / 工具调用数桶 / 难度桶分别统计提交、消费、丢弃、截断，再算两个量——各桶**消费/提交比**、**丢弃率与组时长的秩相关**。丢弃率与组时长显著相关（长桶丢弃率远高于短桶）即坐实系统性偏移。verl main 的淘汰指标已按 `training/off_policy/evicted_samples_staleness/{mean,max,min}` 报告年龄分布（[`_evict_terminal_groups`](https://github.com/verl-project/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/ppo/v1/streaming_dataloader.py#L675-L707)），可直接复用。

## 4. 最小模拟：两种策略各桶提交/消费/丢弃

**模拟，非实测**——纯 Python、CPU、固定种子 `20261228`，合成两类任务（short：时长 U(2,6) tick，单工具；long：U(10,26) tick，多工具），$G=4$，截断上限 18 tick，年龄阈值 $K=12$，在途+就绪上限 64 组，就绪路径每 tick 消费 4 组，有序路径每批 16 组。消费端瓶颈型负载（完成速率 > 消费速率）。

```python
# 模拟，非实测：本机 Python 3，CPU，秒级。依赖仅 random/math/collections。
import random
from collections import deque
from math import exp

random.seed(20261228)

G, T_MAX, W, C, BATCH, TAU, T_LIMIT = 4, 18.0, 64, 4, 16, 150.0, 20000
CLS = ['short', 'long']

def dur_of(cls):  # short: 短轨迹/单工具；long: 长轨迹/多工具
    return random.uniform(2, 6) if cls == 'short' else random.uniform(10, 26)

class Group:
    __slots__ = ('cls', 'submit', 'rem', 'trunc')
    def __init__(self, cls, t):
        self.cls, self.submit = cls, t
        d = dur_of(cls)
        self.trunc = d > T_MAX      # 模拟 max_new_tokens 截断
        self.rem = min(d, T_MAX)

def simulate(strategy, K=None):
    # strategy: 'batch'=有序消费(等整批), 'ready'=先取就绪+年龄淘汰, 'ready_noK'=先取就绪无淘汰
    stats = {c: dict(sub=0, cons=0, drop=0, trunc_cons=0) for c in CLS}
    inflight, ready, ready_ids = [], deque(), set()
    t, next_cls, cross_mixed, cross_short = 0, 0, None, None
    while (cross_mixed is None or cross_short is None) and t < T_LIMIT:
        while len(inflight) + len(ready) < W:          # 背压：在途+就绪 <= W
            cls = CLS[next_cls % 2]; next_cls += 1
            stats[cls]['sub'] += 1
            inflight.append(Group(cls, t))
        still = []
        for g in inflight:                             # 生成推进一个 tick
            g.rem -= 1.0
            if g.rem <= 0:
                ready.append(g); ready_ids.add(id(g))
            else:
                still.append(g)
        inflight = still
        if strategy == 'ready' and K is not None:      # 年龄淘汰（仅终态组，模拟 drop）
            keep = deque()
            for g in ready:
                if t - g.submit > K:
                    stats[g.cls]['drop'] += 1; ready_ids.discard(id(g))
                else:
                    keep.append(g)
            ready = keep
        if strategy == 'batch':                        # 等整批：最老 16 组全部完成才消费
            if len(ready) >= BATCH:
                out = sorted(inflight + list(ready), key=lambda g: g.submit)
                if all(id(g) in ready_ids for g in out[:BATCH]):
                    for g in out[:BATCH]:
                        stats[g.cls]['cons'] += 1
                        if g.trunc: stats[g.cls]['trunc_cons'] += 1
                        ready_ids.discard(id(g))
                    ready = deque(g for g in ready if id(g) in ready_ids)
        else:                                          # 就绪优先：按提交序取 C 组
            for g in sorted(ready, key=lambda g: g.submit)[:C]:
                stats[g.cls]['cons'] += 1
                if g.trunc: stats[g.cls]['trunc_cons'] += 1
                ready_ids.discard(id(g))
            ready = deque(g for g in ready if id(g) in ready_ids)
        eff = {c: stats[c]['cons'] - 0.5 * stats[c]['trunc_cons'] for c in CLS}  # 截断样本记半值
        m = {c: 1.0 - exp(-eff[c] / TAU) for c in CLS}
        if cross_mixed is None and 0.5*m['short']+0.5*m['long'] >= 0.8: cross_mixed = t
        if cross_short is None and 0.8*m['short']+0.2*m['long'] >= 0.8: cross_short = t
        t += 1
    return stats, cross_mixed, cross_short, t
sa, cm_a, cs_a, ta = simulate('batch')
ra, cm_b, cs_b, tb = simulate('ready', K=12.0)
rna, cm_n, cs_n, tn = simulate('ready_noK')
# 断言自检（本机运行全部通过）：
assert all(sa[c]['drop'] == 0 for c in CLS)                        # A 不丢弃
assert ra['long']['drop']/ra['long']['sub'] > ra['short']['drop']/ra['short']['sub']  # B 长桶丢弃率>短桶
assert ra['long']['cons']/ra['long']['sub'] < sa['long']['cons']/sa['long']['sub']    # B 长桶消费比例<A
assert cs_b < cs_a and cs_n < cs_a                                 # 就绪优先在短任务门槛更早达标
assert ra['short']['cons'] >= sa['short']['cons']                  # B 短桶绝对消费量不低于 A
```

三种策略的结果（固定种子，确定性可复现）：

| 策略 | 桶 | 提交 | 消费（消费/提交） | 丢弃/提交 | 截断/消费 | 混合评测(0.5/0.5)达标 tick | 短任务为主评测(0.8/0.2)达标 tick |
|---|---|---:|---:|---:|---:|---:|---:|
| A 有序（等整批） | short | 304 | 280（92%） | 0% | 0% | **163** | 146 |
| A 有序（等整批） | long | 304 | 280（92%） | 0% | 42% | | |
| B 就绪+年龄淘汰 K=12 | short | 716 | 702（**98%**） | 0% | 0% | 229 | **116** |
| B 就绪+年龄淘汰 K=12 | long | 716 | 141（**20%**） | **74%** | 0% | | |
| B′ 就绪、无年龄淘汰 | short | 310 | 282（91%） | 0% | 0% | **141** | **129** |
| B′ 就绪、无年龄淘汰 | long | 310 | 278（90%） | 0% | 49% | | |

三条读法（模拟结论，非实测，数字只随本设定成立）：

1. **系统性少采成立**：B 的短桶消费/提交 98%，长桶只有 20%、丢弃 74%——年龄淘汰几乎全部打在长任务上（短任务完成时年龄 ≤6 < K=12，天然豁免）。被丢弃的 531 个长组 × $G=4$ = 2,124 行生成算力白白消耗。
2. **同一门槛是否更早达标，取决于门槛构成**：短任务为主的门槛下 B 早 21%（116 vs 146 tick）；混合门槛下 B 反而**晚** 40%（229 vs 163）——长任务被饿死，混合能力达标被拖后。
3. **偏差归因于过滤器，不归因于异步**：去掉年龄淘汰的 B′ 在两种门槛下都最早（141/129），长桶消费比例回到 90%。即"就绪优先 + 无淘汰"是无偏提速，偏差是淘汰/截断策略叠加上去的。

设备实验（本机无 GPU，写运行条件与预期）：在同一负载与同一 checkpoint 起步下，固定 `max_off_policy_strategy` 分别跑 `wait`/`drop`/`null` 三组，分桶记消费/丢弃比例与两种构成评测的达标墙钟。预期 `drop` 的长桶丢弃率显著高于短桶、短任务为主门槛达标提前、混合门槛持平或变晚。**证伪条件**：若 `drop` 下长桶丢弃率与短桶无显著差异（秩相关检验不显著），则本文"系统性少采"机理对该系统不成立，应转查该系统的淘汰判定是否实际按入队年龄触发。

## 5. 质量验收

### 5.1 同一评测门槛下达标时间的测量法

- **门槛固定**：同一评测集、同一判分器、同一解码参数、同一初始 checkpoint；记录从开跑到首次达标的**墙钟与总卡时**两个数（口径同 [[端到端性能归因与对照实验]] 的归因原则：一次只换一个变量——先固定消费策略比其他条件，再单独切消费策略）。
- **必须同报等有效训练量**：达标时的消费组数/有效 token 数、各桶提交/消费/丢弃/截断比例。只报"达标提前 X%"不报构成，结论不可迁移——本篇模拟的 B 在短任务门槛提前 21%、混合门槛晚 40%，单报一个数会误导。
- **评测门槛构成要声明**：短任务为主还是混合门槛，直接决定偏差是"加速"还是"拖累"。

### 5.2 off-policy 程度与消费速度的 trade-off

按实际生成版本和消费时刻记录版本差。消费提速可能缩短等待，训练更新变快也可能扩大版本差。分桶检查两组数值。用 $p_{\rm old}/p_{\rm rollout}$ 观察采样分布与优化锚点的偏离，用 $p_\theta/p_{\rm old}$ 观察当前策略相对锚点的变化。分离模式下，重算 old logprob 和直接复用 rollout logprob 的语义不同，见 [[V1 async trainer]]。结合有效 token 的 logprob 差、裁剪比例和任务质量判断，版本差本身推不出比率大小。参见 [[importance sampling与off-policy correction]]、[[rollout correction与IS weight]] 和 [[AReaL与verl异步对照]]。

### 5.3 验收指标清单

| 指标 | 定义 | 判什么 |
|---|---|---|
| 分桶消费/提交比 | 按长度/工具数/难度桶 | 是否系统性少采 |
| 丢弃率与组时长秩相关 | 丢弃事件 vs 组生成时长 | 偏移是否与"慢"绑定 |
| 截断率（分桶） | 截断组 / 消费组 | 长轨迹是否被削 |
| 淘汰年龄分布 | evicted span 的 mean/max | 淘汰实际打在哪 |
| ratio 裁剪比例 | 越界 token / 有效 token | off-policy 程度 |
| 双门槛达标墙钟与卡时 | 短为主 + 混合两套门槛 | "更早达标"是否可迁移 |
| 输出长度分布漂移 | 分桶长度的时间序列 | 反馈环是否启动 |

## 6. 丢弃/截断引入的分布偏移：何时可忽略、何时必须干预

- **可忽略**：丢弃率低且与组时长/难度**不相关**（分桶比例接近、秩相关检验不显著）；截断率可忽略（<1% 量级且不集中于长桶）；评测门槛不含被偏移的桶；输出长度分布未随训练漂移。此时消费构成仍近似提交分布，异步只是提速。
- **必须干预**：满足任一条——丢弃率与时长显著相关且被偏移桶在评测/目标能力内；截断集中于长轨迹；输出长度分布整体变短（反馈环已启动）。干预按代价排序：调大淘汰阈值 $K$ 或关闭 `drop`（接受更深的 off-policy，用 §5.2 的 ratio 账监控）；**分桶保底配额**（按长度/难度给每桶最低消费额度，模拟中 B′ 即"零淘汰"上界）；截断改为 overlong shaping 而非直接零分（[[DAPO]]）；补采改为原题重试（注意 verl V1 补采不承诺重试原题，是能力差而非 bug）。
- **对训练结论的影响**：偏差在则"训练更快"的结论只在短任务评测上成立，在长/多工具能力上是欠训练的假象；跨系统对比吞吐时若不报消费构成，数字不可比。恢复事件（断点后第一批淘汰集中爆发、沙箱故障集中于多工具任务）会再叠一层偏移，见 [[异步RL的背压与恢复]]。

---
相关: [[AsyncFlow一题多答与训练排障]] · [[verl V1样本队列与版本追踪]] · [[synchronous与asynchronous rollout]] · [[DAPO动态采样与AsyncFlow实现对照]] · [[异步RL的背压与恢复]] · [[rollout train reference logprob一致性]] · [[importance sampling与off-policy correction]] · [[端到端性能归因与对照实验]] · [[sandbox与轨迹回放]] · [[AReaL与verl异步对照]]
