# verifier与function reward

> **所属章节**: [[整体目录#86. reward 工程|reward工程]]
> **所属模块**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]]
> **别名**: rule-based verifier / 规则验证器 / function reward / 程序执行反馈 / 代码沙箱 reward / outcome verifier / pass@k reward / tool-use reward / 数学答案验证 / reward shaping / RL reward 来源
> **难度**: 中（需懂 [[Reward Model]]、[[reward hacking]]、[[GRPO]]、[[DAPO]]、[[trajectory generation]]、[[rollout worker]]、[[sequence packing与动态采样]]、[[synchronous与asynchronous rollout]]）

> **所属小节**: §86


## 1. 一句话定义

**RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）** 用可检查的任务结果给策略反馈。数学答案、测试用例和工具执行后的状态都可以提供奖励。[Tülu 3 第 6 节、图 18](https://arxiv.org/pdf/2411.15124#page=31) 使用验证函数和 PPO。相同的验证函数也可以配合 [[GRPO]]。[[RLHF (PPO)]] 则展示了如何从人类反馈学习评分。

本文按工程职责区分静态检查、执行反馈与学习型打分。不同框架对 `function reward` 的命名不统一，既可能指一般的评分回调，也可能特指运行代码或工具后得到的分数。

## 2. 为什么需要它（动机与背景）

### 2.1 RL 要 reward，但 reward 从哪来

给定题目和回答，先定义成功条件。开放式对话可以比较偏好，有标准答案的题可以直接核对结果，代码或工具任务可以检查执行后的状态。若一个任务同时要求正确、格式合规和解释清晰，应分别记录这些分量，再决定用于优化的组合分数。

### 2.2 RM 的痛点：proxy + Goodhart + 贵

[[Reward Model]] 根据偏好对训练，可以拟合规则难以穷尽的主观标准。它需要标注、训练和在线推理。策略更新后，新回答可能超出偏好数据覆盖范围。例如，模型学会用更长的回答提高代理分数，独立评测却下降。规则评分也会发生 [[reward hacking]]，只是漏洞常出现在解析、覆盖率或任务定义上。

### 2.3 rule-based / function reward 的优势：精确、省成本、防注入

对定义清楚的任务，验证器可以省去训练独立奖励模型的成本。同样的输入和判题版本可以重复测试。但可复现只意味着规则稳定，无法保证它测到了真正想要的能力。

例如要求计算 $2+3$ 并返回唯一字段 `answer` 为整数的 JSON 对象。`{"answer":4}` 格式合格、答案错误，`5` 答案正确、格式不符。若只奖励包含字段名，第一条就能拿满分。若严格要求两项同时成立，它们都得 0。[[GRPO组采样与梯度实验]] 给出包含重复键、浮点数、非法输入和乱序回填的可执行测试。

### 2.4 代价：只限可验证任务

规则只覆盖能写进判据的部分。代码通过有限的测试集并不能证明所有输入都正确。开放对话还可用人工比较或学习型评分。混合奖励应单独报告正确率、格式通过率、联合通过率和独立评测，再判断提升来自哪一项。

### 2.5 沙箱与 shaping：让 function reward 安全且不噪

function reward 要跑 untrusted 代码（模型生成的 Python/代码），必须**沙箱隔离**（防 `os.remove`、死循环吃 CPU、网络外泄）；且 reward 常因**超长截断**（response 写到 max_length 还没出答案）产生噪声（截断样本被判错但其实是"还没写完"），需 **reward shaping**（Overlong Reward Shaping）平滑。这两点是 function reward 的工程配套。


## 3. 核心概念详解

### 3.1 reward 三大来源总览

| 维度 | ① reward model (RM) | ② rule-based verifier | ③ function reward |
|---|---|---|---|
| **是什么** | 偏好数据训的神经网络 $r_\phi(q,o)$ | 确定性程序/正则/对答案 | 代码沙箱/工具环境执行反馈 |
| **输出** | 连续标量 $\mathbb{R}$ | 0/1（或部分分） | pass 数 / pass@k / 执行返回值 |
| **任务适合** | 开放对话、有用性、无害性（主观） | 数学（对答案）、格式（正则） | 代码（unittest）、工具调用、Agent |
| **可验证性** | 不可精确验证（proxy） | 核对已定义的规则 | 仅覆盖实际测试的行为 |
| **reward 稀疏度** | 可逐步或只在末尾给分 | 可二元或部分分 | 可按用例给分 |
| **训 RM 成本** | 高（标偏好 + 训 RM + 在线更新） | 零（写 verifier 函数） | 零~低（写测试用例 + 沙箱） |
| **reward hacking 风险** | 评分偏好和分布变化 | 解析、标签与任务定义 | 测试覆盖和判分边界 |
| **泛化性** | 强（网络泛化到新 response） | 弱（只判 verifier 覆盖的） | 弱（只判能跑的） |
| **典型框架** | InstructGPT/Llama-2 RLHF | GRPO/R1 数学、DAPO | R1 代码、SWE-agent、verl code rollout |
| **详见** | [[Reward Model]] | 本条 §3.2 | 本条 §3.3 |

> [!note] 补充：三者不是互斥
> 实际系统常**联合**：代码题 = function reward（跑测试）+ rule-based（编译是否通过）+ RM（代码风格/可读性）；Agent = function reward（工具返回）+ RM（对话是否完成指令）。分界是"主 reward 用谁"——数学/代码 RL 主用 rule-based/function，通用对话主用 RM。

### 3.2 ② rule-based verifier：对答案/正则/格式

rule-based verifier 用**确定性规则**判 response 对错，最典型的两种：

**数学题**可以先明确最终答案的唯一位置和允许的表示形式。若只用字符串比较，`1/2` 与 `0.5` 可能得到不同分数。§5.1 给出一个只允许有限格式的数值判题器。

**格式约束——正则**：如要求 response 有 `<think>...</think>` 段、JSON 合法、特定字段。

```python
import json, re

def format_verifier(response: str) -> float:
    score = 0.0
    if re.search(r"<think>.*</think>", response, re.DOTALL):  # 有 think 段
        score += 0.5
    try:
        json.loads(response.split("</think>")[-1])  # think 后是合法 JSON
        score += 0.5
    except Exception:
        pass
    return score  # 0 / 0.5 / 1.0
```

格式 verifier 常作为**辅助 reward**（与对答案 reward 叠加），引导模型学会要求的输出格式。

### 3.3 ③ function reward：沙箱执行反馈

function reward 把 response **送进代码沙箱真跑**，用**执行结果**当 reward。比 rule-based 强在**执行型验证**——不止对最终答案，还跑过程（测试用例、工具调用）。

**代码题——跑 unittest**：模型生成一段 Python 函数，沙箱里对预设测试用例跑，按 pass 数给分：

```python
def code_function_reward(generated_code: str, test_cases: list, sandbox: "Sandbox") -> float:
    # 沙箱执行 (隔离 untrusted 代码, 详见 §3.4)
    results = sandbox.run(generated_code, test_cases)  # 每个用例 pass/fail/exception
    n_pass = sum(1 for r in results if r == "pass")
    return n_pass / len(test_cases)  # 0~1, pass 率
    # 进阶: pass@k (k 条采样至少一条全过的概率)
```

- **pass@k** 是同题多份候选里至少一条通过的组级指标。若要给每条回答分配不同优势，还要保留各自的测试结果。

- **工具调用 reward**：Agent 生成调工具的代码（如 `search("query")`），沙箱执行工具返回结果，用**结果是否解决任务**当 reward（如 SWE-agent 修 bug 后跑仓库测试）。

function reward 的本质：**把"response 好不好"转成"执行结果对不对"**，让 reward 从主观变客观。

### 3.4 沙箱执行：安全隔离与资源限制

不可信代码应交给隔离的评测服务。执行器和判分器分离，调用方只消费受信任的测试状态。限制资源、权限、网络和工作目录，超时后清理整个作业。不要在笔记解释器或训练节点上直接执行模型生成的程序。

> [!warning] 误区：沙箱靠禁 import 就够
> Python 模块黑名单、子进程、临时目录和单个超时都无法单独构成不可信代码的隔离边界。§5.2 只演示接收评测结果，实际隔离设计见 [[sandbox与轨迹回放]]。

### 3.5 reward shaping：Overlong Reward Shaping 与过程 vs 结果 reward

**Overlong Reward Shaping**（DAPO Trick 4，arXiv:2503.14476 §3.4）：long-CoT RL 里 response 常写到 max_length 还没出答案（被强制截断），这种样本 reward 噪声大（被判错但其实是"还没写完"，强行学会混淆"质量"与"长度"）。DAPO 两步治：

1. **Overlong Filtering**：被截断的样本（length ≥ hard cap），**loss 里 mask 掉**（不参与梯度）；
2. **Soft Overlong Punishment**：对落在惩罚区间 $[L_{max}-L_{cache}, L_{max}]$ 的样本，按长度**线性追加负奖励**，越接近硬截断惩罚越重，平滑引导模型"该停就停"。

$$R_{len}(L)=\begin{cases}0 & L\le L_{max}-L_{cache}\\ -\dfrac{L-(L_{max}-L_{cache})}{L_{cache}} & L_{max}-L_{cache}<L\le L_{max}\\ -1 & L>L_{max}\end{cases}$$

加到 rule-based correctness reward 上。详见 [[DAPO]] §3.5。

**过程 reward vs 结果 reward**：

| 维度 | 结果 reward (outcome) | 过程 reward (process, PRM) |
|---|---|---|
| **给什么** | 只看最终答案对错 | 每步推理给分（对/错/部分） |
| **稀疏度** | 极稀疏（一锤定音） | 稠密（每步有信号） |
| **获取成本** | 低（对答案） | 高（要标每步对错，或训 PRM） |
| **信噪比** | 低（长推导只末尾一个信号） | 高（每步反馈） |
| **典型** | GRPO/R1 数学（rule-based） | PRM (Process Reward Model) |

结果监督可直接检查最终答案，过程监督则要定义步骤边界和判定标准。[[GRPO]] 可以配合两种监督。动态采样属于另一个可独立选择的机制，见 [[sequence packing与动态采样]]。

### 3.6 reward 的稀疏度与 GRPO 的信号制造

二元奖励即使只有 0 和 1，只要组内有对有错，[[GRPO]] 就能形成非零优势。非零优势不保证非零参数梯度，还需检查有效掩码、裁剪和不同样本的梯度是否抵消。若全组同分，中心化后的奖励项为零，其他辅助损失仍可能起作用。使用 [[sequence packing与动态采样]] 讨论的重采策略时，同时记录每题生成次数和有效组比例。

## 4. 数学原理 / 公式

### 4.1 推导：rule-based reward 的无偏性（vs RM 的 proxy 偏差）

设真实二元判定为 $r^*$，程序判定为 $v$。只有判定不一致时，差值才非零。误报时差值为 1，漏报时为 $-1$，因此

$$
\mathbb E[v-r^*]=P(v=1,r^*=0)-P(v=0,r^*=1).
$$

若每条判定都准确，右侧为零。反过来，即使两类错误概率相等，平均偏差为零，具体样本仍可能全部判错。策略分布改变后，两类错误的概率也会改变。学习型奖励模型与规则判题器都要用独立标签校验，不能仅凭奖励来源判断有无偏差。

### 4.2 推导：reward 期望与方差（GRPO group 的信号条件）

假设固定同一题，独立同分布采样 $G$ 条，奖励 $r_1,\ldots,r_G$ 为二元判定。组内 advantage $\hat A_i=(r_i-\bar r)/\sigma_r$。

**期望**（rule-based 0/1 reward，单条对概率 $p$）：

$$\mathbb{E}[r_i]=p,\quad \bar r=\frac1G\sum_j r_j\to p\ (G\to\infty)$$

**方差**：

$$\mathrm{Var}[r_i]=p(1-p),\quad \sigma_r=\sqrt{p(1-p)}$$

当 $p=0.5$ 时，二元奖励的总体标准差最大。有限组仍可能全对或全错。独立采样 $G$ 次，出现这两种情况的概率之和为 $p^G+(1-p)^G$，见 [[sequence packing与动态采样]]。

**二元奖励下的标准化优势**。设 $G$ 条中 $k$ 条正确，使用总体标准差，且 $0<k<G$。

$$\hat A_{\text{对}}=\frac{1-\bar r}{\sigma_r}=\frac{1-k/G}{\sqrt{(k/G)(1-k/G)}}=\sqrt{\frac{1-k/G}{k/G}},\quad \hat A_{\text{错}}=-\sqrt{\frac{k/G}{1-k/G}}$$

当 $k=G/2$ 时，正确和错误回答分别为 $+1$ 和 $-1$。当 $k=1$ 时，唯一正确回答的优势为 $\sqrt{G-1}$。全组同分时标准差为零，应过滤或明确处理零分母。仅凭正确数不能判断哪组梯度最有用。

### 4.3 长度惩罚会改变目标吗

若逐步加入 $F_t=\gamma\Phi(s_{t+1})-\Phi(s_t)$，将折扣项相加，中间项相消，只剩 $-\Phi(s_0)+\gamma^T\Phi(s_T)$。当终点势为零、初始状态固定时，附加回报与行为无关。

[[DAPO]] 的超长惩罚直接依赖回答长度。两条同样正确的回答，只有较长的一条被扣分时，排序就会变化。评估时应分开记录原始正确率、长度惩罚和最终奖励。

### 4.4 推导：pass@k 的期望 reward

固定题目，独立采样 $k$ 条，设每条通过测试的概率都是 $p$。全失败的概率是 $(1-p)^k$，取补集得到至少一条通过的概率。

$$\text{pass@k}=1-(1-p)^k$$

- $p=0.1, k=1$：pass@1=0.1（难）；
- $p=0.1, k=8$：pass@8=$1-0.9^8\approx0.57$（宽容，鼓励探索）；
- $p\to0$：pass@k$\to0$（再宽容也救不了全错）。

若把同一个 pass@k 结果发给组内全部回答，组内中心化后反而没有相对奖励信号。评测时也要区分假设已知 $p$ 的理论概率与有限样本估计。


## 5. 代码示例（可选）

下述数值判题和用例归约在 Python 3.9 标准库环境验证。测试没有启动沙箱或执行模型生成的代码。

### 5.1 rule-based 数学 verifier（对 `\boxed{}` 答案）

下面只接受一个最终标记，允许整数、小数、普通分数以及整数分子分母的简单 LaTeX 分数。使用 Python 标准库，不对回答执行表达式。通用符号等价和任意嵌套表达式不在本例范围内。

```python
import re
from fractions import Fraction

def math_verifier(response, ground_truth):
    if len(response) > 4096 or response.count(r"\boxed{") != 1:
        return 0.0
    prefix, raw = response.rstrip().split(r"\boxed{")
    if not raw.endswith("}"):
        return 0.0
    value = raw[:-1].strip()
    frac = re.fullmatch(r"\\frac\{(-?\d+)\}\{(\d+)\}", value)
    if frac:
        value = "/".join(frac.groups())
    if len(value) > 128 or not re.fullmatch(r"-?\d+(?:[./]\d+)?", value):
        return 0.0
    try:
        predicted = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return float(predicted == Fraction(ground_truth))

assert math_verifier(r"所以 \boxed{42}", "42") == 1
assert math_verifier(r"\boxed{\frac{1}{2}}", "0.5") == 1
assert math_verifier(r"\boxed{7}", "42") == 0
assert math_verifier("没给答案", "42") == 0
assert math_verifier(r"\boxed{5}\boxed{7}", "5") == 0
assert math_verifier(r"\boxed{1/0}", "1") == 0
```

### 5.2 function reward：代码沙箱跑 unittest

假设独立评测服务为每个测试用例返回一个状态，`fail` 表示答案错误，`infra_error` 表示服务故障。故障按重试策略处理，不能悄悄记作答错。下面的标准库示例只测试结果归约，不启动执行器。

```python
def score_cases(results, expected_count):
    if expected_count <= 0 or len(results) != expected_count:
        raise ValueError("测试结果缺失或重复")
    if any(status not in {"pass", "fail"} for status in results):
        return None
    return results.count("pass") / expected_count

assert score_cases(["pass", "pass", "pass"], 3) == 1.0
assert score_cases(["fail", "pass", "fail"], 3) == 1/3
assert score_cases(["fail", "infra_error"], 2) is None
```

### 5.3 Overlong Reward Shaping（DAPO §3.4）

```python
def overlong_reward_shaping(length: int, L_max: int = 4096,
                            L_cache: int = 512) -> float:
    """DAPO Soft Overlong Punishment: 超过 L_max-L_cache 后线性罚到 -1."""
    if length <= L_max - L_cache:
        return 0.0
    if length > L_max:
        return -1.0
    return -(length - (L_max - L_cache)) / L_cache

# total reward = correctness + shaping
def total_reward(correct: bool, length: int) -> float:
    r_correct = 1.0 if correct else 0.0
    return r_correct + overlong_reward_shaping(length)
    # 截断样本 (length>L_max): 即使答案对也只 ~0 (被 shaping 拉低), 鼓励"该停就停"
```


## 6. 与其他知识点的关系

- **上游（依赖）**: [[trajectory generation]]（verifier 给采出的 trajectory 打 reward）、[[rollout worker]]（rollout 端常集成 verifier 做 timely 过滤）、[[Reward Model]]（reward 三来源之一，主观任务路线）、[[GRPO]]（group sampling + rule-based reward = 信号链）、[[DAPO]]（Overlong Reward Shaping 是其 Trick 4）。
- **下游（应用）**: [[整体目录#十七、RL 训推一体框架|17-RL训推一体框架]] reward 工程（reward 决定 advantage 决定梯度）、[[sequence packing与动态采样]]（Dynamic Sampling 靠 verifier 判全对/全错过滤）、[[synchronous与asynchronous rollout]]（partial/timely rollout 在 rollout 端跑 verifier）、[[reward hacking]]（独立验证规则是否覆盖任务）。
- **对比 / 易混**:
  - **本条 vs [[Reward Model]]**：本条是 reward 三来源总览（RM + rule-based + function），[[Reward Model]] 是其中 RM 路线的深入（偏好数据 + Bradley-Terry + 训练）。本条讲"选哪条路线"，[[Reward Model]] 讲"RM 怎么训"。
  - **rule-based verifier vs function reward**：前者对答案/正则（静态判），后者沙箱执行（动态跑）。代码题常两者叠加（编译通过 rule-based + 测试过 function）。
  - **过程 reward (PRM) vs 结果 reward (ORM)**：前者每步打分（稠密但贵），后者只末尾对错（稀疏但廉）。GRPO/R1 选 ORM + group sampling 弥补稀疏。详见 §3.5。
- **本条 vs [[reward hacking]]**。前者解释评分来源，后者分析代理指标怎样偏离真实任务。

  - [[DAPO]] 的软惩罚仅在超过长度阈值后生效。它改变奖励，[[token-level与sequence-level objective]] 中的分母改变样本权重。

- **三篇互链**: [[synchronous与asynchronous rollout]]（timely rollout 在 rollout 端跑 verifier）、[[sequence packing与动态采样]]（Dynamic Sampling 靠 verifier 判全对/全错）。


## 7. 常见误区与易错点

> [!warning] 误区 1：function reward 就是 rule-based
> 本文把静态判定和动态执行分开讲。实际项目中的 function reward 可能泛指两者，应先看函数是否执行候选代码、是否依赖外部服务。

> [!warning] 误区 2：rule-based reward 比 RM 好
> 不绝对。rule-based 只限**可验证任务**（数学/代码/格式），开放对话（有用性/无害性）无标准答案，仍需 RM。"哪个好"取决于任务的可验证性。数学/代码 RL 选 rule-based 是任务匹配，非 rule-based 万能。详见 §2.4。

> [!warning] 误区 3：Overlong Reward Shaping 是 length penalty
> 不完全。Overlong Reward Shaping 是 DAPO 特定的**软惩罚**——只在接近截断区间 $[L_{max}-L_{cache}, L_{max}]$ 线性罚，短样本 $R_{len}=0$ 不影响。与固定 length penalty（每 token 罚常数）不同，前者更平滑、不杀短样本、专治"超长截断噪声"。详见 §3.5、[[DAPO]] §3.5。

> [!warning] 误区 4：rule-based 防一切 reward hacking
> rule-based 防的是**proxy 钻空**（RM 的 Goodhart），但不防**verifier 漏洞被利用**——如模型生成让测试用例误判的代码（mock 全局函数、篡改断言、catch 异常吞掉）。这需**测试用例设计严谨**（隔离测试、禁 monkeypatch、独立断言）。rule-based 降低了 hack 风险但非零，仍需测试工程。详见 §8.3。

> [!warning] 误区 5：reward 越稠密越好（上 PRM）
> 过程 reward（PRM）稠密但要标每步对错（贵）或训 PRM（又回 RM 痛点）。R1/GRPO 选结果 reward + group sampling 弥补稀疏，更省更稳。PRM 在特定场景（如数学每步可标）有用，但非"稠密一定好"。reward 工程是**信噪比 vs 成本**的权衡，非越稠越好。详见 §3.5。

（"verifier 一定无偏""沙箱靠禁 import 就够"两个误区见 §4.1 补充与 §3.4 的 callout。）


## 8. 延伸细节

### 8.1 R1 范式与 rule-based reward 的爆发

[DeepSeek-R1 图 2](https://arxiv.org/pdf/2501.12948#page=6) 展示了正确性和格式奖励的使用，图 6 也展示了训练奖励与独立表现背离的案例。先用已知对错的回答校准验证器，再按题型、长度、截断原因观察组内差异。不要从打分方式推断 KL 系数。

### 8.2 沙箱的工程实现层级

分别记录入队、环境准备、运行、判分与销毁耗时。复用环境前要验证不同作业的文件和状态不会互相污染。工具执行的可信边界与回放见 [[sandbox与轨迹回放]]，测量吞吐的口径见 [[sampling throughput]]。

### 8.3 verifier 漏洞与测试工程

先喂一个已知正确答案和一个错误答案。若都得 0，优先检查标签、模板、解析和服务状态。若能区分，再查实际模型的采样多样性和长度上限。回归用例要覆盖重复键、字符串数字、互相矛盾的多段答案、截断和尾随文本。保存判题器版本和失败原因，用留出的测试集审查高奖失败样本。

### 8.4 与采样工程、时序的耦合

verifier 在 RL pipeline 里常跑在 **rollout 端**（timely rollout，pre-filter，详见 [[sequence packing与动态采样]] §3.4）——采完一个 group 立刻判 reward、全对/全错当场丢、不送回 trainer 浪费训练算力。这要求 rollout 端集成 verifier（数学对答案 CPU 即可、代码沙箱需容器），增加 rollout 端复杂度但省训练端算力。与 [[synchronous与asynchronous rollout]] 的 partial 模式天然契合——partial 凑够有效（verifier 判过的）样本就训。三篇（采样时序 + 采样工程 + reward 工程）构成 RL 训推一体的采训链路。

### 8.5 内容来源

reward 三来源（RM / rule-based / function）综合自 RLHF 标准（[[Reward Model]]）、GRPO/R1 范式（[[GRPO]] §3、[[RL角色拓扑]] §3.4 rule-based verifier）。rule-based 在数学/代码 RL 流行的原因（结果可验证、可省去独立 RM）综合自 DeepSeek-R1 / GRPO 论文与社区实践。沙箱执行（容器/cgroups/seccomp/超时）综合自 verl/OpenRLHF code rollout 工程实践与 SWE-agent。Overlong Reward Shaping（Soft Punishment + Filtering）来自 DAPO 论文（arXiv:2503.14476 §3.4，已联网核实，与 [[DAPO]] §3.5 一致）。pass@k 来自 HumanEval (Chen et al. 2021) 标准。reward 期望/方差推导基于 0/1 reward 的 Bernoulli 统计 + GRPO group-relative advantage。截至 2026-07。

---
相关: [[整体目录#86. reward 工程|reward工程]] | [[Reward Model]] | [[reward hacking]] | [[GRPO]] | [[DAPO]] | [[trajectory generation]] | [[rollout worker]] | [[sequence packing与动态采样]] | [[synchronous与asynchronous rollout]] | [[RL角色拓扑]] | [[sampling throughput]] | [[continuous batching的调度实现]] | [[token-level与sequence-level objective]]
