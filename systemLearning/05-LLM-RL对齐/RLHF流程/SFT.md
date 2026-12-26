# SFT

> **所属章节**: [[整体目录#16. RLHF流程|RLHF流程]]
> **所属模块**: [[整体目录#五、LLM RL（RLHF / RLAIF）|05-LLM-RL对齐]]
> **难度**: 中等（RLHF 的起点，工程成熟但细节多）

## 1. 一句话定义

**SFT（Supervised Fine-Tuning，监督微调）** 用示范输入 $x$ 和回答 $y$ 微调已有模型。以自回归模型为例，训练时给出真实前缀，让模型提高下一示范 token 的条件概率。SFT 本身属于后训练，示范可以由人撰写，也可以由模型生成后筛选。

> [!example] 同一道题的三种训练数据
> 要求把 $2+3$ 的结果写成只含整数 `answer` 的 JSON 对象。SFT 给出 `{"answer":5}` 作为示范。[[DPO]] 可以把这个回答和违反格式的 `5` 组成偏好对。在线 [[GRPO]] 可以让模型先生成四份回答，再根据判题器分数算相对优势。若筛出高分回答后只做交叉熵，这一步仍是 SFT。

## 2. 为什么需要它（动机与背景）

预训练让模型从文本、代码等序列中学习预测下一个 token。它可能会算出 $2+3$，也可能继续出题或输出多余解释。SFT 直接示范在给定指令、角色和格式下如何作答。

在 [InstructGPT 图 2](https://arxiv.org/pdf/2203.02155#page=6) 的三阶段流程中，先做示范微调，再训练 [[Reward Model]]，最后用 [[PPO optimization]] 更新策略。SFT 权重既可以初始化训练策略，也可保留一份固定快照供参考 KL 或偏好学习使用。两份权重的后续更新规则不同。

训练顺序取决于任务。[DeepSeek-R1 图 2](https://arxiv.org/pdf/2501.12948#page=6) 展示了从基础模型直接进行 RL 的 R1-Zero，以及组合冷启动 SFT、推理 RL、筛选后再监督训练与综合 RL 的 R1。

## 3. 核心概念详解

### 3.1 SFT 的损失（与预训练同形，数据不同）

$$
\mathcal{L}_{\text{SFT}}(\theta)=-\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t})
$$

这里 $T$ 是示范回答的有效长度。预训练与 SFT 都可以使用交叉熵。此处的 **teacher forcing** 表示训练时把示范前缀 $y_{<t}$ 与指令拼在一起，模型从这些上下文预测 $y_t$。若目标概率从 0.2 提升到 0.5，该位置损失由 $-\ln(0.2)\approx1.609$ 降至 $-\ln(0.5)\approx0.693$。

> [!note] `loss_mask = 0` 时模型还能看到题目吗？
> 能。只监督回答时，prompt 免于直接计算预测损失，但模型仍能注意到输入，回答的梯度也可以沿上下文路径传播。因果遮挡与 `attention_mask` 决定哪些位置可被读取。多轮对话还可只监督助手回合，具体由模板和训练目标决定。六个位置的移位例子见 [[rollout train reference logprob一致性]]，另可对照 [TRL 的完成段监督说明](https://huggingface.co/docs/trl/en/sft_trainer#train-on-completion-only)。

### 3.2 数据格式（三种主流）

| 格式 | 结构 | 代表 |
|---|---|---|
| **Alpaca** | `{"instruction":..., "input":..., "output":...}` 拼成模板 | Alpaca/_Self-Instruct |
| **ShareGPT** | 多轮对话 `[{role:user,content:...},{role:assistant,content:...}]` | Vicuna/ShareGPT |
| **OpenAI ChatML** | `<\|im_start\|>user\n...<\|im_end\|>` 特殊 token 分隔 | 现代聊天模型 |

模板示例（Alpaca 风格）：
```
Below is an instruction... Instruction: {x} Response: {y}
```
模型学的是"看到 Instruction 就开始生成 Response"。模板设计影响泛化（不同模板同模型效果差异大）。

### 3.3 SFT 与预训练的对比

| 维度 | 预训练 | 指令 SFT |
|---|---|---|
| 数据 | 广泛的文本、代码等 | 指令、对话和示范 |
| 目标位置 | 常覆盖连续有效文本 | 可只监督回答、助手回合或全序列 |
| 初始化 | 可从随机权重开始，或继续已有预训练 | 基础模型或已有微调模型 |
| 验收 | 留出语料上的损失与能力评测 | 指令遵循、格式、任务正确率与通用能力保留 |

SFT 数据规模较小时，应结合验证集比较学习率、训练轮数和模板，不宜把固定轮数当作过拟合边界。

### 3.4 SFT 的"对齐"意义

示范本身也能传达偏好，但通常不会直接比较两个回答。若任务需要区分多份都能接受的回答，可用显式偏好对训练 [[Reward Model]] 或 [[DPO]]。若可在线验证结果，还可采用 [[verifier与function reward|可验证奖励]]。

### 3.5 SFT 作为 reference model

在一种常见配置中，$\pi_{\text{ref}}=\pi_{\text{SFT}}$ 固定。用 $-\beta D_{\rm KL}(\pi_\theta\Vert\pi_{\text{ref}})$ 惩罚策略相对它的漂移，$\beta$ 决定惩罚强度。它不同于 PPO 每轮固定的旧策略快照，逐 token 的概率与分母见 [[rollout train reference logprob一致性]]。

### 3.6 SFT 的变体

- **Instruction tuning**：用指令数据进行 SFT 的一种形式；
- **Chain-of-Thought SFT (CoT-SFT)**：示范含推理过程，教模型"想一步答一步"；
- **Constitutional AI (CAI) / RLAIF**：用 AI（而非人工）生成 SFT 数据或偏好，降低人工成本；
- **多阶段 SFT**：先通用 SFT，再领域 SFT（代码/数学），分层对齐。

## 4. 数学原理 / 公式

### 4.1 SFT 损失推导

给定数据集 $\mathcal{D}=\{(x^{(i)},y^{(i)})\}$，最大化示范的对数似然：

$$
\max_\theta\sum_{(x,y)\in\mathcal{D}}\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t})
$$

等价于最小化负对数似然（交叉熵）：

$$
\mathcal{L}_{\text{SFT}}=-\sum_{(x,y)}\sum_t\log\pi_\theta(y_t\mid x,y_{<t})
$$

- $\pi_\theta(y_t|x,y_{<t})=\text{softmax}(z_\theta(x,y_{<t}))_{y_t}$，$z$ 是模型 logits；
- 梯度 $\nabla_\theta\mathcal{L}=-\sum_t\nabla\log\pi_\theta(\cdot)$，这里省略了已给定的输入、示范前缀和目标 token。

### 4.2 teacher forcing 与 exposure bias

训练用真实前缀 $y_{<t}$，推理用模型自生成前缀 $\hat y_{<t}$。两者分布不同 → **exposure bias**：模型没学过"自己出错后怎么接着生成"，推理一旦某 token 偏，后续雪崩。详见 [[exposure bias]]。

### 4.3 SFT 与 REINFORCE 的同构

两者都可复用前向、目标 token 对数概率和反向传播。区别在于数据分布与权重。SFT 在固定示范分布上求 $\mathbb E_{\rm data}[\nabla\log\pi_\theta]$。[[REINFORCE]] 使用策略采样并乘以回报。若给策略采样的所有动作恒定奖励 1，期望梯度为 $\sum_a\nabla\pi_\theta(a\mid s)=0$，不能据此把 SFT 等同于常数奖励的在线 RL。

### 4.4 灾难性遗忘的形式化

SFT 损失只覆盖指令分布 $\mathcal{D}_{\text{instr}}$，预训练分布 $\mathcal{D}_{\text{web}}$ 上没梯度 → 模型在 $\mathcal{D}_{\text{web}}$ 上的能力退化（"遗忘"）。缓解：小 lr、少 epoch、混预训练数据（REGMIX）、参数高效微调（LoRA）少动原权重。

## 5. 代码示例

用 Python 3.9、PyTorch 2.8.0 CPU 做一次合成样本更新。两个回答长度不同，用单个字符代表一个 token。输入长度包括模板，EOS 纳入损失，右侧 PAD 不纳入。随机初始化的小模型只演示监督目标和一次参数更新，不能据此评估真实预训练模型的微调效果。

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

torch.manual_seed(7)
pairs = [("问：2+3？答：", '{"answer":5}'), ("问：1+1？答：", "2")]
vocab = {c:i+2 for i,c in enumerate(sorted(set("".join(x+y for x,y in pairs))))}
pad, eos = 0, 1
rows = [torch.tensor([vocab[c] for c in x+y] + [eos]) for x,y in pairs]
ids = pad_sequence(rows, batch_first=True, padding_value=pad)
start = torch.tensor([len(x) for x, _ in pairs])[:, None]
target_pos = torch.arange(1, ids.size(1))
valid = (target_pos >= start) & (ids[:, 1:] != pad)
assert valid.sum(1).tolist() == [len(y)+1 for x,y in pairs]
assert valid[0, len(pairs[0][0])-1] and not valid[1, -1]

class LM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, 16, padding_idx=pad)
        self.rnn = nn.LSTM(16, 16, batch_first=True)
        self.head = nn.Linear(16, size)

    def forward(self, tokens):
        hidden, _ = self.rnn(self.emb(tokens))
        return self.head(hidden)

model = LM(len(vocab)+2)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
logits = model(ids[:, :-1])
labels = ids[:, 1:].masked_fill(~valid, -100)
loss = nn.functional.cross_entropy(logits.flatten(0,1), labels.flatten())
before = model.head.weight.detach().clone()
opt.zero_grad()
loss.backward()
opt.step()
assert torch.isfinite(loss) and not torch.equal(before, model.head.weight)
```

若回答首 token 的原始下标为 $P$，预测它的是第 $P-1$ 行 logits。上述手动移位只做一次。调用内部移位的模型 API 时，传入与原始输入等长的 labels，并按真实长度屏蔽填充。真实 tokenizer 可能在模板边界合并字符，应根据实际模板展开后的 token 位置定位回答。

## 6. 与其他知识点的关系

- **上游（依赖）**: 预训练（基座模型来源）、[[nn.Module]]/[[forward与backward]]（模型与训练框架）、交叉熵/[[损失函数分类]]、teacher forcing。
- **下游（应用）**: [[Reward Model]]（RM 常从 SFT 模型初始化）、[[PPO optimization]]（$\pi_{\text{ref}}=\pi_{\text{SFT}}$）、[[KL penalty与KL control]]（KL 约束到 SFT）、[[DPO]]/[[IPO]]（以 SFT 为 $\pi_{\text{ref}}$ 与起点）、[[exposure bias]]（SFT 的 teacher forcing 副作用）。
- **对比 / 易混**:
  - **SFT vs 预训练**：前者微调教服从指令，后者从零学语言；损失同形，数据/学习率/epoch 不同。
  - **SFT vs RLHF (PPO)**：SFT 用示范教"怎么答"，PPO 用 reward 教"哪个答更好"；SFT 是 PPO 的起点与锚点。
  - **SFT vs DPO**：DPO 不需 RM/rollout，直接在 SFT 上用偏好数据微调；SFT 是 DPO 的 $\pi_{\text{ref}}$。
  - **SFT vs instruction tuning**：后者特指用指令数据微调。
  - **SFT vs few-shot prompting**：前者改模型权重，后者只在 prompt 里给示例不改权重。

## 7. 常见误区与易错点

- **回答首 token 丢失**。检查是在原始目标坐标还是在移位后的 logits 坐标构建掩码。
- **填充计入损失**。若 EOS 与 PAD 共用编号，不能只依赖编号区分，需保留真实长度。
- **训练损失下降但任务变差**。检查数据质量、模板一致性、过拟合与通用能力退化，比较不同起点和训练轮数。
- **参考模型跟着更新**。若训练目标要求固定参考，核对模型副本、梯度开关和优化器参数组。

## 8. 延伸细节

### 8.1 SFT 数据规模与质量

- 经典 InstructGPT：~13k 条 SFT 数据；
- Alpaca：52k 条（Self-Instruct 用 text-davinci-003 生成）；
- LLaMA-2 chat：SFT 数据远多于 InstructGPT，质量严控；
- 共识：**数据质量 > 数量**，几千条高质量 > 几万条低质。

### 8.2 LoRA / QLoRA 微调

全量 SFT 要更新所有参数，大模型显存吃紧。LoRA 冻结原权重，只训低秩增量 $W+\Delta W=W+BA$（$B,A$ 小矩阵），显存大降、质量接近全量。QLoRA 进一步把基座 4bit 量化。是开源社区 SFT 主流。但注意：DPO/PPO 的 reference model 仍需完整权重算 KL，LoRA 增量要合并或单独存。

### 8.3 SFT 之后是否还要 RLHF

- 只 SFT：很多开源模型（Vicuna 早期、Alpaca）只 SFT 即可用，效果已不错；
- SFT + RLHF/DPO：进一步偏好对齐，安全性/有用性/诚实性更好（Llama-2-chat、InstructGPT）；
- 趋势：SFT 打底 + DPO/RLHF 精修，是现代对齐标配。

### 8.4 SFT 的评估

- 自动：验证集 perplexity、MMLU/Benchmark 准确率；
- 人工：帮 assist（helpful）、安全（safe）、诚实（honest）的人工评分；
- 注意：SFT 易在 benchmark 上过拟合（背答案），要 unseen 测试集。

### 8.5 SFT 与 RLAIF / Constitutional AI

Anthropic 的 CAI/RLAIF：用 AI（更强模型）生成 SFT 数据或偏好标注，降低人工成本。SFT 数据可由 AI 生成（"self-instruct""_backtranslation_"），质量接近人工但需过滤。这是 SFT 数据获取的规模化路径。

### 8.6 SFT 的"指令泛化"

好的 SFT 不仅学会具体示范，还**泛化到未见过的指令**（"instruction generalization"）。关键：数据多样性（覆盖多种任务类型）+ 模板多样性 + 适度规模。单一任务 SFT 会过拟合到该任务。

---
相关: [[整体目录#16. RLHF流程|RLHF流程]]、[[Reward Model]]、[[PPO optimization]]、[[KL penalty与KL control]]、[[DPO]]、[[IPO]]、[[exposure bias]]、[[nn.Module]]、[[损失函数分类]]、[[REINFORCE]]
