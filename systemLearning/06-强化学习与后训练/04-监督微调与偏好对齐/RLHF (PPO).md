# RLHF (PPO)

> **所属章节**: [[整体目录#6.4 监督微调与偏好对齐|监督微调与偏好对齐]]
> **所属模块**: [[整体目录#六、强化学习与后训练|06-强化学习与后训练]]
> **难度**: 难（对齐算法的"显式 RL"基线，理解 DPO/IPO/KTO 的参照点）

## 1. 一句话定义

**RLHF（Reinforcement Learning from Human Feedback）** 从人类反馈提取训练信号。以 [InstructGPT 图 2](https://arxiv.org/pdf/2203.02155#page=6) 为例，先做 [[SFT]]，再训练 [[Reward Model]]，最后用 [[PPO optimization]] 优化策略。本文比较方法选择，具体四角色和逐 token 更新见 [[PPO optimization]]。

**反馈来源和优化方法是两个选择。** 人工偏好、AI 反馈（RLAIF）和可验证结果（RLVR）描述反馈从哪里来。更新时可选 PPO 或 [[GRPO]]。还可以用固定偏好对直接做 [[DPO]]。

## 2. 为什么需要它（动机与背景）

若同一问题有多种合理答案，比较两份回答有时比撰写唯一示范更容易。奖励模型从比较中学习排序，再为策略新生成的回答评分。RL 可根据这些反馈调整策略，代价是在线采样和评分。若只有固定偏好对，基于 [[DPO]]、[[IPO]] 或 [[KTO]] 的流程具有不同的数据要求与开销。

例如对要求 JSON 格式的算术题，可让人类比较回答，也可用规则同时检查结构和数值。后者属于 [[verifier与function reward|可验证奖励]]。[Tülu 3 图 18](https://arxiv.org/pdf/2411.15124#page=31) 展示了规则判分配合 PPO 的例子。若只筛选高分答案再做交叉熵，当前训练步骤仍是 SFT。

## 3. 核心概念详解

### 3.1 RLHF 三阶段 pipeline

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────────┐
│  阶段1 SFT  │ -> │  阶段2 RM    │ -> │  阶段3 PPO          │
│  示范微调   │    │  偏好→打分器 │    │  KL-constrained RL  │
│  π_SFT      │    │  r_φ         │    │  π_θ ← 优化         │
└─────────────┘    └──────────────┘    └─────────────────────┘
   人类示范          人类偏好对           prompt + 在线 rollout
   (高质量回答)      (chosen/rejected)   (actor 生成,RM 打分)
   监督学习          判别学习             强化学习
```

- **阶段 1 [[SFT]]**：$\pi_{\text{pretrained}}$ + 高质量 (prompt, response) 示范 → $\pi_{\text{SFT}}$（学指令服从，当 reference $\pi_{\text{ref}}$ 与 actor 初始化）；
- **阶段 2 [[Reward Model]]**：人类标 (prompt, chosen, rejected) 偏好对 → 训 $r_\phi$（Bradley-Terry 损失，输出标量 reward）；
- **阶段 3 [[PPO optimization]]**：$\pi_{\text{SFT}}$ 当 actor 初始化 + $r_\phi$ 当 reward + $\pi_{\text{ref}}=\pi_{\text{SFT}}$ 做 KL 锚点 → PPO 优化得 $\pi_\theta$（对齐后的 LLM）。

### 3.2 PPO 在 RLHF 中的角色（为什么是 PPO）

PPO 以一阶优化更新策略，能有限次复用昂贵的生成结果。[[PPO clipped objective]] 限制有利方向的额外收益，无法保证实际 KL 严格小于阈值。与 [[REINFORCE]] 的直接回报估计相比，可配合 critic 和 [[GAE]] 减小方差。TRPO 则近似求解含 KL 约束的问题。若同题能多次生成且有明显分差，[[GRPO]] 可以省去独立 critic。

### 3.3 对齐算法谱系（第 16 节全景）

按常见训练配置比较。表中的在线生成仅指优化期间，准备偏好数据的成本另计。

| 方法 | 优化期间的输入 | 在线生成 | 额外工作 |
|---|---|---|---|
| 本文的 RLHF + PPO | 题目、在线回答、学习到的评分 | 需要 | 训练奖励模型与 critic |
| RLVR + GRPO | 题目、同题多答、验证结果 | 需要 | 判题、等待题组、检查分差 |
| [[DPO]] 与 [[IPO]] | 固定优选与落选对 | 经典离线版本不需要 | 参考概率与偏好损失 |
| [[KTO]] | 可用单条好坏标签 | 离线版本不需要 | 标签比例和参考分布 |

不同起点、数据和信号覆盖会改变结果。评估时对齐独立评测集、生成预算和训练成本。

### 3.4 训练动态与监控信号

同时监控独立评测、奖励、生成长度、熵、参考 KL、更新前后 KL、发生裁剪的比例和价值预测质量。奖励上升而独立评测下降时排查 [[reward hacking]]。参考偏移过快时检查 [[KL explosion]]，多样性下降时检查 [[policy collapse]] 与 [[mode collapse]]。阈值要结合基线、样本长度和归约方式确定。

### 3.5 数据与超参（InstructGPT 标定）

[InstructGPT 表 6](https://arxiv.org/pdf/2203.02155#page=33) 按训练 prompt 统计，SFT 为 $11295+1430=12725$，RM 为 $6623+26584=33207$，PPO 为 31144。一次排序可产生多个偏好对，因此 RM 的 prompt 数与偏好对数不能互换。[训练附录](https://arxiv.org/pdf/2203.02155#page=42) 记录参考 KL 系数 $\beta=0.02$ 和 256k 条训练 episode。此处数字描述该研究配置。

## 4. 数学原理 / 公式

### 4.1 RLHF 目标（KL-constrained reward maximization）

$$
\max_\theta\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot|x)}\bigl[r_\phi(x,y)\bigr]\quad\text{s.t.}\quad\mathbb{E}_{x,y\sim\pi_\theta}\bigl[\text{KL}(\pi_\theta(\cdot|x)\big\|\pi_{\text{ref}}(\cdot|x))\bigr]\le\delta
$$

拉格朗日松弛 → 无约束 $\max_\theta\mathbb{E}[r]-\beta\,\text{KL}$，β 是约束价格（[[KL penalty与KL control]] §4.1）。**PPO 是此目标的 RL 求解器**：用 rollout 估 $\mathbb{E}_{y\sim\pi_\theta}$、用 [[GAE]] 算 advantage、用 clip + KL penalty + target_kl 三重约束近似求解。

### 4.2 PPO 损失（actor 部分，token 级）

$$
L^{CLIP}(\theta)=-\mathbb{E}_t\bigl[\min(\rho_t\hat A_t,\,\text{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\bigr]
$$

- $\rho_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{old}}(a_t|s_t)$，token 级 ratio；
- $\hat A_t$：GAE 倒推的 advantage（detach）；
- 加 critic loss + entropy bonus 成总 loss（详见 [[PPO optimization]] §4.2、[[PPO clipped objective]] §3.6）。

### 4.3 闭式最优解（DPO 的出发点，关键对照）

§4.1 目标有**闭式最优解**（这是 [[DPO]] 的推导起点）：
$$
\pi^*(y|x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y|x)\exp\!\Bigl(\frac{r_\phi(x,y)}{\beta}\Bigr)
$$
反解得 $r_\phi(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)}+\beta\log Z(x)$。代入 Bradley-Terry 偏好损失 → DPO 损失（无需 rollout/RM/critic）。

> [!tip] PPO vs DPO 的本质对照
> - **PPO**：显式跑 RL 求 $\pi^*$（rollout + RM + critic + clip）——重但灵活，能在线探索；
> - **DPO**：用闭式解直接训 $\pi^*$（只需偏好对 + 两个 logp）——轻但离线。
> 两者优化的是**同一个目标** §4.1，只是路径不同。理解此闭式解是理解 DPO 家族（[[IPO]]/[[KTO]]）的前提。

## 5. 代码示例

极简三阶段调度（每阶段细节见各自专篇）：

```python
import torch, torch.nn as nn, torch.nn.functional as F, copy

class LM(nn.Module):
    """极简 LLM:emb + lstm + head"""
    def __init__(s, v, d):
        super().__init__(); s.emb=nn.Embedding(v,d); s.lstm=nn.LSTM(d,d,batch_first=True); s.head=nn.Linear(d,v)
    def forward(s, x):
        h,_=s.lstm(s.emb(x)); return s.head(h)
    def logp(s, x, a):
        ctx = torch.cat([x, a[:, :-1]], 1)
        logits = s(ctx)[:, x.size(1)-1:]
        return F.log_softmax(logits,-1).gather(-1,a.unsqueeze(-1)).squeeze(-1)

V, D = 50, 32
pi = LM(V, D)                                  # 预训练模型(简化)

# ========== 阶段1: SFT(示范微调) ==========
sft_data = [(torch.randint(0,V,(1,8)), torch.randint(0,V,(1,8))) for _ in range(20)]  # (prompt,resp)
opt_sft = torch.optim.Adam(pi.parameters(), 1e-5)
for ep in range(3):
    for x, y in sft_data:
        loss = -pi.logp(x, y).mean()           # teacher forcing 负对数似然
        opt_sft.zero_grad(); loss.backward(); opt_sft.step()
pi_sft = copy.deepcopy(pi)                      # π_SFT = reference = actor 初始化

# ========== 阶段2: Reward Model(偏好对) ==========
class RM(nn.Module):
    def __init__(s, v, d):
        super().__init__(); s.emb=nn.Embedding(v,d); s.lstm=nn.LSTM(d,d,batch_first=True); s.s=nn.Linear(d,1)
    def forward(s, x):
        h,_=s.lstm(s.emb(x)); return s.s(h[:,-1]).squeeze(-1)
rm = RM(V, D)
pref_data = [tuple(torch.randint(0,V,(1,8)) for _ in range(3)) for _ in range(20)]
opt_rm = torch.optim.Adam(rm.parameters(), 1e-5)
for ep in range(3):
    for x, yc, yr in pref_data:              # 同一输入下的两份回答

        rc, rr = rm(torch.cat([x, yc], 1)), rm(torch.cat([x, yr], 1))
        loss = -F.logsigmoid(rc - rr)          # Bradley-Terry
        opt_rm.zero_grad(); loss.backward(); opt_rm.step()
for p in rm.parameters(): p.requires_grad_(False)

# ========== 阶段3: PPO(详见 PPO optimization.md) ==========
# 这里只标框架,完整实现见 [[PPO optimization]] §5
actor = copy.deepcopy(pi_sft)                  # actor 初始化 = π_SFT
ref = copy.deepcopy(pi_sft)                     # reference 冻结
for p in ref.parameters(): p.requires_grad_(False)
opt_ppo = torch.optim.Adam(actor.parameters(), 1e-6)
# PPO loop: rollout(actor 生成) -> reward(rm - β·KL) -> advantage(GAE) -> update(clip+vf)
# ... 见 PPO optimization.md §5 ...
print("示范与偏好训练完成，已初始化 PPO 角色，尚未执行 PPO 更新")
```

> [!note] 完整 PPO 实现见 [[PPO optimization]] §5，本篇只示三阶段调度骨架。

## 6. 与其他知识点的关系

- **上游（依赖）**: [[SFT]]（阶段1）、[[Reward Model]]（阶段2）、[[PPO optimization]]（阶段3 工程实现）、[[PPO clipped objective]]（PPO 内核）、[[GAE]]、[[KL penalty与KL control]]、[[entropy bonus]]、[[MDP]]（LLM-RL 的 MDP 映射）。
- **下游（应用）**: 对齐后 LLM（InstructGPT/Llama-chat）、[[DPO]]/[[IPO]]/[[KTO]]（绕过 PPO 的替代）、[[reward hacking]]/[[KL explosion]]/[[policy collapse]]/[[mode collapse]]（PPO 失败模式）、RLAIF（用 AI 替人类标偏好）、[[GRPO]]（PPO 变体）、[[DAPO]]（GRPO+4 trick 的 long-CoT 特化版，开源复现 R1 风格 RL 的标杆）。
- **对比 / 易混**:
  - **RLHF vs PPO**：RLHF 是**方法范式**（三阶段 + RM-driven RL），PPO 是其**RL 引擎**之一。说"RLHF (PPO)"是强调用 PPO 实现，换 GRPO/RLAIF 仍是 RLHF。
  - **RLHF (PPO) vs [[DPO]]**：PPO 显式 rollout+RM+critic（重工程），DPO 闭式无 rollout（轻）。等价目标不同路径，详见 [[DPO]] §4。
  - **RLHF (PPO) vs [[PPO optimization]]**：本篇是方法总览（三阶段/谱系/动态），[[PPO optimization]] 是工程组装（四模型/rollout/GAE 逐行）。
  - **RLHF vs SFT**：SFT 用示范教服从（监督），RLHF 用 reward 教偏好（强化）；SFT 是 RLHF 阶段1。
  - **RLHF (PPO) vs RLAIF**：人类标偏好 vs AI 标偏好，RM 来源不同，PPO 引擎可共用。
  - **RLHF (PPO) vs [[GRPO]]**：PPO 有 critic，GRPO 去 critic 用组内相对 advantage，省显存。

## 7. 常见误区与易错点

1. 采样产生的动作概率、优化器使用的旧策略概率、参考模型概率可能来自不同版本。先核对 [[rollout train reference logprob一致性]]。
2. 训练参考惩罚和当前优化步的新旧 KL 各有用途。固定惩罚系数不构成硬性约束。
3. 在一次策略优化阶段通常固定打分器，若分阶段重训，要记录评分版本和校准结果。
4. 四个角色可以有不同大小或共享部分参数。不能按角色数直接推算总显存。

## 8. 延伸细节

### 8.1 InstructGPT 的历史定位

[InstructGPT](https://arxiv.org/abs/2203.02155) 展示了示范、偏好和在线强化学习的结合。其他模型是否使用相同方法，要逐一核对其公开训练报告。

### 8.2 RLHF (PPO) 的工程权衡（vs DPO 家族）

| 维度 | RLHF (PPO) | [[DPO]]/[[IPO]]/[[KTO]] |
|---|---|---|
| 工程 | 协调采样、打分、策略和价值更新 | 训练策略，使用固定偏好与参考概率 |
| 算力 | 包含在线生成与多角色前向 | 固定参考概率可预计算 |
| 灵活性 | 在线 RM 可持续标新数据 | 离线，固定偏好数据 |
| 探索 | 可直接评估新生成的回答 | 离线数据不直接反馈新回答的质量 |
| 稳定性 | 易 [[reward hacking]]/[[KL explosion]] | 较稳但易过拟合偏好 |
| 适用 | 在线对齐、持续优化、高要求场景 | 离线对齐、快速出模型、资源紧 |

现代实践：DPO 快速打底，PPO 在线精修；或 GRPO 在数学推理场景崛起（DeepSeekMath/R1）。PPO 不再是唯一选择，但仍是"显式 RL 对齐"的基线与参照。

### 8.3 PPO 的失败模式（第 17 节预告）

PPO 阶段最易出现的问题（详见各专篇）：
- [[reward hacking]]：钻 RM 漏洞拿高分但实际差；
- [[KL explosion]]：$\pi_\theta$ 漂离 ref，语言能力崩；
- [[policy collapse]]：actor 塌缩到少数 mode；
- [[mode collapse]]：多样性丧失；
- [[exposure bias]]：rollout 与 SFT 分布偏移。

### 8.4 RLHF 的变体与演进

- RLAIF：用 AI（如更强 LLM）替人类标偏好，降标注成本（Constitutional AI）；
- [[GRPO]]：PPO 去 critic，组内相对 advantage，省显存，数学推理效果好（DeepSeek）；
- 多轮 RLHF：SFT→RM→PPO→再用 PPO 产出数据回训 RM→再 PPO（迭代对齐）；
- 过程监督（PRM）：不只看最终答案 reward，还标中间步骤。

### 8.5 PPO 的开源实现现状

| 框架 | 特点 | 适用 |
|---|---|---|
| **verl** | 字节/开源，Ray 调度，训推分离，大模型友好 | 生产、大模型 |
| **TRL** | HuggingFace，集成 transformers，社区主流 | 研究、中等规模 |
| **DeepSpeed-Chat** | 微软，DeepSpeed 加速，3 阶段全流程 | DeepSpeed 用户 |
| **OpenRLHF** | 注重可读性与大模型支持 | 学习、大模型 |

PPO 阶段的工程门槛高（四模型协同 + rollout + GAE），是 RLHF 落地的核心瓶颈，verl 是当前主流选择。

---
相关: [[整体目录#6.4 监督微调与偏好对齐|对齐算法]]、[[SFT]]、[[Reward Model]]、[[PPO optimization]]、[[PPO clipped objective]]、[[GAE]]、[[KL penalty与KL control]]、[[entropy bonus]]、[[DPO]]、[[IPO]]、[[KTO]]、RLAIF、[[GRPO]]、[[reward hacking]]、[[KL explosion]]、[[policy collapse]]、[[mode collapse]]、[[exposure bias]]、[[MDP]]
