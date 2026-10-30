# Bloom-KT：基于 Bloom 六维认知需求的双分支知识追踪基线

本仓库保存当前固定开发基线 **Bloom Dual-Branch Middle V2**。  
Build ID：`BLOOM_DUALBRANCH_MIDDLE_V2_20261020`

这份 README 的目标不是只说明“怎么运行”，而是作为**项目交接文档**：新的对话、协作者或后续模型只要先阅读本 README，再阅读两份核心代码，即可理解当前模型的研究目标、结构、训练协议、关键变量、因果约束以及后续修改规则。

核心代码：

- `pykt/models/bloom_dualbranch_middle_v2.py`
- `examples/train_bloom_dualbranch_v2.py`

固定基线快照分支：

- `baseline/dualbranch-middle-v2`

---

## 1. 研究目标

本项目不是单纯给 KT 增加题目难度特征，而是尝试进行**细粒度学生认知能力建模**。

传统 Knowledge Tracing（KT）主要根据学生历史题目、知识点和作答序列预测下一题是否答对。当前研究希望进一步回答：

> 学生在不同认知层级上的动态能力状态是什么？这些能力状态是否能提供普通 KT 尚未捕获的增量信息？

题目侧使用 Revised Bloom Taxonomy 六个认知层级：

1. Remember
2. Understand
3. Apply
4. Analyze
5. Evaluate
6. Create

每道题由外部 LLM 画像得到六维认知需求向量，以及 semantic difficulty。

必须区分：

- **Bloom profile 表示题目需要哪些认知能力，是 item demand。**
- **它不是学生六维能力真值。**
- 学生能力由历史交互动态估计。
- 当前数据中没有六维学生能力 ground truth。

因此，本仓库当前模型是一种“题目认知需求 + 学生历史响应 → 动态能力状态 → 条件化 KT”的实验性建模方案。

---

## 2. 当前固定基线的总体结构

模型由两条相互独立的主路径组成：

```text
                     ┌──────────── KT Branch ────────────┐
题目 / 知识点 / 作答 ─┤ Historical-Attention KT Backbone ├──┐
                     └───────────────────────────────────┘  │
                                                          │
                                                          ├─> Final KT Prediction
                                                          │
                     ┌───────── Ability Branch ───────────┐ │
题目 Bloom 需求      │                                    │ │
历史作答 ────────────┤ Six-Lane Shared-Parameter GRU      ├─┘
                     │        ↓                           │
                     │ ability × support × demand         │
                     │        ↓                           │
                     │ ACA                                │
                     └────────────────────────────────────┘
```

核心思想不是让 Ability branch 读取 KT hidden，而是保留两条相对独立的信息路径：

- KT branch：正常学习题目 / 知识点 / 历史作答所形成的知识追踪表示；
- Ability branch：依据历史 Bloom demand 与历史作答维护六条动态能力状态；
- ACA：把六维能力匹配向量映射到 KT hidden space，并在 KT 最后一个历史注意力块之前进行中间融合。

当前基线**没有**全局共享学生能力状态，也没有 `KT hidden -> Ability` 捷径。

---

# 3. Stage A：纯 KT 主干

Stage A 是当前所有后续修改的**数值参考模型**。

代码类：

- `ReferenceKTModel`
- `QuestionHistoryBackbone`
- `HistoryBlock`
- `HistoricalAttention`

Stage A 完全不读取 Bloom profile。

输入主要包括：

- question id
- concept / knowledge component
- response history

默认结构：

```text
Question / Concept / Response Embedding
                ↓
        HistoryBlock 1
                ↓
        HistoryBlock 2
                ↓
        HistoryBlock 3
                ↓
        HistoryBlock 4
                ↓
        Prediction Head
                ↓
          P(correct)
```

默认超参数：

- `d_model = 64`
- `n_blocks = 4`
- `num_attn_heads = 8`
- `d_ff = 256`
- `dropout = 0.1`
- `history_focus_decay = 0.9`
- `kq_same = 1`

---

## 4. HistoryBlock 是什么

`HistoryBlock` 可以理解为一层 Transformer-like 历史交互建模模块。

每个 block 包含：

```text
Historical Attention
        ↓
Residual + LayerNorm
        ↓
Feed Forward Network
        ↓
Residual + LayerNorm
```

所以：

```text
1 HistoryBlock ≈ 1 个历史注意力层 / Transformer Block
```

而不是一个 attention head。

当前默认：

```text
4 HistoryBlocks
每个 HistoryBlock 内部 8 个 attention heads
```

---

## 5. Historical Attention

普通注意力计算仍然基于 Q/K/V：

```text
Q = X W_Q
K = X W_K
V = X W_V

score = Q K^T / sqrt(d)
```

当前 KT backbone 还保留了一项 historical-focus modulation：

```text
score = score × (1 + history_focus)
```

其中 `history_focus` 根据历史题目是否具有相同 concept，以及时间距离进行调节。

之后使用严格过去（strict-past）mask：

```text
预测位置 t 时只能读取 i < t
```

所以当前 response 和未来 response 不允许泄漏到当前位置预测中。

---

# 6. Stage B：六维 Bloom 动态能力分支

代码类：

- `BloomProfile`
- `SixLaneAbilityTracker`
- `AbilityOnlyModel`

六条能力轨迹分别对应：

```text
Remember
Understand
Apply
Analyze
Evaluate
Create
```

关键设计：

> 六维状态彼此独立，但六条轨迹共享同一个 GRU 参数。

即：

```text
Remember state   ─┐
Understand state ─┤
Apply state      ─┤
Analyze state    ─┤──> shared GRU parameters
Evaluate state   ─┤
Create state     ─┘
```

这不是一个 shared/global ability state。

六维只是在更新器参数上共享，以减少参数量和维度间实现差异；每一个 Bloom level 仍维护自己的状态轨迹。

---

## 7. Bloom profile 的语义

`question_bloom6_profile.pt` 中要求包含六维 Bloom demand：

```text
remember
understand
apply
analyze
evaluate
create
```

以及 semantic difficulty。

代码会把 0–100 的 profile 自动归一化到 0–1。

对于当前题 q_t：

```text
b_t = [b_R, b_U, b_A, b_An, b_E, b_C]
```

表示当前题对六种认知层级的需求程度。

再次强调：

```text
b_t = 题目需求
不是学生能力
```

---

## 8. Ability branch 的逐题更新逻辑

能力建模在数学语义上是**逐交互更新**的，不是“学生把所有题做完以后再统一生成一个能力”。

预测第 t 个位置时：

```text
历史 1 ... t-1
      ↓
当前六维 ability_t
      ↓
与当前题 Bloom demand_t 匹配
      ↓
进入 ACA
```

当前第 t 题的真实 response 只能用于更新未来能力状态：

```text
ability_t -> predict r_t -> observe r_t -> ability_(t+1)
```

代码通过 `count_before` / `pre_index` / `pre` 等逻辑显式读取**当前事件之前**的 GRU state，因此：

- `ability_t` 不依赖 `r_t`
- 不依赖未来 response
- 满足严格因果约束

训练实现虽然一次处理整个 `[B,T,...]` 张量，但每一个时间位置都有自己的 pre-response ability state。

---

## 9. 六维 GRU 的输入

对于 Bloom level l，在题目 t 上构造四维输入：

```text
[
  demand,
  demand × semantic_difficulty,
  demand × response,
  demand × (1-response)
]
```

即代码中的：

```python
x = [
    b,
    b * diff,
    b * r,
    b * (1-r)
]
```

如果某一道题在某个 Bloom level 上：

```text
demand = 0
```

该 level 在这一题不发生能力状态更新。

---

# 10. Ability readout

GRU hidden state 并不直接作为最终六维能力。

每个 Bloom level 都有自己的 readout weight：

```text
level_weight[l]
```

能力值：

```text
ability_t,l = tanh(state_t,l · level_weight_l)
```

因此最终得到：

```text
ability_t ∈ R^6
```

对应六种动态 Bloom ability proxy。

这里应使用“动态能力状态 / ability proxy”描述，不应声称它们是已被真实六维标签监督的绝对能力值。

---

# 11. Exposure Support

模型额外维护每个 Bloom level 的历史 exposure：

```text
exposure_t,l
```

并计算：

```text
support_t,l = 1 - exp(- exposure_t,l / tau)
```

默认：

```text
support_tau = 16
```

含义：

- 某一 Bloom level 历史证据很少时，support 较低；
- 历史累计 exposure 增加后，support 上升。

注意：

> 当前 support 是启发式 history support，不是统计意义上的置信区间或 calibrated posterior certainty。

---

# 12. 当前能力匹配向量

Stage C 真正进入 ACA 的不是 raw ability，也不是 semantic difficulty，而是：

```text
matched_t,l
    = ability_t,l
    × support_t,l
    × demand_t,l
```

六维写成：

```text
matched_t ∈ R^6
```

这样做的语义是：

> 当前学生在某个 Bloom level 上的能力，只有在当前题确实需要该 level、并且历史上对该 level 已有一定支持时，才形成较强条件信号。

---

# 13. Stage B 的独立监督

Stage B 需要能够独立训练，所以定义了 ability-only prediction head：

```text
ability_logit
  = global_bias
  + difficulty_head(semantic_difficulty)
  + sum(matched)
```

然后使用普通 BCE 训练 Stage B。

必须注意：

> 数据中不存在六维 ability ground truth，因此 Stage B 的 BCE 监督只是 response-level supervision，并不能证明六个坐标已经具有严格的心理测量学意义。

这是当前基线必须保留的理论限制。

---

# 14. ACA：Ability Condition Adapter

代码类：

- `AbilityConditionAdapter`

ACA 不是一种独立于 MLP 的新神经网络技术。

它本质上是一个**以两层 MLP 实现的表示适配器**，负责：

1. 维度对齐；
2. Ability space → KT hidden space 的表示映射；
3. 保持 Ability branch 与 KT branch 的模块边界。

结构：

```text
matched: 6D
   ↓
Linear(6, 64, bias=False)
   ↓
tanh
   ↓
Linear(64, d_model, bias=False)
   ↓
× fusion_scale
```

默认：

```text
fusion_scale = 0.5
d_model = 64
```

所以通常为：

```text
6 -> 64 -> 64
```

两层 Linear 都没有 bias，因此具有 zero-preserving 性质：

```text
matched = 0
=> ACA(matched) = 0
```

没有能力条件时，ACA 不会凭空制造一个偏置去扰动 KT。

---

# 15. ACA 融入 KT 的位置

这是理解当前模型最重要的地方之一。

默认 4 个 HistoryBlocks：

```text
KT Input
   ↓
HistoryBlock 1
   ↓
HistoryBlock 2
   ↓
HistoryBlock 3
   ↓
h_t^KT
   ↓
+ ACA(matched_t)
   ↓
conditioned hidden
   ↓
HistoryBlock 4
   ↓
Prediction Head
```

即：

```text
Block1 -> Block2 -> Block3 -> ACA middle fusion -> Block4 -> Prediction
```

ACA 不是在最终概率之后做后处理，也不是直接修改 Softmax attention 公式。

它先修改最后一个 HistoryBlock 的输入 hidden representation：

```text
h_tilde_t = h_t^KT + ACA(matched_t)
```

然后最后一个 HistoryBlock 再基于能力条件化后的表示进行历史注意力建模。

因此，能力信息是**间接影响后续 Q/K 表示与注意力关系**，而不是把一个手工权重直接塞入 attention score。

---

# 16. Stage A / B / C 三阶段训练协议

训练入口：

```text
examples/train_bloom_dualbranch_v2.py
```

训练顺序固定为：

## Stage A

训练纯 KT：

```text
KT backbone -> prediction
```

Bloom profile 不参与。

---

## Stage B

重新设定随机种子，独立训练六维 Ability branch：

```text
Bloom demand + historical response
        ↓
Six-Lane GRU
        ↓
ability / support / matched
        ↓
ability-only BCE
```

Stage B 不读取 Stage A 的 hidden state。

---

## Stage C

加载 Stage A 与 Stage B 的最佳 validation checkpoint：

```text
Stage A backbone -> freeze
Stage B ability  -> freeze
ACA              -> train
```

所以 Stage C 不是再次训练整个 KT。

Stage C 的前向路径虽然是：

```text
KT Block1-3
   ↓
ACA fusion
   ↓
KT Block4
   ↓
Prediction
```

但正式基线协议中：

- KT backbone 冻结；
- Ability tracker 冻结；
- 只有 ACA 更新参数。

---

# 17. Validation / TEST 协议

这是当前项目不可随意修改的实验规则之一。

默认：

- fold = 0
- seed = 42
- VALID 用于 checkpoint selection
- test_window 只在 A / B / C 全部完成 validation selection 后评估
- 正式主指标看 test_window AUC

代码明确规定：

> smoke 模式不读取正式 TEST 结果。

正式 `test_window`：

```text
scored N = 1,099,197
```

---

# 18. 默认训练参数

当前训练脚本默认：

```text
dataset_name        = xes3g5m_peiyou
fold                = 0
seed                = 42

batch               = 64
eval_batch          = 256

max_epochs          = 100
patience            = 10
min_delta           = 0.001

lr_kt               = 0.002
lr_ability          = 0.001
lr_aca              = 0.001

ability_hidden_size = 8
support_tau         = 16
fusion_scale        = 0.5

n_blocks            = 4
d_model             = 64
d_ff                = 256
num_attn_heads      = 8
dropout             = 0.1

history_focus_decay = 0.9
kq_same             = 1
```

---

# 19. XES3G5M 当前实验背景

主数据集：

```text
XES3G5M
question-level fixed-window pyKT protocol
questions ≈ 7,652
students ≈ 18,066
interactions ≈ 5.55M
maxlen = 200
fold = 0
seed = 42
test_window N = 1,099,197
```

仓库中的训练脚本依赖外部项目环境，并不是一个完全独立的数据仓库。

至少需要：

```text
configs/data_config.json
pykt/datasets/que_data_loader.py
processed_data/xes3g5m_peiyou/...
question_bloom6_profile.pt
train_valid_sequences_quelevel.csv
test_window_sequences_quelevel.csv
```

因此，如果新环境只 clone 本仓库但没有对应 pyKT 数据和配置，训练脚本无法直接运行。

本仓库的主要职责是保存：

> 固定模型定义、训练协议和后续架构版本管理。

---

# 20. 当前固定基线结果

在正式 XES3G5M test_window 上，当前固定基线历史结果为：

```text
Stage A — Pure KT
AUC = 0.828963867

Stage B — Ability Only
AUC = 0.730060784

Stage C — KT + Ability via ACA
AUC = 0.828812364

Delta C - A
AUC = -0.000151503
```

因此：

> 当前双分支基线已经跑通，但 Stage C 没有证明 Bloom Ability branch 可以稳定提升强 KT。

这组结果是后续模型修改的固定参考，不应把 Stage C 描述为已经有效的改进模型。

---

# 21. 当前基线已经明确排除的结构

以下内容属于后续历史实验，不属于当前固定 baseline：

- shared/global proficiency
- shared ability state
- theta_t
- difficulty-adjusted evidence e_t
- Bloom residual ability
- Global Proficiency + Six Residuals
- Joint training from Stage A
- trainable Block4 adaptation
- concat fusion experiment
- B1/B2 nuisance-state model
- QERM
- GCN
- KT hidden -> Ability shortcut
- learned fusion gate

新的对话如果讨论当前 baseline，不应自动把这些模块加回来。

---

# 22. 当前模型最重要的研究问题

后续修改不应该只围绕“再换一个融合器”。

当前双分支模型已经暴露出一个核心问题：

```text
KT Branch      : history -> correctness
Ability Branch : history + Bloom -> correctness
```

两条 branch 最终都受到 response prediction 的强监督，因此 Ability branch 有可能学习成：

> 另一个较弱的 correctness / KT predictor

而不是提供真正独立的 Bloom-specific student information。

因此后续研究重点应包括：

1. Bloom 六维 item demand 是否真的支持可识别的学生维度差异；
2. 两个 branch 是否学到了重复信息；
3. Ability branch 是否需要与 KT branch 不同的信息源或不同监督目标；
4. 两条 branch 应该在什么时候交互；
5. ACA middle fusion 是否过晚；
6. 如何验证六维状态真的对应不同认知维度，而不是六个普通 latent variables；
7. predictive utility 与 measurement validity 必须分开评价。

---

# 23. 代码管理规则

本仓库采用固定基线工作流。

固定基线：

```text
baseline/dualbranch-middle-v2
```

所有重大模型修改都应该从固定 baseline 开新分支，例如：

```text
exp/attention-interaction-v1
exp/ability-supervision-v1
exp/cross-branch-fusion-v1
```

规则：

- 修改有效：保留分支，记录改动、理论动机、TEST 结果和诊断结果；
- 修改无效：停止该分支，不继续在失败框架上叠加新模块；
- 下一次实验重新从固定 baseline 开分支；
- 不静默修改 baseline；
- 不因为结果不好而改变 test protocol；
- 不通过削弱 Stage A KT 来制造 Ability branch 的“提升”。

---

# 24. 新对话 / 新协作者的阅读顺序

如果要在一个新的 ChatGPT 对话中继续本项目，建议按下面顺序提供仓库：

### 第一步：先读本 README

理解研究目标、A/B/C 结构、因果规则和实验约束。

### 第二步：读模型文件

```text
pykt/models/bloom_dualbranch_middle_v2.py
```

重点类：

```text
HistoricalAttention
HistoryBlock
QuestionHistoryBackbone
BloomProfile
SixLaneAbilityTracker
AbilityConditionAdapter
DualBranchMiddleFusionKT
```

### 第三步：读训练文件

```text
examples/train_bloom_dualbranch_v2.py
```

确认：

- A/B/C 的训练顺序；
- 哪些参数冻结；
- VALID 如何选 checkpoint；
- TEST 什么时候执行；
- 输出目录和日志内容。

### 第四步：再讨论新结构

在修改模型以前，先明确：

```text
要解决什么具体问题？
为什么当前 baseline 解决不了？
新模块改变的是信息源、状态更新、监督、交互还是融合？
如何证明提升来自预期机制？
```

不要在不了解 baseline 的情况下直接继续堆模块。

---

# 25. 一句话总结当前模型

当前固定模型可以概括为：

> **一条强历史注意力 KT 主线 + 一条独立的六维 Bloom 动态能力 GRU 支线；能力状态经 demand 与历史 support 条件化后，通过零保持 ACA 映射到 KT hidden space，并在最后一个历史注意力 Block 之前进行中间融合。**

当前研究尚未证明该 Ability branch 能稳定提升强 KT，因此本仓库的价值是提供一个**结构清晰、可复现、便于归因和继续重构的固定双分支基线**。
