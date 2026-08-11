# MuRAC：面向大语言模型推理的边际收益与风险感知动态计算分配

## 0. Codex 最高优先级任务

请实现一个完整、可复现、可扩展的研究代码库，用于验证以下研究假设：

> 在大语言模型逐步生成推理链的过程中，当前隐藏状态不仅可以预测“当前答案是否已经足够可靠”，还可以预测继续投入不同规模计算预算后带来的边际收益，以及继续推理导致正确答案翻转为错误答案的风险。基于这些预测，可以学习一个序列化控制器，在准确率、推理成本和负向翻转风险之间实现更优权衡。

项目暂定名称：

```text
MuRAC
Marginal-Utility and Risk-Aware Sequential Compute Allocation
for Large Language Model Reasoning
```

目标期刊：

```text
Neurocomputing
```

禁止擅自将项目改成：

- 普通早停规则；
- 单纯置信度阈值；
- Prompt Engineering；
- 多 Agent 框架；
- RAG 框架；
- 单纯比较不同推理长度；
- 只预测题目难度的分类器；
- 只预测当前答案正确性的线性探针。

论文核心必须是一个经过训练的序列化神经控制器。

---

## 1. 研究定位

### 1.1 核心问题

固定推理预算存在两个问题：

1. 简单问题产生大量无效推理 Token；
2. 已经得到正确答案后，继续推理可能导致模型质疑、修改并破坏正确答案。

MuRAC 需要在推理过程中多次检查当前状态，并动态选择：

```text
STOP
CONTINUE_SHORT
CONTINUE_LONG
```

其中：

- `STOP`：停止思考并输出最终答案；
- `CONTINUE_SHORT`：继续到下一个推理预算检查点；
- `CONTINUE_LONG`：跳到下下个推理预算检查点。

第一版禁止加入：

```text
VERIFY
RETRIEVE
RESTART
TOOL_CALL
MULTI_AGENT
```

这些动作会增加不必要的系统复杂度，削弱论文主线。只有三动作版本完成全部实验后，才允许把验证动作作为扩展实验。

---

## 2. 论文题目

暂定英文题目：

```text
MuRAC: Marginal-Utility and Risk-Aware Sequential Compute
Allocation for Large Language Model Reasoning
```

备选题目：

```text
Learning When More Reasoning Helps:
Risk-Aware Sequential Compute Allocation for Large Language Models
```

禁止在题目或摘要中宣称：

```text
the first adaptive reasoning framework
the first test-time compute allocation method
the first early-exit method for reasoning models
```

可以主张的创新范围是：

1. sequential checkpoint-level compute allocation；
2. multi-horizon marginal utility prediction；
3. explicit negative-flip risk modeling；
4. joint accuracy–cost–damage decision objective；
5. hidden-state temporal controller。

---

## 3. 研究问题

实现代码和实验时围绕以下研究问题组织。

### RQ1：计算效率

在准确率相当的条件下，MuRAC 能否减少平均推理 Token 和端到端延迟？

### RQ2：负向翻转

MuRAC 能否减少：

```text
correct at checkpoint t
→ incorrect after additional reasoning
```

即正确答案被后续推理破坏的情况？

### RQ3：边际收益预测

控制器能否准确预测继续进行短推理或长推理分别会带来：

- 正收益；
- 无收益；
- 负收益？

### RQ4：序列建模

利用多个检查点历史状态的序列控制器，是否优于：

- 只看题目输入；
- 只看当前检查点；
- 只使用标量置信特征；
- 只使用最后一层隐藏状态？

### RQ5：泛化

该方法能否在不同任务、不同推理模型上保持相同方向的收益？

---

## 4. 整体系统

实现以下推理流程：

```text
Question
   │
   ▼
Frozen reasoning LLM
   │
   ├── checkpoint b1
   │      │
   │      ▼
   │   MuRAC controller
   │      ├── STOP
   │      ├── CONTINUE_SHORT
   │      └── CONTINUE_LONG
   │
   ├── checkpoint b2
   │      │
   │      ▼
   │   MuRAC controller
   │
   └── final answer
```

默认预算检查点：

```python
CHECKPOINTS = [128, 256, 512, 1024, 2048, 4096]
```

所有数值表示新生成的推理 Token 数量，不包括输入 Prompt。

在检查点 `b_j`：

```text
STOP           → 在 b_j 停止
CONTINUE_SHORT → 继续到 b_(j+1)
CONTINUE_LONG  → 继续到 b_(j+2)
```

如果不存在 `b_(j+2)`，屏蔽 `CONTINUE_LONG`。

在最后一个检查点，只允许 `STOP`。

检查点必须通过配置文件修改，禁止硬编码在模型代码中。

---

## 5. 数据生成与反事实标签

### 5.1 完整推理轨迹

对每个训练问题生成多条最大长度推理轨迹：

```text
question x
trajectory seed 0
trajectory seed 1
trajectory seed 2
```

默认：

```yaml
num_trajectories_per_item: 3
max_reasoning_tokens: 4096
```

必须保存：

- 原始问题；
- 标准答案；
- 完整生成 Token；
- reasoning 部分；
- final answer 部分；
- 每个 Token 的 ID；
- 随机种子；
- 生成配置；
- 模型版本；
- 数据集版本；
- Prompt 哈希；
- 代码 Commit 哈希。

### 5.2 检查点强制作答

对于每条完整轨迹，在每个检查点截取推理前缀：

```text
r_≤128
r_≤256
r_≤512
r_≤1024
r_≤2048
r_≤4096
```

对每个前缀执行一次强制作答：

```text
reasoning prefix
+ close-thinking suffix
+ final-answer instruction
```

强制作答只用于：

- 构建训练标签；
- 离线分析；
- 计算 oracle。

控制器在线推理过程中不得在每个检查点都额外生成试探答案，否则会引入较大隐藏计算成本。

在线阶段只有控制器决定 `STOP` 后，才生成一次最终答案。

### 5.3 检查点标签

令：

```text
y_j = 在检查点 b_j 强制作答是否正确
```

则短继续结果为：

```text
y_short = y_(j+1)
```

长继续结果为：

```text
y_long = y_(j+2)
```

负向翻转标签：

```python
damage_short = int(y_j == 1 and y_short == 0)
damage_long = int(y_j == 1 and y_long == 0)
```

正向翻转标签：

```python
repair_short = int(y_j == 0 and y_short == 1)
repair_long = int(y_j == 0 and y_long == 1)
```

这些标签必须直接由冻结的标准答案评分器产生，禁止由 LLM Judge 作为主要评分器。

---

## 6. Oracle 决策

对每个状态构建三个动作的效用。

### 6.1 STOP 效用

\[
U_{\mathrm{stop}}=y_j
\]

### 6.2 SHORT 效用

\[
U_{\mathrm{short}}
=
y_{j+1}
-
\lambda_c
\frac{b_{j+1}-b_j}{b_{\max}}
-
\lambda_d
\mathbf{1}[y_j=1\land y_{j+1}=0]
\]

### 6.3 LONG 效用

\[
U_{\mathrm{long}}
=
y_{j+2}
-
\lambda_c
\frac{b_{j+2}-b_j}{b_{\max}}
-
\lambda_d
\mathbf{1}[y_j=1\land y_{j+2}=0]
\]

Oracle 动作为：

\[
a_j^*=\arg\max_a U_a
\]

平局处理顺序：

```text
STOP > CONTINUE_SHORT > CONTINUE_LONG
```

即效用相同时选择成本最低的动作。

默认扫描：

```yaml
lambda_cost:
  - 0.00
  - 0.02
  - 0.05
  - 0.10
  - 0.20
  - 0.40

lambda_damage:
  - 0.0
  - 0.5
  - 1.0
  - 2.0
```

只允许在验证集上选择超参数。

测试集结果生成前必须冻结：

- 检查点；
- `lambda_cost`；
- `lambda_damage`；
- 控制器阈值；
- 模型检查点；
- 所有预处理规则。

---

## 7. 控制器输入特征

### 7.1 隐藏状态特征

对冻结 LLM 选择以下相对层：

```text
25% depth
50% depth
75% depth
100% depth
```

例如 32 层模型使用：

```python
[7, 15, 23, 31]
```

不得依赖绝对层号，必须根据模型层数动态计算。

每个选择层提取：

1. 当前最后一个 Token 隐藏状态；
2. 最近 32 个推理 Token 隐藏状态均值；
3. 最近 32 个推理 Token 隐藏状态标准差。

对于每层：

\[
z_l =
[
h_l^{last};
\operatorname{mean}(h_l);
\operatorname{std}(h_l)
]
\]

每层首先通过独立线性投影：

```python
Linear(hidden_size * 3, controller_dim)
LayerNorm
GELU
Dropout
```

之后使用可学习层注意力融合：

```text
projected layer features
→ layer attention
→ checkpoint representation
```

### 7.2 动态标量特征

至少实现：

```text
normalized reasoning length
next-token entropy
top-1 / top-2 probability margin
mean entropy over last 16 tokens
entropy variance over last 16 tokens
hidden-state cosine drift from previous checkpoint
hidden-state L2 drift from previous checkpoint
repeated 3-gram ratio
repeated 4-gram ratio
newline frequency
transition-word frequency
current checkpoint index
remaining token budget
```

不要依赖模型显式输出“我有多大把握”。

主方法不使用由 LLM 自报的置信度。

### 7.3 序列历史

每个检查点表示输入一个 GRU：

```python
GRU(
    input_size=checkpoint_feature_dim,
    hidden_size=256,
    num_layers=2,
    dropout=0.1,
    batch_first=True,
)
```

GRU 对截至当前检查点的状态序列编码：

\[
g_j=\operatorname{GRU}(z_1,\ldots,z_j)
\]

必须实现无 GRU 消融：

```text
current checkpoint only
```

---

## 8. 多任务预测头

控制器至少包含以下预测头。

### 8.1 当前正确率头

```text
p_now = P(y_j = 1)
```

### 8.2 短推理正确率头

```text
p_short = P(y_(j+1) = 1)
```

### 8.3 长推理正确率头

```text
p_long = P(y_(j+2) = 1)
```

边际收益：

```python
gain_short = p_short - p_now
gain_long = p_long - p_now
```

### 8.4 损害风险头

```text
p_damage_short
p_damage_long
```

分别预测：

```text
P(y_j=1 and y_(j+1)=0)
P(y_j=1 and y_(j+2)=0)
```

### 8.5 动作头

```text
STOP
CONTINUE_SHORT
CONTINUE_LONG
```

动作头用于直接模仿 oracle 策略。

---

## 9. 训练目标

总损失：

\[
\mathcal{L}
=
\mathcal{L}_{policy}
+
\alpha\mathcal{L}_{correctness}
+
\beta\mathcal{L}_{damage}
+
\gamma\mathcal{L}_{ranking}
+
\delta\mathcal{L}_{calibration}
\]

### 9.1 Policy loss

```python
cross_entropy(policy_logits, oracle_action)
```

需要根据动作类别频率添加：

- class weights，或
- balanced sampler。

### 9.2 Correctness loss

对 `p_now`、`p_short`、`p_long` 使用 BCE。

不存在长动作的位置必须使用 mask，不得把缺失标签当作 0。

### 9.3 Damage loss

对两个 damage head 使用加权 BCE 或 focal loss。

由于负向翻转可能是稀有事件，必须记录：

- 正负样本数量；
- 类别比例；
- 是否发生类别塌缩。

### 9.4 Ranking loss

要求真实效用更高的动作预测分数更高。

可以实现：

```python
margin_ranking_loss
```

对所有有效动作对计算。

### 9.5 Calibration loss

第一版使用 Brier loss：

\[
\mathcal{L}_{Brier}=(p-y)^2
\]

验证阶段额外进行 temperature scaling。

禁止在测试集上拟合校准参数。

默认损失权重：

```yaml
alpha_correctness: 1.0
beta_damage: 1.0
gamma_ranking: 0.2
delta_calibration: 0.1
```

所有损失权重必须可配置。

---

## 10. 在线动作选择

在线阶段不要只使用动作分类头。

使用各预测头计算风险调整后的预期效用。

### STOP

\[
\hat U_{\mathrm{stop}}=p_{\mathrm{now}}
\]

### SHORT

\[
\hat U_{\mathrm{short}}
=
p_{\mathrm{short}}
-
\lambda_c C_{\mathrm{short}}
-
\lambda_d p_{\mathrm{damage,short}}
\]

### LONG

\[
\hat U_{\mathrm{long}}
=
p_{\mathrm{long}}
-
\lambda_c C_{\mathrm{long}}
-
\lambda_d p_{\mathrm{damage,long}}
\]

最终动作：

\[
\hat a=\arg\max_a\hat U_a
\]

实现两种策略，作为消融：

```text
direct_policy_head
utility_head_policy
```

主方法采用：

```text
utility_head_policy
```

---

## 11. 模型和数据集

### 11.1 开发模型

第一阶段：

```text
Qwen/Qwen3-8B
```

启用 thinking mode。

第二阶段增加：

```text
deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
```

第三模型可选：

```text
Qwen/Qwen3-14B
```

不得只在一个模型上形成最终论文。

主论文最低要求：

```text
2 个推理模型
```

### 11.2 控制器训练数据

优先使用：

```text
GSM8K train
MATH train
```

划分：

```text
train: 80%
validation: 10%
internal test: 10%
```

划分必须基于稳定的 item ID 完成，并生成 manifest。

### 11.3 最终测试数据

至少包括：

```text
MATH-500
AIME 2024
AIME 2025
GPQA-Diamond
```

其中：

- MATH-500：主要数学评测；
- AIME：高难度数学泛化；
- GPQA-Diamond：跨领域科学推理泛化。

不得使用最终测试集：

- 训练控制器；
- 选择特征；
- 调整损失权重；
- 选择检查点；
- 选择成本权重；
- 选择停止阈值。

### 11.4 可选扩展

核心实验完成后才允许增加：

```text
HumanEval+
LiveCodeBench
```

代码任务不得替代数学与科学推理主实验。

---

## 12. 答案评分

### 12.1 数学任务

实现独立的数学答案标准化模块：

- 去除 LaTeX 包装；
- 提取 `\boxed{}`；
- 标准化分数；
- 标准化百分比；
- 标准化小数；
- SymPy 符号等价；
- 多答案集合比较。

必须建立至少 100 条答案解析单元测试。

### 12.2 AIME

最终答案必须标准化为：

```text
000–999 整数
```

### 12.3 GPQA

只接受：

```text
A
B
C
D
```

必须防止从推理文本中误提取中间选项。

### 12.4 禁止项

主结果不得依赖：

- GPT Judge；
- Claude Judge；
- 同一个生成模型自评；
- 模糊字符串包含关系。

LLM Judge 只能用于辅助错误类型分析。

---

## 13. 基线

### 13.1 固定预算基线

```text
Fixed-128
Fixed-256
Fixed-512
Fixed-1024
Fixed-2048
Fixed-4096
```

### 13.2 简单动态基线

```text
Input-length heuristic
Entropy threshold
Top1–Top2 margin threshold
Hidden-state correctness probe
Answer convergence heuristic
Random budget allocation
```

### 13.3 强基线

至少实现：

#### Input-only allocator

只使用问题输入特征预测最终预算。

用于比较：

```text
input-level allocation
vs.
sequential checkpoint-level allocation
```

#### Current-correctness early exit

训练一个隐藏状态分类器，只预测：

```text
current answer is correct / incorrect
```

达到阈值就停止。

用于证明：

```text
预测当前正确性
≠
预测继续推理的边际收益和损害
```

#### Terminator-style early exit

训练停止位置分类器，预测当前是否达到合适退出点。

#### Semantic-convergence baseline

根据相邻推理片段的语义重复度决定是否退出。

#### Oracle

报告：

```text
Oracle input-level allocator
Oracle sequential allocator
```

Oracle 不能与真实方法混入主排名，必须标注为上界。

---

## 14. 评价指标

### 14.1 任务性能

```text
Accuracy
Exact Match
Pass@1，仅代码扩展使用
```

### 14.2 计算成本

```text
Mean reasoning tokens
Median reasoning tokens
P90 reasoning tokens
End-to-end latency
Controller overhead
Total generated tokens
```

必须把以下成本计入：

- 最终答案生成；
- 在线控制器；
- 任何在线探测；
- 额外模型调用。

离线训练和数据生成成本单独报告。

### 14.3 翻转指标

定义：

```text
positive flip: incorrect → correct
negative flip: correct → incorrect
```

报告：

\[
\mathrm{NegativeFlipRate}
=
\frac{N_{\mathrm{correct}\rightarrow\mathrm{wrong}}}
{N_{\mathrm{correct\ at\ earlier\ checkpoint}}}
\]

\[
\mathrm{PositiveFlipRate}
=
\frac{N_{\mathrm{wrong}\rightarrow\mathrm{correct}}}
{N_{\mathrm{wrong\ at\ earlier\ checkpoint}}}
\]

以及：

```text
prevented negative flips
captured positive flips
missed positive flips
premature-stop errors
unnecessary-continuation rate
```

### 14.4 Pareto 指标

主结果必须展示：

```text
Accuracy–Token frontier
Accuracy–Latency frontier
Damage–Token frontier
```

计算 Pareto 曲线面积：

```text
AUC-Accuracy-Token
```

不得只报告单个自行选择的成本权重。

### 14.5 控制器性能

```text
Action macro-F1
Action balanced accuracy
Current correctness AUROC
Future correctness AUROC
Damage AUROC
Damage AUPRC
Brier score
ECE
```

Damage 类别不均衡时，AUPRC 优先于 Accuracy。

---

## 15. 统计分析

对每个模型—数据集组合执行：

### 准确率

```text
paired bootstrap 10,000 次
McNemar test
```

### Token 与延迟

```text
paired bootstrap confidence interval
Wilcoxon signed-rank test
```

### 多重比较

```text
Holm correction
```

报告：

```text
mean difference
95% confidence interval
adjusted p-value
effect size
```

禁止只报告“提升了 X%”而没有不确定性区间。

---

## 16. 消融实验

至少完成以下消融：

```text
A0 Full MuRAC
A1 No damage head
A2 No marginal-utility heads
A3 No GRU history
A4 Last layer only
A5 Scalar features only
A6 Hidden states only
A7 No ranking loss
A8 No calibration loss
A9 Direct policy head only
A10 Binary STOP/CONTINUE actions
A11 Input-only controller
A12 Current-correctness probe
```

重点验证：

1. damage head 是否真正减少负向翻转；
2. multi-horizon 是否优于二元早停；
3. 序列历史是否优于单检查点；
4. 隐藏状态是否提供标量特征之外的信息；
5. 风险惩罚是否以合理代价保护正确答案。

---

## 17. 数据与结果结构

### 17.1 原始轨迹

使用 JSONL 或 Parquet：

```json
{
  "run_id": "string",
  "dataset": "string",
  "split": "string",
  "item_id": "string",
  "model_id": "string",
  "model_revision": "string",
  "seed": 0,
  "prompt_hash": "sha256",
  "prompt_text": "string",
  "gold_answer": "string",
  "generated_token_ids": [],
  "reasoning_text": "string",
  "final_answer_text": "string",
  "generation_config": {},
  "code_commit": "string"
}
```

### 17.2 检查点记录

```json
{
  "run_id": "string",
  "checkpoint_index": 0,
  "token_budget": 128,
  "prefix_hash": "sha256",
  "stop_answer": "string",
  "stop_correct": true,
  "short_correct": true,
  "long_correct": false,
  "damage_short": false,
  "damage_long": true,
  "repair_short": false,
  "repair_long": false,
  "scalar_features": {},
  "feature_file": "path/to/safetensors"
}
```

隐藏状态使用：

```text
safetensors
```

元数据使用：

```text
Parquet
```

禁止将大型 Tensor 直接存进 JSON。

---

## 18. 仓库结构

创建以下结构：

```text
murac/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── Makefile
├── .gitignore
├── .pre-commit-config.yaml
│
├── configs/
│   ├── model/
│   │   ├── qwen3_8b.yaml
│   │   └── deepseek_r1_qwen_7b.yaml
│   ├── data/
│   │   ├── gsm8k.yaml
│   │   ├── math_train.yaml
│   │   ├── math500.yaml
│   │   ├── aime2024.yaml
│   │   ├── aime2025.yaml
│   │   └── gpqa_diamond.yaml
│   ├── controller/
│   │   ├── murac_gru.yaml
│   │   ├── no_history.yaml
│   │   └── scalar_only.yaml
│   └── experiment/
│       ├── smoke.yaml
│       ├── pilot.yaml
│       └── full.yaml
│
├── src/murac/
│   ├── __init__.py
│   ├── cli.py
│   ├── schemas.py
│   ├── hashing.py
│   ├── reproducibility.py
│   │
│   ├── data/
│   │   ├── loaders.py
│   │   ├── splits.py
│   │   ├── manifests.py
│   │   └── contamination.py
│   │
│   ├── generation/
│   │   ├── chat_templates.py
│   │   ├── chunked_generator.py
│   │   ├── sampling.py
│   │   ├── checkpoints.py
│   │   ├── forced_answer.py
│   │   └── resume.py
│   │
│   ├── features/
│   │   ├── hidden_states.py
│   │   ├── layer_pooling.py
│   │   ├── entropy.py
│   │   ├── drift.py
│   │   ├── repetition.py
│   │   └── feature_store.py
│   │
│   ├── labels/
│   │   ├── correctness.py
│   │   ├── flips.py
│   │   ├── utilities.py
│   │   └── oracle.py
│   │
│   ├── models/
│   │   ├── layer_encoder.py
│   │   ├── temporal_encoder.py
│   │   ├── heads.py
│   │   ├── murac.py
│   │   └── baselines.py
│   │
│   ├── training/
│   │   ├── datasets.py
│   │   ├── losses.py
│   │   ├── trainer.py
│   │   ├── calibration.py
│   │   └── checkpoints.py
│   │
│   ├── inference/
│   │   ├── policy.py
│   │   ├── controlled_generation.py
│   │   └── accounting.py
│   │
│   ├── evaluation/
│   │   ├── answer_extractors.py
│   │   ├── math_equivalence.py
│   │   ├── metrics.py
│   │   ├── bootstrap.py
│   │   ├── significance.py
│   │   └── pareto.py
│   │
│   └── plotting/
│       ├── frontiers.py
│       ├── flips.py
│       ├── calibration.py
│       └── action_distribution.py
│
├── scripts/
│   ├── prepare_data.sh
│   ├── collect_trajectories.sh
│   ├── build_checkpoint_data.sh
│   ├── train_controller.sh
│   ├── evaluate_all.sh
│   └── reproduce_paper.sh
│
├── tests/
│   ├── test_answer_extraction.py
│   ├── test_math_equivalence.py
│   ├── test_checkpoint_slicing.py
│   ├── test_flip_labels.py
│   ├── test_oracle_policy.py
│   ├── test_budget_accounting.py
│   ├── test_no_test_leakage.py
│   ├── test_resume.py
│   └── test_smoke_pipeline.py
│
├── artifacts/
│   ├── tables/
│   ├── figures/
│   └── reports/
│
└── docs/
    ├── METHOD.md
    ├── DATA.md
    ├── REPRODUCIBILITY.md
    └── EXPERIMENT_REGISTRY.md
```

---

## 19. CLI 接口

实现统一 CLI：

```bash
python -m murac.cli prepare-data \
  --config configs/experiment/pilot.yaml

python -m murac.cli collect-trajectories \
  --config configs/experiment/pilot.yaml

python -m murac.cli build-checkpoints \
  --config configs/experiment/pilot.yaml

python -m murac.cli extract-features \
  --config configs/experiment/pilot.yaml

python -m murac.cli build-labels \
  --config configs/experiment/pilot.yaml

python -m murac.cli train-controller \
  --config configs/experiment/pilot.yaml

python -m murac.cli calibrate \
  --config configs/experiment/pilot.yaml

python -m murac.cli evaluate \
  --config configs/experiment/pilot.yaml

python -m murac.cli aggregate \
  --config configs/experiment/pilot.yaml

python -m murac.cli make-figures \
  --config configs/experiment/pilot.yaml
```

Makefile 目标：

```bash
make setup
make lint
make test
make smoke
make pilot
make full
make figures
make reproduce
```

`make reproduce` 必须从冻结的结果文件重新生成全部论文表格和图，而不是重新运行模型。

---

## 20. 实施阶段与验收门

### M0：基础工程

必须完成：

- 环境安装；
- 配置解析；
- 日志系统；
- 数据 schema；
- 哈希与 manifest；
- 单元测试；
- 一个问题的端到端 smoke test。

验收：

```text
pytest 全部通过
同一种子输出一致
中断后可恢复
重复执行不产生重复记录
```

### M1：轨迹与检查点

完成：

- 完整推理轨迹；
- 检查点截取；
- 强制作答；
- 答案评分；
- 翻转统计。

验收：

随机人工检查至少 100 个检查点：

```text
prefix 截取正确
Token 预算正确
答案解析正确
标签正确
```

### M2：Oracle 可行性

生成：

- 固定预算曲线；
- positive/negative flip 曲线；
- input oracle；
- sequential oracle。

进入下一阶段的建议门槛：

```text
在不超过 0.5 个百分点准确率损失下，
sequential oracle 相对最佳固定预算至少节省 15% Token；
```

或者：

```text
在匹配 Token 成本下，
sequential oracle 至少提高 1 个百分点准确率。
```

如果两个条件都不满足，停止训练复杂控制器，先分析是否不存在足够的动态分配空间。

### M3：控制器

完成：

- 隐藏状态提取；
- 多层融合；
- GRU；
- 五个预测头；
- 联合损失；
- 校准；
- 在线策略。

验收：

```text
所有 head 没有 NaN
类别没有塌缩
训练/验证曲线正常
policy 严格遵守最大预算
STOP 后只生成一次最终答案
```

### M4：Pilot 实验

Pilot 规模：

```yaml
train_items: 1000
validation_items: 300
test_items: 300
trajectories_per_item: 2
models:
  - Qwen/Qwen3-8B
```

Pilot 成功标准：

```text
MuRAC 优于 current-correctness probe；
MuRAC 优于 input-only allocator；
负向翻转率下降；
平均 Token 下降；
控制器开销不抵消节省。
```

### M5：完整实验

最低规模：

```text
2 个模型
4 个测试集
3 个随机种子或等效重采样
12 个消融
完整统计检验
```

### M6：论文产物

自动生成：

```text
Table 1: Datasets and models
Table 2: Main accuracy–token results
Table 3: Matched-accuracy token savings
Table 4: Positive and negative flips
Table 5: Controller prediction performance
Table 6: Ablation study
Table 7: Cross-task and cross-model generalization
```

图：

```text
Figure 1: MuRAC architecture
Figure 2: Accuracy–token Pareto frontiers
Figure 3: Positive/negative flips across budgets
Figure 4: Controller actions by problem difficulty
Figure 5: Predicted marginal utility calibration
Figure 6: Damage-risk calibration
Figure 7: Layer-attention distribution
```

---

## 21. 实验注册与防止结果污染

每次实验必须创建唯一记录：

```text
experiment_id
git_commit
config_hash
dataset_manifest_hash
model_revision
start_time
end_time
status
output_paths
```

在运行最终测试前生成：

```text
FROZEN_EVALUATION_PROTOCOL.json
```

包含：

- 模型；
- 数据；
- 检查点；
- 特征；
- 控制器结构；
- 损失权重；
- 成本参数；
- 随机种子；
- 指标；
- 统计方法。

文件生成后不得修改。

如需修改，创建新的 protocol 版本并保留旧版本。

---

## 22. 编码规范

必须：

- Python 类型标注；
- Pydantic schema；
- 结构化日志；
- 异常显式抛出；
- 所有随机源设置种子；
- 保存模型与数据 revision；
- 原子写文件；
- 支持中断恢复；
- 支持 dry-run；
- 支持小规模 smoke 模式；
- 关键模块单元测试；
- 不覆盖原始数据。

禁止：

- 捕获所有异常后静默继续；
- 测试失败仍生成结果；
- 缺失数据自动填 0；
- 把无效样本计为错误答案而不单独报告；
- 在测试集上选择最佳 checkpoint；
- 手工修改 CSV 结果；
- 将图中数据与表格数据分开计算；
- 根据结果好坏删除随机种子；
- 只保留正向结果。

所有排除样本必须写入：

```text
excluded_samples.parquet
```

并记录明确原因。

---

## 23. 首先需要实现的最小闭环

第一轮只实现以下内容：

```text
模型：Qwen3-8B
数据：GSM8K 200 条
检查点：[128, 256, 512, 1024]
轨迹数：每题 2 条
动作：STOP / SHORT / LONG
特征：4 层隐藏状态 + entropy + length + drift
控制器：layer attention + 2-layer GRU
基线：Fixed / entropy / correctness probe / input-only
```

最小闭环必须能够输出：

```text
1. 每个检查点的正确率
2. 正向与负向翻转矩阵
3. Oracle 策略结果
4. MuRAC 策略结果
5. Accuracy–Token 图
6. Damage–Token 图
7. 一份自动生成的 Markdown 实验报告
```

最小闭环完成并验证后，再扩展完整数据和第二个模型。

---

## 24. 失败时的处理原则

如果结果不支持主假设，不得通过隐藏负面实验维持叙事。

依次诊断：

1. 是否存在足够的 oracle 动态分配空间；
2. 强制作答标签是否可靠；
3. 不同检查点间是否存在足够 positive/negative flips；
4. 当前特征是否能预测未来收益；
5. damage 类别是否过少；
6. 控制器开销是否过高；
7. 训练集与测试集推理行为是否发生分布偏移。

只有在诊断支持的情况下才允许：

- 调整检查点；
- 增加训练轨迹；
- 更换控制器结构；
- 引入额外特征。

不得根据最终测试结果反向调参。

---

## 25. 最终完成定义

项目只有同时满足以下条件才视为完成：

- 代码库可以从空环境安装；
- smoke pipeline 端到端通过；
- 所有数据和模型有固定 revision；
- 所有表格和图可以自动重建；
- 至少两个模型完成评测；
- 至少四个最终测试集完成评测；
- 所有主要基线完成；
- 所有核心消融完成；
- Token 和延迟成本完整计入；
- 报告 positive 与 negative flips；
- 报告置信区间和显著性；
- 测试数据未参与模型或阈值选择；
- README 包含完整复现实验命令；
- 生成 Neurocomputing 论文所需的全部表格、图和方法说明。

请先实现 M0 和最小闭环，不要在基础数据管线、答案评分和 oracle 分析完成前，实现 RL、RAG、Agent 或复杂验证器。

---

## 最关键的启动原则

实际执行中，最重要的是先做 **Oracle 可行性分析**。

如果不同问题的最佳推理长度差异不够大，或者继续推理几乎不会产生正向/负向翻转，那么再复杂的控制器也无法形成有说服力的论文。

反之，只要 Oracle 曲线显示明显空间，这套方案就能自然形成 Neurocomputing 所需要的：

```text
神经控制器
+ 学习目标
+ 完整消融
+ 效率分析
+ 风险分析
```
