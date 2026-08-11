# MuRAC 研究协议修订案 v2

> **SUPERSEDED LEGACY RECORD.** 本文件保留 2026-08-04 冻结时的历史措辞以供审计，
> 不定义当前主训练目标。v4/v5 主路径使用 horizon-pooled open-loop Monte Carlo
> surrogate；下文 Bellman 术语仅描述已撤回的设计或诊断 oracle。

**状态：** M0 之后、任何正式训练或测试集评估之前生效  
**目标期刊：** *Neurocomputing*  
**适用范围：** 数据生成、标签、控制器、基线、统计检验和系统评测

## 1. 修订原因

原计划提出一个在固定 token 检查点执行 `STOP / CONTINUE_SHORT /
CONTINUE_LONG` 的学习式控制器，并同时估计未来正确率和负向答案翻转风险。五位独立评审一致认为这一研究问题值得继续，但原有局部效用标签不能直接代表在线序贯策略：控制器到达后续检查点后仍会再次决策，因此标签必须服从有限时域 Bellman 递推。此外，若中间控制器调用没有真实开销，`LONG` 会被保留再次决策权的 `SHORT` 弱支配。

本修订案替代原计划的局部 oracle、成本定义和主要统计方案；原计划其余工程规范继续有效。原始计划保留为不可修改的审计输入。

## 2. 可辩护的论文主张

主张被收缩为：

> MuRAC 是一个学习式 checkpoint 控制器，它联合预测不同续算时域的未来正确性和非对称的 `correct -> incorrect` 转移风险，并将该风险与实测计算成本结合，以选择停止或续算时域。

论文不得使用“首个/首次”表述。以下内容不是独立新颖性主张：hidden-state probe、置信度停止、未来奖励预测、训练自由 early exit、单纯的多时域续算或 token-budget 控制。贡献是否成立必须由与 Re-FORC、LYNX、TERMINATOR、LearnStop 和 Conformal Thinking 的直接比较，以及 damage 机制的可归因消融共同支持。

## 3. 决策过程：有限时域 SMDP

设检查点为 `b_0 < ... < b_J`，状态 `s_j` 只包含在线时刻可见的信息。动作集合为：

- `STOP`：在当前前缀上执行固定的终止/答案提取协议；
- `SHORT`：生成至 `b_(j+1)` 并再次调用控制器；
- `LONG`：生成至 `b_(j+2)`，跳过 `b_(j+1)` 的控制器调用；若不存在 `b_(j+2)`，该动作被屏蔽。

对动作 `a` 到达的下一检查点记为 `k(j,a)`。正式标签和策略评估使用：

```text
Q_stop(s_j) = P(Y_j = 1 | s_j)

Q_a(s_j) = - lambda_c * E[C(j,a) | s_j]
             - lambda_d * P(Y_j=1, Y_k=0 | s_j,a)
             + E[V_k(s_k) | s_j,a]

V_j(s_j) = max(Q_stop, Q_short, Q_long)
V_J(s_J) = Q_stop(s_J)
```

`lambda_d` 表示在标准正确率效用之外的显式风险厌恶，因此必须同时报告 `lambda_d=0` 的结果。所有期望仅由训练/验证数据估计；测试数据不得用于选择 `lambda_c`、`lambda_d`、阈值或策略。

必须区分四种结果：

1. **实现轨迹 oracle**：知道单条已实现未来的 clairvoyant 动态规划，只是诊断上界；
2. **经验 suffix-oracle 上界**：对每条随机后缀先执行 clairvoyant 动态规划再求平均，即 `E[max]`；该量仍然利用未观测未来，只能作上界；
3. **open-loop 经验 Bellman 目标**：先用同一前缀的重复续写估计各时域正确率、答案成本和 transition damage，再执行 `max(E[.])` Bellman 递推；这是因果的 plug-in 主训练标签，但不声称等于能够利用未来状态特征的最优在线值；
4. **在线 MuRAC**：只能访问当前状态特征，是论文真正评估的策略。

四者不得混称为 “oracle”。当前代码中的 `finite_horizon_oracle` 属于第 1 类。正式结果必须同时报告第 2 类与第 3 类之间的 optimism gap。

### 3.1 学习式实现裁定

在线主策略使用实值 action-value head：`argmax_a Q_theta(s_j,a)`。该 head 的主监督为冻结重复续写上的 open-loop plug-in Bellman backup：先估计期望再取最大值，禁止把对每条后缀 clairvoyant 取最大值后的 `E[max]` 当成可部署 action value。后者只保留为有明确标签的上界消融。不同轨迹/seed 是期望转移的嵌套样本，不能当作相互独立的题目。`p_now`、`p_short` 和 transition-damage heads 作为可解释的辅助预测与归因信号保留。直接 action-classification head 只作消融。

原计划中的局部 `p_future - cost - damage` 选择规则被撤销，因为它没有包含到达下一检查点后的 value-to-go。最终论文必须把 action-value 误差、策略性能和各辅助 head 的校准分别报告。

## 4. `LONG` 的识别与去留

若生成成本可加、`SHORT` 后可无损继续且中间控制器调用成本为零，则 `SHORT` 至少可以复现 `LONG`，并额外保留在 `b_(j+1)` 停止的选择权。此时 `LONG` 不构成有意义的动作。

M1 必须实测中间检查点的 hidden-state 暴露、特征构造、设备同步、控制器推理和调度成本。只有在以下条件同时成立时保留 `LONG`：

- 跳过中间检查点确实减少端到端服务成本；
- `LONG` 在冻结验证策略中被选择于至少 2% 的可行动状态；
- 相对“两个连续 SHORT”，其延迟或吞吐收益的 95% 置信区间排除零；
- 在匹配正确率/风险后仍有净收益。

否则，主要方法降为 `STOP / CONTINUE`，多时域动作只作为失败的探索结果报告。

## 5. 标签与可靠性 pilot

### 5.1 主标签协议

- 在每个检查点保存 token 前缀、位置、生成配置、模型 revision 和可恢复状态标识。
- `Finalize(prefix)` 使用冻结、确定性的终止提示和解码协议；其 token、延迟和内存成本计入账本。
- `Y_j` 表示对 `Finalize(prefix_j)` 的评分，而不是从完整答案字符串截断得到的标签。
- 转移 damage 定义为 `D(j,k)=1[Y_j=1 and Y_k=0]`；另行报告“当前正确到最终错误”的 terminal damage，不与 transition damage 混用。
- 每条续写从相同前缀恢复；SHORT/LONG 比较采用成对随机数设计，同一 rollout 内的后续检查点保持嵌套一致。

### 5.2 重复采样 pilot

在任何全量数据生成前，对每个模型分层抽取至少 200 个前缀（覆盖数据集、检查点和当前正确/错误状态），每个前缀执行 `K>=8` 次续写。报告：

- `P(Y_j=1)` 和各时域未来正确率的 bootstrap 置信区间；
- negative/positive flip 概率及区间；
- 确定性 finalization 与重复续写多数结果的一致率；
- 不同 suffix/temperature/seed 下 action label 的稳定率；
- 单样本实现轨迹 oracle 对经验期望最优动作的误标率。

若负向翻转在训练/验证数据中少于 100 个事件，禁止把 damage head 的平均改进写成主要贡献；应合并合理层级、采用稀有事件方法，或把该头降为探索性分析。若 action label 稳定率低于 80%，停止全量生成并先重设检查点或标签协议。

## 6. 成本账本与系统边界

每次决策都记录以下非重叠项目：

- reasoning、forced-finalization 和最终答案 token；
- 基座模型生成时间；
- hidden-state 暴露/复制、特征提取和设备同步时间；
- GRU/heads/controller 推理时间；
- KV-cache 保存、恢复和额外显存；
- batching、排队、调度和 padding 浪费；
- 端到端 P50/P90/P95/P99 延迟、吞吐量、峰值显存和能耗。

主要结果至少包含 batch size 1 的机制评估和一个现实并发服务负载。Token 只作为平台无关代理指标；“更快”或“更便宜”的系统结论只能由端到端实测支持。

## 7. 比较方法与公平性

### 7.1 直接强基线

- Re-FORC
- LYNX
- TERMINATOR
- LearnStop
- Conformal Thinking

### 7.2 次级基线

- DEER / Dynamic Early Exit
- ASAG
- REFRAIN
- 固定 token budgets、随机/长度/熵阈值、probe-only 和 input-only controller
- 实现轨迹 oracle、经验期望 oracle 和完整预算上界

所有学习式基线使用同一训练/验证题目、相同基座输出、相同允许特征和相同调参预算。若官方代码或模型不兼容，必须记录偏差并提供最接近的可复现实装；不可悄然使用弱化版本。

固定 token 检查点还必须与至少一种语义边界（句末、推理步骤边界或模型显式 delimiter）比较。

## 8. Damage 的可归因实验

预注册一个 `2 x 2` 交叉消融：

| Damage head | 决策 penalty | 目的 |
|---|---|---|
| off | off | 无 damage 基线 |
| on | off | 测试辅助监督/表示效应 |
| off | on | 用经验频率或非参数风险估计测试 penalty 本身 |
| on | on | 完整 MuRAC |

比较必须同时在以下两种配对条件下进行：

- matched Accuracy–Token/latency；
- matched negative-flip risk 或非劣正确率约束。

若完整模型不能在预注册条件下显著改善至少一个风险指标，论文不得宣称 damage 建模是有效贡献。

## 9. 统计分析计划

- 题目是主要独立抽样单位；seed/rollout 嵌套于题目，禁止当作独立样本扩大样本量。
- 主要不确定性采用 item-clustered hierarchical paired bootstrap；先抽题目，再在题目内抽 seed。
- 小型集合（AIME、GPQA Diamond）的正确率差异使用 exact paired McNemar 或精确置换检验。

### 9.1 Frozen external evaluation boundary

- MATH-500 and AIME 2024/2025 use the exact repository revisions in
  `docs/DATASET_REGISTRY.md`; every trajectory is tagged `final_test`.
- The external evaluator rejects any record not tagged `final_test` and returns
  the complete frozen set rather than a new hash-derived subset.
- Margin, confidence, risk and scalar thresholds are frozen on development
  calibration items. Outcome-based recalibration is forbidden when
  `evaluation_split: final_test`.
- Re-FORC forecast error is not estimated on final data without independent
  repeated-suffix labels; its frozen stopping policy is still evaluated.
- 预先定义 Holm 校正 family：主要方法对强基线、damage 交叉消融、跨数据集稳健性；不同 family 不混合。
- Accuracy、tokens、latency、negative/positive flip、AUPRC、ECE、damage calibration 和 Pareto frontier 均报告 95% 区间。
- 主检验使用非劣正确率约束；margin 必须在查看最终测试结果前冻结，并由实际效应/任务误差成本说明。
- 任何阈值、超参数、checkpoint 或模型选择只发生在训练/验证集；最终测试集每个冻结配置只运行一次。

## 10. 模型与外推边界

Qwen3-8B 与 DeepSeek-R1-Distill-Qwen-7B 共享 Qwen 架构谱系，不能单独支持“跨架构泛化”。二选一：

1. 在 protocol freeze 前加入一个非 Qwen 架构的推理模型；或
2. 将论文表述收缩为“跨两个 Qwen-family reasoning checkpoints/models 的复现”。

任何模型均必须冻结精确 repository revision、tokenizer revision、generation config 和许可证信息。

**当前裁定：** 主实验采用 `Qwen/Qwen3-8B` 与
`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`，精确 revision 见
`docs/MODEL_REGISTRY.md`。原计划中的 Distill-Qwen-7B 降为可选的族内稳健性检查。

## 11. 运行期安全与 OOD

- 对 NaN、缺失 hidden state、超时、OOM、控制器低置信度和检测到的分布漂移定义确定性 fallback；默认回退到保守的固定预算。
- 记录 fallback 率、原因和效果，不得从主要汇总中删除失败请求。
- 在至少一个题域外或难度外集合报告校准漂移；若阈值需要测试域重调，则不构成零样本泛化。

## 12. Go / No-Go 门

| Gate | 继续条件 | 失败后的动作 |
|---|---|---|
| G0 工程正确性 | 单元测试与 lint 全通过；split 无泄漏；模型/数据 revision 固化 | 修复后重跑，不生成正式数据 |
| G1 评分可靠性 | 分层人工审计通过；提取失败全部可追踪；pilot action 稳定率 >=80% | 修订 finalization、extractor 或 checkpoint |
| G2 动态空间 | 相对最佳固定预算，经验期望 oracle 在非劣正确率下节省 >=15% token，或提高 >=1 pp accuracy，且区间支持方向 | 停止完整 MuRAC，报告负结果或重设问题 |
| G3 Damage 可学性 | 训练/验证至少 100 个负向翻转；damage AUPRC 明显高于 prevalence 且校准可接受 | damage 降为探索性，不作主贡献 |
| G4 LONG 可识别 | 满足第 4 节全部条件 | 删除 LONG，改为二元策略 |
| G5 冻结评审 | 代码、配置、基线、统计 family、非劣 margin 和模型列表全部冻结；测试集仍未访问 | 不得进入最终测试 |
| G6 投稿资格 | 主要强基线比较、damage 归因、系统结果与跨域结论均由 CI 支持 | 保持 Major Revision，不生成投稿版本 |

## 13. 当前研发记录（2026-08-04）

- 本地工程骨架和远程 `/root/murac` 已建立；
- 158 个单元测试通过，Ruff 静态检查通过；
- 稳定哈希 split、schema、答案提取、成本账本和实现轨迹 Bellman oracle 已实现；
- `Qwen/Qwen3-8B` 与非 Qwen 架构的 `DeepSeek-R1-Distill-Llama-8B` 已按精确 revision 冻结并完成 tokenizer/hidden-state 冒烟测试；
- 单卡 RTX 5090 冒烟测试成功：37 组 hidden states，最后一层形状 `[1,22,4096]`，峰值分配显存约 17.575 GiB；
- 72 题实现轨迹 pilot 显示动态分配空间，但只属于 clairvoyant 诊断；零控制器开销下 `LONG` 选择率为 0%，主方法暂时收缩为二元策略；
- 200 前缀 × 8 次续写的可靠性 pilot 中，单次实现结果与多数结果一致率为 91.0%（item-clustered 95% CI [87.1%, 94.4%]），因此 G1 的稳定性阈值通过，但正式标签必须使用重复续写的经验期望；
- 8 个特征 shard、288 个 checkpoint 及控制器训练链路已完成端到端工程冒烟；小样本指标禁止用作论文性能证据；
- G3 尚未通过；正式训练、超参数选择和任何最终测试集访问均尚未开始。
