# MuRAC reviewer-driven major revision report

Report date: 2026-08-11
Target journal: *Neurocomputing*  
Revision branch: `lz/murac-reviewer-v6-final-20260810`

This report is updated only from frozen, machine-readable artifacts. Results
that have not completed their predeclared analysis are not anticipated here.

## 1. Executive summary

The revision changes the paper from a general method-superiority narrative to
a controlled test of a narrower mechanism question: under matched trajectories,
checkpoint opportunities, information, accounting, and selection rules, does
explicit modeling of correct-to-incorrect harmful continuation add stable
decision value beyond future-reward prediction?

The revised argument separates three claims that the previous manuscript did
not distinguish sharply enough:

1. **Existence:** harmful forced-finalizer-mediated transitions occur.
2. **Predictability:** a frozen damage head can discriminate and calibrate
   those transitions.
3. **Exploitability:** enabling the damage component improves the deployed
   controller relative to its matched damage-disabled counterpart.

Five controller-training seeds show no directionally consistent accuracy or quality-preserving
exploitability benefit from the explicit damage component. A frozen margin sweep also shows
that the original operating points are fragile under a common utility, without
retuning or replacing those points. The prospectively locked confirmation with
its disclosed post-outcome scoring correction
analysis independently reaches the same non-superiority boundary: harmful
continuation and repair both occur, but damage-enabled-minus-disabled accuracy
is heterogeneous for Qwen and nonpositive for DeepSeek. The completed
long-budget stress test raises full-budget accuracy substantially while leaving
damage prediction weak and incremental accuracy adverse or heterogeneous. The
frozen scalar utility is positive in some cells because it rewards the observed
token savings. The completed rule-faithful Answer Consistency adaptation adds a
second boundary: agreement almost always triggers, but premature-stop errors
greatly outnumber prevented full-budget damage.

Reviewer-driven V6 adds a retrospective next-transition oracle, exact
matched-token and matched-accuracy frontiers, a frozen utility-coefficient
sensitivity, and a separately trained horizon-adapted family. The oracle
improves matched-token accuracy by 2.50--3.40 percentage points at the
prespecified median target in every seed and model--cohort cell and saves tokens
at matched accuracy in every seed. The learned controller does not recover this
headroom. After removing the
historical zero-shot feature-coordinate confound, horizon-adapted matched-token
means range from -1.46 to +0.50 points and all matched-accuracy token ranges
span both signs. This is retrospective oracle headroom only: revealing the
realized gold-defined event improves replay, but damage-specific prospective
accessibility and separation from generic privileged outcome knowledge remain
unproven. The tested learned mechanism does not recover the oracle direction
consistently.

## 2. Reviewer concern mapping

### 2.1 Reasoning-budget sensitivity

- **Concern:** The original 1024-token horizon may be too short to establish
  harmful continuation or controller behavior at longer reasoning budgets.
- **Action taken:** Prospectively locked 1024/2048/4096-token trajectories for
  MATH-500 and AIME, two open-weight 8B models, two decoder seeds, and frozen
  checkpoint schedules. The pipeline first exact-matches every common prefix
  and forced finalization against immutable v4 inputs.
- **Files modified:** `configs/experiment/reviewer_v5/long_budget_v5.yaml`,
  `scripts/orchestrate_long_budget_v5.py`, long-budget replay and analysis
  scripts, and their tests.
- **Experiment added:** Long-horizon transition, prediction, and policy replay.
- **Result:** All 2,240 trajectories and 40 controller replays completed. From
  1024 to 4096 tokens, MATH carry-forward full-horizon accuracy increased from
  53.6% to 67.2% for Qwen and from 47.3% to 61.2% for DeepSeek. Any harmful continuation still
  occurred in 9.5% and 3.5% of MATH trajectories, respectively, while repair
  occurred in 23.1% and 17.4%. Across five frozen controller-training seeds,
  full-minus-damage-disabled accuracy averaged -2.46 and -4.44 percentage
  points on MATH; the signs were not stably favorable. The accepted report has
  SHA-256
  `1E574E67DEB0C989F3E6E9A08DAB5C1C156D977FCEBFBFA99E88E93D435BF465`.
  The corresponding common-utility means were +0.0361, +0.2288, +0.1336,
  and +0.7430 for Qwen MATH, DeepSeek MATH, Qwen AIME, and DeepSeek AIME.
- **Remaining limitation:** This historical V5 exploitability result is a
  zero-shot horizon transfer and is not pooled with the V6 horizon-adapted
  family. The V6 family removes that specific confound but remains limited to
  one in-domain development corpus, two model lineages, five training seeds,
  and a frozen preference utility that is not evidence of quality preservation
  or service cost. Its controller protocol was frozen before V6 outputs, but
  its MATH-500 trajectories and base outcomes were known from earlier rounds;
  it is a preregistered corrective robustness study, not outcome-independent
  confirmation.

### 2.2 Controller-training-seed robustness

- **Concern:** Evaluation resampling did not quantify variation caused by the
  optimizer/training seed.
- **Action taken:** Trained and evaluated full and damage-disabled controllers
  under five independent controller-training seeds, without regenerating base
  trajectories.
- **Files modified:** Seed orchestration and analysis scripts, manifest, tests,
  and reviewer-v5 evidence files.
- **Experiment added:** 40 predeclared model-by-controller-by-seed units.
- **Result:** All 40 units completed without failure. Qwen's full-minus-disabled
  accuracy contrast had three negative and two positive signs (mean -0.0038,
  sample SD 0.0747). DeepSeek had one negative, one positive, and three exact
  zeros (mean -0.0168, sample SD 0.0387). The explicit damage component did not
  show a stable accuracy or quality-preserving benefit across training seeds.
- **Remaining limitation:** Five seeds characterize material heterogeneity but
  do not identify every possible source of training instability.

### 2.3 Prospectively locked confirmation with disclosed scoring correction

- **Concern:** Repeated development and reruns on the original cohorts weaken
  the independence of the final empirical assessment.
- **Action taken:** Selected an outcome-blind 200-item cohort from the official
  public MATH test set, exactly excluding every MATH-500 overlap, then froze the
  cohort, model inputs, controller checkpoints, margins, and analysis before
  evaluation.
- **Files modified:** Confirmation cohort/lock, execution/replay/analysis
  manifests and scripts, start gate, and tests.
- **Experiment added:** One-time confirmation for both frozen model-controller
  systems and all five controller-training seeds.
- **Result:** The corrected frozen report has status `ok`. Harmful-continuation
  prevalence was 0.0625 (95% interval 0.0400--0.0900) for Qwen and 0.1250
  (0.0900--0.1650) for DeepSeek; repair prevalence was 0.3475
  (0.2875--0.4125) and 0.4500 (0.3900--0.5125), respectively. Across the five
  controller-training seeds, damage-enabled-minus-disabled accuracy averaged
  -0.0115 (sample SD 0.0452; four negative and one positive seed) for Qwen and
  -0.0125 (sample SD 0.0280; one negative and four zero seeds) for DeepSeek.
- **Remaining limitation:** The original model generations are hash-verified
  unchanged, but
  an all-zero report exposed that the dataset adapter had stored full worked
  solutions rather than final boxed gold answers. A deterministic, hash-gated
  scoring correction was defined after that anomaly; no model output,
  controller, margin, or inclusion rule changed. This post-outcome scoring
  intervention is disclosed and the invalid report is retained only for audit.
  The cohort also remains within the same broad mathematics domain and is not
  evidence of cross-domain generalization.

### 2.4 GPQA Route B removal

- **Concern:** The proposed fresh confirmation design mentioned GPQA Diamond,
  whose raw content is gated and was not available under a verified authorized
  acquisition path.
- **Action taken:** The author selected Route B. Every GPQA empirical claim,
  number, table, macro, Figure 3 panel, and current source-data artifact was
  removed from the submission namespace. Frozen V5/RR3 archives remain local
  and byte-unchanged but are not included in the new public package. The public
  MATH confirmation cohort answers the independent-item question without being
  presented as cross-domain evidence.
- **Files modified:** Main manuscript, supplement, Figure 3 and supplementary
  curve exports, tables, macros, current source data, metadata, cover letter,
  package builder/verifier, and compliance records.
- **Experiment added:** None on GPQA.
- **Result:** The submission no longer reports or redistributes any GPQA
  empirical result and therefore does not make an authorization claim.
- **Remaining limitation:** The revision does not add fresh cross-domain
  confirmation.

### 2.5 Baseline framing and rule-faithful feasibility adaptation

- **Concern:** Common-framework adaptations could be mistaken for reproductions
  of published native systems.
- **Action taken:** Empirical tables use functional labels and explicitly state
  that signal-family adaptations are controlled comparisons, not native
  absolute reproductions. A rule-faithful Answer Consistency controller was
  implemented with cumulative generated probe-output-token accounting and an explicit
  non-equivalence declaration.
- **Files modified:** Answer Consistency manifest/orchestrator/evaluator, accounting
  tests, manuscript Methods/Supplement sources, and generated table pipeline.
- **Experiment added:** Prospective Qwen MATH rule-faithful adaptation.
- **Result:** The smoke test and all 1,000 formal trajectories passed. The
  three-answer threshold was reached on 99.5% of trajectories, but accuracy was
  25.1% (95% interval 21.4%--28.8%). Premature-stop errors occurred on 32.9%
  (29.1%--36.8%), compared with 2.3% (1.2%--3.5%) on which stopping prevented
  full-budget damage. The report SHA-256 is
  `D04A9586301199FAA2314520FC43D3A4B6D7B77F311B1EB0DE626C90C7899C86`.
- **Remaining limitation:** Punctuation-based sentence boundaries, the selected
  Qwen version, prompt, horizon, and offline latency differ from the published
  system; no equivalence claim is made. Probe input/prefill tokens, caching
  effects, and online latency are unmeasured, so this is not a service-cost
  ledger.

### 2.6 Open-loop versus feedback-conditional target

- **Concern:** The original horizon-pooled label could be read as a Bellman or
  feedback-conditional value target.
- **Action taken:** Audited the immutable artifacts and specified the missing
  prospective design. They do not archive the per-sampled-next-prefix hidden or
  scalar features needed to identify a feedback-conditional target with proper
  cross-fitting.
- **Files modified:**
  `docs/reviewer_major_v5/FEEDBACK_TARGET_FEASIBILITY_V5.md` and the final
  Methods/Limitations text.
- **Experiment added:** No result was imputed from insufficient artifacts.
- **Result:** The label is now described only as a horizon-pooled open-loop
  Monte Carlo surrogate.
- **Remaining limitation:** A feedback-conditional target requires a new
  prospective artifact schema and experiment.

### 2.7 Frozen operating-margin stability

- **Concern:** A reported controller ranking could depend on one favorable
  operating margin.
- **Action taken:** Evaluated every predeclared margin for full and
  damage-disabled controllers under each of five training seeds, retaining the
  original margins in all primary results.
- **Files modified:** Margin-sweep manifest, orchestrator, analyzer, tests, and
  tracker.
- **Experiment added:** 20 predeclared model-by-controller-by-seed sweeps.
- **Result:** All 20 units completed. At the common utility and 0.01
  near-optimal tolerance, the frozen primary margin was near-optimal for 0/5
  seeds in all four model-by-controller combinations. Mean regret was 0.1480
  (Qwen full), 0.1588 (Qwen disabled), 0.1764 (DeepSeek full), and 0.2105
  (DeepSeek disabled). Primary margins were not retuned.
- **Remaining limitation:** Stability depends on the explicitly stated common
  utility; other application utilities require a new prespecified analysis.

### 2.8 Confirmation gold-label correction

- **Concern:** The first confirmation report assigned zero correctness to all
  800 trajectories, including records whose final boxed answer exactly matched
  the source solution's final boxed answer.
- **Action taken:** Corrected the MATH adapters to extract the last balanced
  boxed gold answer. Existing trajectory records were deterministically
  rescored into a new namespace under a gate that permits only gold, scoring,
  and derived-transition fields to change. Every generated-content payload was
  hash-checked unchanged.
- **Files modified:** Dataset registry, confirmation rescoring module/script,
  tests, and
  `docs/reviewer_major_v5/CONFIRMATION_SCORING_CORRECTION_V5.md`.
- **Experiment added:** No model or controller experiment; this is a scoring
  correction over the unchanged prospectively collected trajectories.
- **Result:** Ruff and 275 tests passed. The original all-zero report is
  invalidated. Corrected controller replay completed 20/20 units without
  failure and the corrected report has status `ok`. Its SHA-256 is
  `5F1E1E059857067164C5E4500EAEA32379E4C7456E38D311BFAF19D703E3BB17`;
  the per-seed CSV SHA-256 is
  `3A1BC4ECAF3A11F6CC9251349D0886E9567A0E8F6CC3762E65D44A0EDCD99A92`.
- **Remaining limitation:** The scoring correction was specified after viewing
  the all-zero anomaly, so only cohort selection and generation---not the final
  label analysis---remain wholly pre-outcome.

### 2.9 Retrospective oracle positive control

- **Concern:** A negative learned result could reflect absence of useful
  stopping information in the event definition rather than failure of
  prediction or integration.
- **Action taken:** Starting from each same-seed damage-disabled action-value
  function, a frozen retrospective oracle subtracts the declared 0.5 penalty
  only from an adjacent CONTINUE action whose realized transition is
  correct-to-incorrect. It does not use the rest of the suffix and is explicitly
  clairvoyant and nondeployable.
- **Result:** At median matched tokens, oracle-minus-disabled accuracy is
  +2.50, +2.55, +3.08, and +3.40 points for Qwen MATH-500, Qwen confirmation,
  DeepSeek MATH-500, and DeepSeek confirmation. Every one of the 20 seed-level
  contrasts is positive. At matched accuracy, every seed uses fewer tokens.
- **Interpretation:** This supports retrospective replay headroom from
  revealing the realized gold-defined event, not a
  deployable oracle or proof of prospectively accessible damage-specific information.

### 2.10 Exact matched frontiers and Pareto diagnostics

- **Concern:** A shared numerical margin is not a matched accuracy--compute
  comparison and was near-optimal for 0/5 seeds.
- **Action taken:** Enumerated exact observed action-gap thresholds, collapsed
  duplicate stop signatures, and froze common-overlap matched-token and
  matched-accuracy targets with no interpolation or extrapolation.
- **Result:** The learned full controller has no directionally consistent matched advantage. In
  the original/confirmation panels, matched-token accuracy means range from
  -2.82 to +0.28 points. In the adapted horizon panels they range from -1.46
  to +0.50. The matched-accuracy token direction is also seed-heterogeneous.
  Both learned and disabled controllers contribute exact nondominated points,
  indicating curve crossover rather than global domination.

### 2.11 Horizon-adapted controller family

- **Concern:** The historical 4096-token replay changed budget-feature
  coordinates while reusing 1024-trained weights and normalizers.
- **Action taken:** Prospectively selected 500 nonoverlapping MATH-train items;
  collected once to 4096; derived horizon-truncated 1024/2048/4096 views; fitted separate
  normalizers and full/disabled controllers for two models, three horizons, and
  five seeds; selected only development-calibration margins; and replayed on
  frozen MATH-500 without final-test calibration.
- **Result:** All 16 collection, 16 feature, 16 reliability, 60 training, 6
  margin, and 60 final-evaluation units completed. Every final job contains 500
  items and 1,000 trajectories. Trajectory-level harmful-continuation incidence
  spans 7.3--16.1% for Qwen and 9.4--12.8% for DeepSeek. Damage AUPRC means span
  0.059--0.150 at adjacent-transition harmful-event prevalences of 0.024--0.035.
  Adaptation does not yield a stable
  learned-damage frontier advantage.

### 2.12 Utility sensitivity

- **Concern:** Negative accuracy and positive preference-weighted value were
  previously conflated.
- **Action taken:** Recomputed the frozen policies at
  $\lambda_c\in\{0.2,0.4,0.6,0.8\}$ and retained a separate post-hoc grid only
  as exploratory sensitivity; no margin or decision changed.
- **Result:** Direction and magnitude vary across coefficient, model, cohort,
  and seed. Positive utility is therefore explicitly attributed to a declared
  tradeoff over accuracy, generated-output tokens, and harmful transitions, not
  to preference-invariant quality improvement.

## 3. New experiments

### 3.1 Training-seed experiments

- Five controller-training seeds.
- Full damage-aware and matched damage-disabled controller.
- Two model systems.
- Frozen trajectories, evaluation seeds, and operating rules.
- 40/40 formal units completed.

### 3.2 Budget experiments

- MATH-500 and AIME.
- Qwen3-8B and DeepSeek-R1-Distill-Llama-8B.
- Maximum horizons 1024, 2048, and 4096 tokens.
- Checkpoints 128, 256, 512, 1024, 2048, and 4096 where defined.
- Two decoder seeds and exact common-prefix audit.
- The exact-prefix audit passed 16/16 comparisons. Formal collection completed
  all 2,240 trajectories; all 40 controller replays completed without failure;
  and the corrected, independently audited analysis report has status `ok`.
- Verified natural terminal states are carried forward to later nominal
  horizons and every exact/carried count closes to its predeclared denominator.
- Existence, prediction, and controller exploitability are reported separately.

### 3.3 Confirmation experiments

- 200 outcome-blind official MATH test items.
- Exact exclusion of MATH-500 overlap.
- Two model systems and all five frozen controller-training seeds.
- No post-outcome tuning or threshold change.
- Formal collection, corrected controller replay, and analysis are complete.
  The post-outcome gold-label correction changed only scoring-derived fields;
  all 800 generated-content payloads were hash-checked unchanged. The corrected
  report has status `ok` and is summarized in Section 4.3.

### 3.4 Feedback-target experiments

No feedback-target numerical experiment was run because the frozen artifacts do
not identify the requested target. The prospective data and cross-fitting
requirements are documented rather than replaced with an invalid comparison.

### 3.5 Rule-faithful Answer Consistency experiment

- Qwen MATH cohort under a prospectively locked protocol.
- Every probe output through the stopping decision is charged.
- Mean probe count and cumulative finalization-token intervals are required.
- Explicit non-equivalence statement is retained.
- All five 200-trajectory shards completed without a worker failure. The
  decision is gold-free, and row-level plus aggregate token identities passed.
- Mean reasoning/probe-output/reported generated-output tokens were
  100.3/134.1/234.3; the mean
  probe count was 4.66. The threshold fired on 99.5% of trajectories, revealing
  a high-activity but non-quality-preserving stopping signal in this protocol.

### 3.6 V6 oracle, frontier, and horizon-adaptation experiments

- 20/20 retrospective oracle units completed over 14,000 trajectory decisions
  and 54,565 checkpoint scores, without base-model generation.
- The original/confirmation exact frontier contains 702,000 text-free policy
  rows; its report retains 300 matched-token and 850 matched-accuracy rows.
- The utility sensitivity contains 400 frozen-margin and 400 exploratory
  preferred-grid rows; all 120 $\lambda_c=0.8$ reproductions match V5 exactly.
- The horizon-adapted family contains six final model--horizon jobs, each with
  1,000 trajectories and five full/disabled seed pairs.
- The horizon exact-frontier replay completed 30/30 controller-only score units,
  six overlap panels, and 240 paired-inference rows without interpolation,
  extrapolation, or final-test calibration.

## 4. Main numerical findings

### 4.1 Controller-training-seed contrasts

| Model | Accuracy: full minus disabled, mean | Sample SD | Signs across five seeds | Tokens: full minus disabled, mean | Sample SD |
|---|---:|---:|---|---:|---:|
| Qwen3-8B | -0.0038 | 0.0747 | 3 negative, 2 positive | -18.5008 | 146.8150 |
| DeepSeek-R1-Distill-Llama-8B | -0.0168 | 0.0387 | 1 negative, 1 positive, 3 zero | -49.0910 | 111.3200 |

These between-training-seed summaries are not substitutes for within-seed,
item/decoder-resampled intervals. The revised manuscript reports the two
uncertainty sources separately.

### 4.2 Frozen-margin regret under the common utility

| Model | Controller | Near-optimal frozen margins | Mean regret | Minimum | Maximum |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | Full | 0/5 | 0.1480 | 0.1277 | 0.1685 |
| Qwen3-8B | Disabled | 0/5 | 0.1588 | 0.1068 | 0.2129 |
| DeepSeek-R1-Distill-Llama-8B | Full | 0/5 | 0.1764 | 0.0861 | 0.1990 |
| DeepSeek-R1-Distill-Llama-8B | Disabled | 0/5 | 0.2105 | 0.1989 | 0.2268 |

The values are rounded from the frozen machine-readable margin report; the
submission tables are generated directly from that report.

### 4.3 Prospectively selected confirmation with scoring correction

| Model | Harmful continuation (95% interval) | Repair (95% interval) | Full minus disabled accuracy, mean (SD) | Signs | Full minus disabled tokens, mean (SD) |
|---|---:|---:|---:|---|---:|
| Qwen3-8B | 0.0625 (0.0400--0.0900) | 0.3475 (0.2875--0.4125) | -0.0115 (0.0452) | 4 negative, 1 positive | -13.8660 (138.2166) |
| DeepSeek-R1-Distill-Llama-8B | 0.1250 (0.0900--0.1650) | 0.4500 (0.3900--0.5125) | -0.0125 (0.0280) | 1 negative, 4 zero | -47.9385 (107.3441) |

The event-prevalence denominators are 400 trajectories per model. The method
contrasts summarize five frozen controller-training seeds on the same 200-item
cohort. Corrected label analysis is explicitly post-outcome; cohort membership
and all generated content remain hash-verified unchanged.

### 4.4 Longer-budget stress test

| Model | Dataset | Accuracy at 1024 (95% interval) | Accuracy at 2048 (95% interval) | Accuracy at 4096 (95% interval) | Any harmful (95% interval) | Any repair (95% interval) | Full minus disabled accuracy, mean pp (SD) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | MATH-500 | 0.536 (0.495--0.577) | 0.613 (0.574--0.653) | 0.672 (0.634--0.710) | 0.095 (0.075--0.115) | 0.231 (0.199--0.263) | -2.46 (8.75) |
| DeepSeek-R1-Distill-Llama-8B | MATH-500 | 0.473 (0.434--0.516) | 0.562 (0.526--0.603) | 0.612 (0.573--0.651) | 0.035 (0.023--0.049) | 0.174 (0.147--0.203) | -4.44 (7.72) |
| Qwen3-8B | AIME 2024--2025 | 0.0083 (0--0.0250) | 0.0917 (0.0333--0.1585) | 0.1667 (0.0833--0.2583) | 0.0167 (0--0.0417) | 0.1750 (0.0917--0.2667) | -0.67 (1.09) |
| DeepSeek-R1-Distill-Llama-8B | AIME 2024--2025 | 0 (0--0) | 0.0500 (0.0083--0.1000) | 0.1000 (0.0417--0.1750) | 0 (0--0) | 0.1000 (0.0417--0.1750) | -2.67 (4.35) |

The paired 1024-to-2048 and 2048-to-4096 damage AUPRC means were
0.0747/0.0539 for Qwen MATH and 0.0583/0.0598 for DeepSeek MATH, only modestly
above rare-event prevalences of 0.0564/0.0520 and 0.0423/0.0290. Three of the
four AIME model-by-transition cells had single-class damage labels, so AUPRC
was correctly left undefined rather than imputed.
Full-minus-disabled reported generated-output-token means (sample SD) were -77.7 (198.2) and
-348.3 (527.0) for Qwen and DeepSeek MATH, and -179.5 (332.5) and -985.2
(1412.6) for Qwen and DeepSeek AIME. The negative averages are accompanied by
large seed dispersion and nonpositive mean accuracy effects.

### 4.5 Rule-faithful Answer Consistency adaptation

| Accuracy (95% interval) | Reasoning tokens (95% interval) | Cumulative probe-output tokens (95% interval) | Reported generated-output tokens (95% interval) | Answer probes (95% interval) | Threshold reached |
|---:|---:|---:|---:|---:|---:|
| 0.251 (0.214--0.288) | 100.3 (92.3--109.2) | 134.1 (123.9--145.8) | 234.3 (216.8--255.3) | 4.66 (4.31--5.06) | 0.995 |

The corresponding premature-stop error rate was 0.329 (0.291--0.368), while
the prevented-full-budget-damage rate was 0.023 (0.012--0.035). The accepted
formal report, five-shard accounting, cumulative probe-token identity,
provenance hashes, gold-free decision field, and non-equivalence declaration
all passed independent audit.

### 4.6 Retrospective oracle and learned matched-frontier effects

| Model | Cohort | Oracle matched-token accuracy delta (pp) | Learned delta (pp) | Oracle matched-accuracy token delta | Learned token delta |
|---|---|---:|---:|---:|---:|
| Qwen | MATH-500 | +2.50 | +0.28 | -67.1 | +1.1 |
| Qwen | Locked confirmation | +2.55 | -0.90 | -41.4 | +36.1 |
| DeepSeek | MATH-500 | +3.08 | -2.82 | -37.5 | +75.1 |
| DeepSeek | Locked confirmation | +3.40 | -1.15 | -36.3 | +55.0 |

Values are five-seed means at the predeclared median targets. Every oracle
seed-level matched-token accuracy contrast is positive and every oracle
matched-accuracy token contrast is negative. Learned seed ranges are adverse
or heterogeneous and do not reproduce the oracle direction.

### 4.7 Horizon-adapted results

| Model | Horizon | Harmful trajectories | Damage AUPRC | Common-margin accuracy delta (pp) | Matched-token accuracy delta (pp) | Matched-accuracy token delta |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 1024 | 7.3% | 0.059 | -2.86 | -1.46 | +56.8 |
| Qwen | 2048 | 12.3% | 0.063 | -0.34 | +0.04 | +7.2 |
| Qwen | 4096 | 16.1% | 0.059 | +1.36 | +0.20 | -22.2 |
| DeepSeek | 1024 | 9.4% | 0.150 | +3.62 | +0.50 | -3.7 |
| DeepSeek | 2048 | 11.7% | 0.117 | +6.62 | +0.28 | -3.2 |
| DeepSeek | 4096 | 12.8% | 0.094 | -3.26 | -0.40 | +35.9 |

The common-margin and matched columns summarize five frozen training seeds.
Every common-margin accuracy range includes or crosses zero. Except for the
adverse Qwen-1024 matched-token cell, every matched-token range crosses zero;
all six matched-accuracy token ranges cross zero. Both controller variants
contribute at least one exact nondominated point in all five seeds for every
model--horizon panel.

### 4.8 Frozen-margin utility sensitivity

At $\lambda_c=0.8$, full-minus-disabled mean utility is +0.0108 for Qwen
MATH-500, -0.0007 for Qwen confirmation, +0.0226 for DeepSeek MATH-500, and
+0.0270 for DeepSeek confirmation. Lower token weights change several signs:
at $\lambda_c=0.2$, the corresponding means are 0.0000, -0.0088, -0.0062,
and -0.0011. These policies and margins are identical across coefficients;
the result is preference sensitivity, not retuning.

## 5. Claim changes

### Strengthened

- The event definition, intervention boundary, and provenance trail.
- The distinction among transition existence, prediction, and exploitation.
- Quantification of controller-training and operating-margin sensitivity.
- Evidence that revealing the realized adjacent gold-defined event creates
  retrospective replay headroom through a nondeployable oracle positive
  control; damage specificity and prospective accessibility are not established.
- The longer-horizon boundary after separate horizon-specific training removes
  the historical feature-coordinate confound.

### Weakened

- Any statement implying stable accuracy or quality-preserving benefit from the explicit damage
  component.
- Generalization beyond the tested models, prompts, checkpoints, and cohorts.
- Any interpretation of positive frozen utility as preference-invariant method
  value or complete service-cost improvement.

### Removed

- General MuRAC superiority or best-controller framing.
- Native-reproduction implications for adapted literature baselines.
- Bellman-consistent or feedback-conditional descriptions of the open-loop
  horizon-pooled surrogate.
- All GPQA empirical reporting from the current submission namespace.

### Added

- Prospective longer-budget and locked-confirmation protocols.
- Five-training-seed and margin-stability analyses.
- Rule-faithful Answer Consistency adaptation with generated probe-output-token accounting.
- Explicit negative-result and falsification boundaries.
- Retrospective next-transition oracle, exact matched-token/matched-accuracy
  frontiers, and Pareto diagnostics.
- Frozen utility-coefficient sensitivity and the prospectively locked
  horizon-adapted MATH-train family.

## 6. Manuscript changes

The title, abstract, Introduction, Methods, Results, Discussion, Limitations,
Conclusion, main tables, and reviewer-driven supplement have been materially
rewritten. The abstract now states the retrospective oracle-versus-learned boundary and
the accuracy/utility distinction directly. Results are organized by existence,
predictability, learned intervention, exact matched frontiers, oracle headroom,
historical zero-shot transfer, horizon-adapted training, and confirmation.
Discussion explicitly answers existence, predictability, and exploitability and
labels failure explanations as hypotheses. Dense main-paper
tables were split or reduced to decision-focused rows; complete systems
and deployment-contract tables moved to readable landscape supplement pages.
Implementation-correction chronology, complete operating curves,
extended provenance remain in the supplement
and this report. The accepted longer-budget, Answer Consistency, oracle,
matched-frontier, utility-sensitivity, and horizon-adaptation results and
generated tables are integrated only from their frozen reports.

## 7. Validation

| Scope | Status | Evidence |
|---|---|---|
| Frozen baseline server tests | PASS | 253 tests |
| Confirmation pipeline gate | PASS | 264 tests plus Ruff |
| Baseline integration | PASS | 270 tests plus Ruff |
| Long-budget/Answer Consistency start gates | PASS | 272 tests plus Ruff |
| Inline finalization compatibility | PASS | 273 tests plus Ruff |
| Confirmation gold-label correction | PASS | 275 tests plus Ruff; all 800 generation payloads unchanged |
| Citation verification | PASS | 35/35 cited works verified against primary metadata; one BibTeX author list corrected |
| Long-budget common-prefix smoke | PASS | 16/16 comparisons matched prefix, finalization text, and correctness |
| Long-budget formal collection/replay | PASS | 2,240/2,240 trajectories and 40/40 controller replays; every worker return code zero |
| Long-budget corrected analysis | PASS | Report status `ok`; exact/carried denominators, pairwise transitions, five seeds, CSV schema, and SHA-256 values independently audited |
| Long-budget reliability figure | PASS | Python/matplotlib PDF, editable SVG, PNG, LZW TIFF, and 200-row source CSV visually and structurally audited |
| Answer Consistency smoke/accounting | PASS | One trajectory, 57 checkpoints; cumulative accounting report `ok` |
| Answer Consistency formal collection/audit | PASS | 1,000/1,000 trajectories; 5/5 shards; gold-free decision, cumulative probe-token identity, provenance hashes, non-equivalence declaration, and zero-error logs independently audited |
| Stage main/supplement LaTeX build | PASS | Tectonic plus BibTeX produced both PDFs after the reviewer-driven structural and table rewrite |
| Stage rendered-page QA | PASS | New confirmation/seed tables and revised MATH/system/deployment displays inspected; no clipping or overlap |
| V5 final full test/validator suite | PASS | Server Ruff and compileall passed; 302/302 pytest tests passed in 10.54 s; metadata and 35/35 citation-key audits passed |
| Main/supplement LaTeX build | PASS | Clean clone `ef256ea` compiled 40-page main and 34-page supplement PDFs with no overfull boxes, unresolved references, or citation warnings |
| Table/artifact consistency | PASS | Source-data ledger verified 27 files; package baseline, Bellman, figure-source, and dependency validators passed |
| Rendered PDF page QA | PASS | All 74 pages inspected through contact sheets and high-resolution review of result, systems, availability, and reference pages; no clipping, overlap, or empty page |
| Independent five-reviewer re-review | PASS | All five frozen reviewers returned Major Revision with no CRITICAL defect; findings were resolved or disclosed in `INDEPENDENT_REREVIEW_V5.md` |
| Historical package smoke and safety seal | PASS | The pre-Route-B RR3-based smoke had zero manifest/hash/CRC, credential, or restricted-content failures; it is retained locally and is not the Route-B submission package. |
| V6 oracle/frontier/utility acceptance | PASS | 20 oracle units, 702,000 policy rows, 400 frozen utility rows, exact input/output seals, and no restricted-content export |
| V6 horizon acceptance | PASS | 16 collection, 16 feature, 16 reliability, 60 training, 6 margin, and 60 evaluation units; six 1,000-trajectory final jobs |
| V6 horizon matched-frontier | PASS | 30/30 controller-only score units, six panels, 240 paired rows, no interpolation/extrapolation, no final-test calibration |
| V6 evidence-byte clean-clone audit | PASS | Linux verifies all 80 V6 and 27 V5 ledger entries; ledger SHA-256 values `f6f288c2...` and `0ee98f67...` |
| V6 integration checkpoint | PASS | Clean server clone at `47ea171` passed Ruff and 347/347 tests in 11.66 s before final manuscript packaging |

The lightweight local Windows runtime lacks the complete pytest/scientific
stack; the full server environment is the authoritative test environment. This
is an environment limitation, not a test assertion failure. Final post-review
PDF and package validation is reported separately in
`FINAL_V6_REVISION_REPORT.md`.

## 8. Remaining risks

1. The explicit damage component has not shown stable accuracy or
   quality-preserving benefit across
   five controller-training seeds.
2. The frozen primary margins are not near-optimal under the declared common
   utility; this is reported as operating-point fragility, not repaired by
   ex-post selection.
3. Longer horizons improve full-budget answers but do not yield a stable
   accuracy benefit from explicit damage modeling. The historical zero-shot
   transfer is confounded, but the separately trained horizon-adapted family
   removes that specific confound and retains the same heterogeneous boundary.
   Its evidence remains in-domain and limited to two model lineages.
4. Confirmation scoring required a post-outcome deterministic gold-label
   correction after an all-zero anomaly. Generated trajectories remain
   hash-verified unchanged, but this distinction must remain prominent.
5. The confirmation cohort tests independent public mathematics items, not a
   new domain.
6. The feedback-conditional estimand is unidentified by the frozen artifacts.
7. Rule-faithful Answer Consistency remains an adaptation with declared protocol
   differences; its high threshold-reached rate accompanied poor accuracy and
   frequent premature-stop errors under the locked 1024-token protocol.
8. The positive-control oracle sees the realized next transition and cannot be
   deployed; exact frontiers are descriptive and do not select a service policy.
9. GPQA Route B removes the only cross-domain benchmark result; the remaining
   empirical scope is mathematical reasoning.
10. Author-controlled metadata has been partially completed: authors,
   affiliations, correspondence address, finalized CRediT mapping, no-funding statement,
   no-competing-interest statement, and the AI manuscript-preparation purpose
   are integrated. All-author declaration approval, repository DOI/licence,
   publication route, and final upload authorization remain author decisions.
