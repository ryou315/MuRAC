# Prespecified Operating-Curve Reconstruction Protocol

Protocol version: v5  
Freeze date: 2026-08-08  
Purpose: close re-review item P0-4 without generating, copying, interpolating, or tuning on new final-test outcomes.

## Scope

The reconstruction covers six learned policy families, two models, and three final-test datasets, for 36 model/dataset/family curve groups. A curve point exists only when a corresponding method-specific set of archived row-level outcomes exists. The final CSV is an aggregation of those outcomes and their archived reports; it is not a digitization of a figure.

| Family ID | Empirical display name | Adaptation scope | Prespecified axis |
|---|---|---|---|
| `murac_open_loop` | MuRAC open-loop surrogate | Open-loop value surrogate trained on development trajectories; no execution-time parameter update | stop margin: -1, -0.5, -0.3, -0.2, -0.1, -0.05, 0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1 |
| `reforc_shared_forecaster` | Re-FORC-style shared-framework forecaster | Shared-framework forecaster fitted before final evaluation; no test-time fitting | cost coefficient: 0, 0.1, 0.2, 0.4, 0.8, 1.6 |
| `lynx_fixed_probe` | LYNX-style fixed-checkpoint probe | Fixed checkpoint probe; confidence thresholds calibrated without final-test labels | confidence: 0.8, 0.9, 0.95 |
| `terminator_checkpoint_adaptation` | TERMINATOR-style checkpoint adaptation | Learned checkpoint adapter frozen before final evaluation | threshold × persistence window: {0.5, 0.7, 0.9} × {1, 2} |
| `conformal_fixed_probe` | Conformal-Thinking-style fixed-checkpoint risk rule | Fixed probe with development-only conformal risk calibration | risk profile: balanced, conservative |
| `learnstop_scalar` | LearnStop-style scalar-feature stopper | Scalar-feature logistic stopper fitted before final evaluation; threshold calibrated on development data | risk alpha: 0.15, 0.20 |

## Archived sources

- Row-level outcomes and reports: `04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/analysis/<dataset>-<model>/<family>/`.
- MuRAC resolved final replay configurations: `04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/final_replays/evaluation/<dataset>-<model>/murac-open-loop-v4/resolved_config.json`.
- Comparator grid and calibration configurations: `05_REPRODUCIBILITY/source/configs/experiment/corrective_v3/`.
- Development-only MuRAC margin records: `04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/accepted_development/<model>/damage-matrix/damage-full/evaluation/replay_report.json`.
- Pre-final comparison selections: the MATH/AIME comparator and causal-grid configurations are tracked in Git commit `9a446a338bd47a0be6fdf9cbc9f4fd56eee94a6a` dated 2026-08-04T23:31:26+08:00. The GPQA configurations are tracked in `5926d21b0386a7ddb445498def4b14af1642f2b4`, before the GPQA result commit. MuRAC margins reconstruct from the development-only reports whose recorded code commit is `55bf0aa49608175006e2df26cdd55956da5319d7`. The later accepted analysis commit is `261fbff161873f556518889b947aa387796fd578`.

Every source file is hashed during reconstruction. Each aggregate point records its source configuration, row file, report, and a combined snapshot hash.

## Frozen-point rules

Exactly one point is marked `selected=true` in each model/dataset/family group.

1. **MuRAC open-loop surrogate.** The model-specific stop margin is copied from the archived development-only calibration record: 0.0 for Qwen3-8B and 0.5 for DeepSeek-R1-Distill-Llama-8B. The same model-specific value is applied to all three final datasets. The calibration rule maximized development utility using the archived cost and damage coefficients and its recorded utility tolerance.
2. **Re-FORC-style shared-framework forecaster.** Cost coefficient 0.8 is an outcome-free protocol constant matching the study's fixed cost contract. It was declared in all pre-final comparison configurations. No development or final-test outcome is used to choose among the six displayed final-test points.
3. **LYNX-style fixed-checkpoint probe.** Confidence 0.8 is an outcome-free prespecified comparison point declared before final analysis. Calibration data determine the threshold associated with that confidence target; final-test outcomes do not.
4. **TERMINATOR-style checkpoint adaptation.** Threshold/window 0.5/1 for Qwen3-8B and 0.9/2 for DeepSeek-R1-Distill-Llama-8B are model-specific protocol constants declared in all six pre-final comparison configurations. They are not reselected from the displayed final curves.
5. **Conformal-Thinking-style fixed-checkpoint risk rule.** The `balanced` risk profile is prespecified. Its upper and lower exit thresholds are selected internally from development calibration trajectories under the archived finite-family risk rule. Final-test outcomes do not enter calibration.
6. **LearnStop-style scalar-feature stopper.** Alpha 0.15 is prespecified. The operational score threshold is selected internally from the archived development-only calibration grid, including its recorded conservative fallback rule. Final-test outcomes do not enter calibration. For all six model--dataset panels, both displayed alpha values invoke the archived `fallback=true`, `threshold=null` decision and therefore form a documented policy plateau; the two parameter points remain separate because each has its own real row records.

Outcome-free prespecification is reported as such; it is not relabelled as development-set optimization. The common leakage property is that no selected point is chosen by inspecting any final-test accuracy, token, or event-rate outcome.

## Aggregation and uncertainty

- Primary unit: item.
- Decoder seeds remain nested within item.
- Accuracy, reasoning-token, total-token, and trajectory-level event-rate intervals: item-clustered percentile bootstrap, 2,000 resamples, seed 20260804, 95% interval.
- Sparse-event sensitivity: whether each item exhibits any event across its nested seeds, with a two-sided 95% Clopper-Pearson interval.
- All-zero percentile-bootstrap event intervals remain explicitly labelled descriptive/degenerate. They are accompanied by the nonzero exact item-level upper bound; they must not be interpreted as proof that the population event rate is zero.
- The aggregate must carry item count, trajectory count, number of distinct decoder seeds, reasoning-token and total-token means/intervals, bootstrap parameters, exact-bound fields, source paths, and hashes.

## No-fabrication and no-leakage checks

The audit must fail unless all of the following hold:

- 36 curve groups are present.
- Each family has exactly its prespecified number of distinct points in every model/dataset group.
- Every aggregate method has row-level support and exactly matching item/trajectory counts.
- Every row-level method belongs to one and only one aggregate point.
- Exactly one point per group is selected.
- The selected value equals the frozen rule above, independent of final outcomes.
- The source row, report, and configuration hashes match the frozen selection records.
- No duplicate point, copied metric vector without identical supporting row hash, interpolation marker, or non-finite JSON value is present.

## Outputs

- `04_SOURCE_DATA_AND_AUDIT/source_data/all_learned_policy_operating_curves_v5.csv`
- `04_SOURCE_DATA_AND_AUDIT/source_data/all_learned_policy_rows_v5.jsonl`
- `04_SOURCE_DATA_AND_AUDIT/source_data/frozen_operating_point_selections_v5.json`
- `04_SOURCE_DATA_AND_AUDIT/source_data/all_policy_curve_build_manifest_v5.json`
- `05_REPRODUCIBILITY/source/scripts/build_all_policy_curves.py`
- `05_REPRODUCIBILITY/source/scripts/audit_all_policy_curves.py`

Any change to an axis, selected value, source file, selection rule, bootstrap convention, or method name requires a new protocol version and must not overwrite this record silently.

