# M1 Label Pipeline Smoke Report

**Date:** 2026-08-04  
**Model:** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`  
**Data:** 2 items from the deterministic GSM8K training-derived split  
**Status:** engineering smoke only; not a scientific result

## Pipeline verified

The GPU run completed the following chain with atomic per-item records and resumable aggregation:

```text
frozen training item
  -> sampled reasoning trajectory
  -> token checkpoints
  -> deterministic forced finalization
  -> strict boxed-answer extraction
  -> symbolic scoring
  -> positive/negative transition labels
```

The strict v2 run produced 2 trajectories and 6 checkpoints. All six interventions returned a balanced boxed answer. Checkpoint accuracy was 1/6; one realized `incorrect -> correct` transition and no realized `correct -> incorrect` transition occurred. These counts are descriptive smoke observations only.

## Defect found and corrected

The first intervention protocol allowed up to 64 unconstrained answer tokens. On one item, the model continued explaining instead of returning one answer. The generic parser then used the last non-empty line, causing a false 100% “extraction” rate.

The fix makes the final assistant message continue from a deterministic `\\boxed{` prefill, allows only 32 additional tokens, and scores M1 labels only when a balanced box closes. The original run remains in `artifacts/m1/smoke-qwen3-8b`; the corrected run is stored separately in `artifacts/m1/smoke-qwen3-8b-boxed-v2`.

## Repeated-continuation smoke

Four actionable prefixes were each resumed with eight future rollout seeds (`n=32` SHORT outcomes). Results:

| Diagnostic | Value |
|---|---:|
| Strict future-answer extraction | 100% |
| SHORT future correctness | 0/32 |
| Wilson 95% interval | [0.000, 0.107] |
| LONG future correctness | 2/16 |
| Mean within-prefix SHORT majority agreement | 100% |
| One realized SHORT label vs. eight-rollout majority | 75% |

The important observation is not the accuracy value: one of four single realized SHORT labels disagreed with the repeated-rollout majority. This directly supports separating the clairvoyant realized-trajectory oracle from the empirical expected oracle. The sample is too small to estimate population label reliability or damage prevalence.

## Next gate

The registered reliability pilot expands to 200 deterministic prefixes, each with eight nested continuation rollouts, across all eight GPUs. Only its item-aware aggregate—not this smoke—will be used to decide whether the label protocol can proceed.

