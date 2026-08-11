# M1 Minimal-Closure Qwen Data Report

**Date:** 2026-08-04  
**Model:** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`  
**Data:** 200 deterministic GSM8K training-derived items × 2 trajectory seeds  
**Status:** minimal-closure pilot; not frozen manuscript evidence

## Integrity audit

Eight disjoint GPU shards merged to 400 unique `(item_id, seed)` trajectories from 200 unique items. The merged artifact contains 1,597 checkpoints: 397 trajectories reached four checkpoints and three naturally terminated after three. Strict boxed-answer extraction succeeded at every checkpoint and no scoring error was recorded.

| Quantity | Count / rate |
|---|---:|
| Trajectories | 400 |
| Unique items | 200 |
| Checkpoints | 1,597 |
| Strict extraction | 100.0% |
| Checkpoint correctness | 62.55% |
| Realized SHORT negative flips | 100 |
| Realized SHORT positive flips | 273 |

The raw realized event count reaches the preregistered minimum of 100 negative transitions. This alone does not pass G3: the damage head must still achieve held-out, item-clustered discrimination above prevalence with acceptable calibration, and repeated suffixes remain nested rather than independent observations.

## Provenance limitation

During this pilot, evaluation-only source files were added while the eight generation workers were still running. Generation code, model weights, prompts, decoding parameters and scoring behavior did not change, but `git_commit()` correctly marked 270 records as based on a dirty `da21c83` worktree; 69 earlier records carry clean `da21c83`, and 61 later records carry clean `49decc0`.

This makes the artifact suitable for the requested minimal closure and engineering decisions, but not for a frozen submission claim. No raw record will be edited to hide the issue. The formal experiment will be regenerated from one clean commit after the protocol, baselines and statistics are frozen.

## Next stage

All 1,197 actionable prefixes are being sampled with eight full-horizon continuations. Those records will provide empirical expected action values, future-correctness probabilities and transition-risk targets while keeping item/seed nesting explicit.

