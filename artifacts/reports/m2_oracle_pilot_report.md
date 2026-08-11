# M2 Realized-Oracle Feasibility Pilot

**Date:** 2026-08-04  
**Model:** Qwen3-8B, frozen revision  
**Data:** 72 deterministic GSM8K training-derived items  
**Analysis:** item-clustered bootstrap, 2,000 resamples  
**Status:** **GO for continued pilot work**; not online-policy evidence

## Fixed-budget observations

| Reasoning budget | Checkpoint accuracy | Mean total generated tokens |
|---:|---:|---:|
| 128 | 43.1% | 132.5 |
| 256 | 58.3% | 260.7 |
| 512 | 83.3% | 516.6 |
| 1024 | 77.8% | 974.8 |

The non-monotonic drop from 512 to 1024 is consistent with exploitable overthinking/damage in this sample, but it must be replicated with more items, trajectories and models before being treated as a scientific finding.

## Clairvoyant Bellman diagnostic

For `lambda_cost <= 0.8`, the realized-future binary Bellman oracle reached 95.8% accuracy at 310.3 mean total tokens. Relative to the 1024-token fixed reference, the item-clustered 95% lower bounds were +9.7 percentage points for accuracy and 62.7% for token saving. At `lambda_cost=1.6`, it reached 90.3% accuracy at 260.6 tokens.

The original M2 headroom gate therefore passes on this training-derived pilot. This only shows that the realized trajectories contain dynamic allocation headroom. The oracle sees future labels and cannot be deployed or compared as a learned method.

## `LONG` action audit

With controller overhead set to zero, the three-action oracle selected `LONG` in 0% of continuation decisions at every swept cost. Its frontier was identical to `STOP / CONTINUE`.

This empirically confirms the dominance argument in the protocol amendment: `LONG` will not remain in the primary action space unless measured checkpoint/controller overhead creates a statistically supported advantage. The current main implementation should proceed as binary `STOP / CONTINUE`; multi-horizon control remains conditional.

## Event counts and next requirements

Across 288 checkpoints, the realized-path data contain 45 SHORT positive flips and 20 SHORT negative flips. The damage event count is below the preregistered minimum of 100, so a damage head cannot yet be a primary contribution. The next stages must:

1. finish the 200-prefix × 8-rollout reliability pilot;
2. expand training-derived trajectories until at least 100 negative events exist;
3. measure real checkpoint/controller overhead before revisiting `LONG`;
4. train and evaluate learned policies only after expected-label reliability is acceptable.

