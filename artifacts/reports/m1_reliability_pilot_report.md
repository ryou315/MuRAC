# M1 Repeated-Continuation Reliability Pilot

**Date:** 2026-08-04  
**Model:** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`  
**Data:** 200 actionable prefixes from 72 deterministic GSM8K training-derived items  
**Sampling:** 8 nested SHORT continuations per prefix (`n=1,600`)  
**Uncertainty:** item-clustered bootstrap, 2,000 resamples  
**Status:** reliability gate passed; pilot evidence only

## Primary diagnostics

| Diagnostic | Estimate | Item-clustered 95% interval |
|---|---:|---:|
| Strict SHORT answer extraction | 100.0% | [100.0%, 100.0%] |
| SHORT future correctness | 74.1% | [67.4%, 80.1%] |
| Mean within-prefix majority agreement | 92.5% | [90.3%, 94.3%] |
| One realized SHORT vs. eight-rollout majority agreement | 91.0% | [87.1%, 94.4%] |
| Negative flip, conditional on current correctness | 12.8% | [8.2%, 18.1%] |
| Positive flip, conditional on current incorrectness | 53.2% | [43.9%, 63.3%] |

The preregistered 80% action-label stability threshold is exceeded. The finalization and strict extraction protocol can therefore proceed. However, 18 of 200 single realized SHORT outcomes disagreed with the corresponding eight-rollout majority. A single future sample is not an adequate estimate of an action's expected value.

## Transition structure

Among 123 currently correct prefixes, the pilot produced 126 negative continuation outcomes out of 984 nested rollouts. Forty-two unique prefixes experienced at least one negative rollout, while only seven were majority-negative. This distinction matters: the raw nested event count establishes that damage is not a parser artifact, but rollouts sharing a prefix are not independent scientific samples.

| Current token budget | Prefixes | SHORT correctness | Negative flip | Positive flip |
|---:|---:|---:|---:|---:|
| 128 | 67 | 58.0% | 13.8% | 36.5% |
| 256 | 64 | 84.8% | 9.7% | 77.7% |
| 512 | 69 | 79.9% | 14.2% | 48.9% |

These budget-stratified values are descriptive. The pilot is not powered for between-budget inference.

## Gate decision and methodological consequence

- **G1 label reliability:** pass for continued development. Strict extraction is complete and both stability diagnostics exceed 80%.
- **G3 damage learnability:** not yet passed. The pilot contains 126 nested negative outcomes but only 42 affected prefixes from 72 items; the separate realized-path set contains only 20 negative SHORT transitions. The primary damage claim remains blocked until the frozen training/validation set contains at least 100 negative events with item-aware evaluation.
- **Training target:** the primary controller must use empirical expected action values from repeated continuations and finite-horizon Bellman backups. Single realized outcomes remain valid only for clairvoyant diagnostics and ablations.
- **Statistics:** all uncertainty and hypothesis tests retain the item as the primary sampling unit; rollout seeds remain nested within item and prefix.

This pilot authorizes scaling data generation. It does not support a manuscript claim that MuRAC already improves accuracy, compute, or damage risk.

