# MuRAC corrective protocol amendment v3

**Frozen before any v3 corrective training or evaluation:** 2026-08-04
**Purpose:** remove a non-causal scalar-feature defect discovered while
implementing the prespecified systems benchmark.

## 1. Defect and impact boundary

The v2 feature extractor normalized current reasoning length and remaining
budget by the last checkpoint that happened to exist on each realized
trajectory. If a trajectory terminated naturally before the configured
1,024-token ceiling, that denominator was not knowable at earlier checkpoints.
The two affected scalar features therefore leaked future termination length.

The defect affected 95/400 Qwen development trajectories, 395/400 DeepSeek
development trajectories, 7/1,000 Qwen MATH-500 trajectories, and 432/1,000
DeepSeek MATH-500 trajectories. It affected no AIME trajectory. All v2 learned
policy results are retained for audit but are withdrawn from scientific use.

## 2. Locked repair

The v3 repair changes exactly two scalar columns:

```text
normalized_reasoning_length = current_token_budget / 1024
remaining_budget_fraction = (1024 - current_token_budget) / 1024
```

The denominator is the configured maximum and is known before inference. All
hidden tensors, other scalar columns, prompts, trajectories, forced
finalizations, labels, dataset/model revisions, item/seed sets, splits,
controller architecture, training seeds, loss weights, optimizer settings,
baseline definitions, and statistical procedures remain unchanged.

The repair produces new arrays and manifests with source hashes. It must not
overwrite v2 features or results.

## 3. No post-outcome tuning

Because v2 final outcomes were already inspected when the defect was found,
v3 is a transparent corrective replication rather than an outcome-independent first
confirmatory evaluation. To prevent outcome-guided selection:

- MuRAC stop margins remain Qwen 0.10 and DeepSeek 0.30.
- Re-FORC, LYNX, TERMINATOR, Conformal Thinking, LearnStop, fixed-budget, and
  lexical-repetition operating points remain exactly those frozen in v2.
- Controller and learned-baseline training use the original configurations and
  seeds, with only the causal feature-manifest paths and new output paths
  changed.
- No method may select a v2 or v3 result by whichever is more favorable.
- All four executable model/task bundles are rerun and reported, including
  negative or materially changed findings.

## 4. Audit and acceptance

Code, this amendment, and generated v3 configuration snapshots must be
committed in a clean repository before any corrective artifact is created.
Every v3 artifact records that exact commit and input/configuration hashes.
The existing fail-closed artifact auditor must pass before tables, figures, or
prose are rebuilt.

If the v3 results alter any numerical claim, all manuscript tables, figures,
macros, highlights, evidence ledgers, reviews, and PDFs are rebuilt from v3.
The known-results corrective status and the withdrawn v2 defect remain
disclosed in the supplement and completion audit.

## 5. Systems benchmark sequencing

The systems benchmark remains a separate study and may begin only after the v3
policy correction is complete. It uses v3 policies without retuning and must
report whether its implementation preserves KV cache, all controller/feature
overheads, batch-1 and concurrent load, latency tails, throughput, peak VRAM,
and measured energy. Component-only reconstruction cannot be relabeled as
integrated serving latency.
