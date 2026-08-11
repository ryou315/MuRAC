# MuRAC external damage-attribution protocol v1

**Frozen before any new DeepSeek variant training or external variant replay:**
2026-08-05

**Status:** additional known-results study. The v3 primary and integrated
systems outcomes were already known. This extension cannot be described as an
outcome-independent confirmatory evaluation and cannot repair the gated GPQA study.

## Question

Test whether the damage head and damage penalty have separable external value
under the prespecified 2 x 2 intervention:

| Variant | Damage-head loss | Decision-utility damage penalty |
|---|---:|---:|
| `damage-both-off` | 0 | 0 |
| `damage-penalty-off` | 1 | 0 |
| `damage-head-off` | 0 | 0.5 |
| `damage-full` | 1 | 0.5 |

Only the declared loss weight and decision-utility penalty may differ. Architectures,
features, labels, item splits, seeds, epochs, and optimizer settings remain
fixed. The head-off/penalty-on cell retains empirical transition damage in the
open-loop-surrogate targets but removes auxiliary damage-head supervision.

## Development selection

- Qwen reuses the four accepted v3 development variants at clean scientific
  commit `c65320679fbedd561e88840cc8b8d7972d6f6af4`. Their development-selected
  stop margins are fixed as 0.10 (full), 0.20 (head off), 0.00 (penalty off),
  and 0.05 (both off).
- DeepSeek trains the same four cells on the existing causal v3 development
  features. Each cell selects a margin from
  `{0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50}` using the existing calibration
  rule: highest accuracy among points within 0.01 utility of the maximum, then
  utility and lower token use. The selected margins and clean commit are frozen
  in explicit external configurations before any DeepSeek external replay.
- No final-test outcome may select a margin, weight, variant, metric, or
  exclusion.

## External evaluation

- Dataset: all 500 MATH-500 items, two nested trajectory seeds per item.
- Models: the exact Qwen3-8B and DeepSeek-R1-Distill-Llama-8B revisions used in
  v3.
- Inputs: immutable v3 trajectories and causal feature arrays. Generation and
  answer scoring are not rerun.
- Each variant runs once with its development-selected margin and a unique
  method label. Fixed-budget rows emitted by replay are excluded from the
  attribution comparison.

## Statistics and interpretation

For full minus each reduced variant, report paired item-clustered 10,000-sample
bootstrap intervals for accuracy, total tokens, negative-flip incidence,
premature-stop error, prevented full-budget damage, and positive-flip capture.
Also report item-level paired Wilcoxon tests with Holm correction by metric and
trajectory-level exact McNemar tests for correctness. Seeds remain nested
inside items.

The development-selected points are reported exactly; no post-hoc matched point
may be substituted. A positive independent-value claim requires at least one
risk-metric interval to exclude zero in the beneficial direction without a
resolved accuracy loss. Otherwise the result is negative or indeterminate and
the manuscript must continue to reject a general damage-contribution claim.

## Fail-closed audit

Reject the entire extension if a required variant is missing, row identities do
not match exactly, any record is not `final_test`, a selected margin differs
from its frozen configuration, the source tree is dirty during a formal run, or
any artifact reports a different clean commit within its model-stage bundle.
