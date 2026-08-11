# Frozen Operating Points for External Evaluation

The following choices were made from the GSM8K-derived development experiment
before any MATH-500 or AIME 2024/2025 outcome was generated. They must not be
changed in response to final-test results.

| Method | Frozen operating point | Development rationale |
|---|---|---|
| MuRAC | action-value policy; stop margin `0.10`; lambda-cost `0.8`; lambda-damage `0.5` | Predeclared near-optimal calibration rule selected the highest-accuracy margin within 0.01 utility of the calibration maximum. |
| Re-FORC-compatible | `lambda_cost=0.8` | Same cost preference as MuRAC; strongest close development comparator. |
| LYNX-compatible | confidence `0.80` | Highest development utility among the three registered confidence levels. |
| TERMINATOR-compatible | threshold `0.5`, window `1` | Highest development utility among the six registered checkpoint adaptations. |
| Conformal Thinking-compatible | `balanced` risk level | More efficient of the two prespecified certified/fallback settings. |
| LearnStop-8-compatible | alpha `0.15` | More conservative prespecified risk level; both pilot settings fell back to full reasoning. |
| Scalar baseline | lexical repetition | Highest development utility among the scalar/input/probe family. |
| Fixed budget | 512 reasoning tokens | Highest development utility among 128/256/512/1024 tokens. |

Primary paired inference compares MuRAC with exactly these seven baselines.
Other registered operating points form Pareto/sensitivity plots only and do not
enter the primary multiplicity family.

## DeepSeek-R1-Distill-Llama-8B replication

These choices were frozen from its GSM8K-derived development run before any
DeepSeek MATH-500 or AIME trajectory was generated:

| Method | Frozen operating point |
|---|---|
| MuRAC | action-value policy; stop margin `0.30`; lambda-cost `0.8`; lambda-damage `0.5` |
| Re-FORC-compatible | `lambda_cost=0.8` (objective matched, despite weak development utility) |
| LYNX-compatible | confidence `0.80` |
| TERMINATOR-compatible | threshold `0.9`, window `2` |
| Conformal Thinking-compatible | `balanced` risk level |
| LearnStop-8-compatible | alpha `0.15` |
| Scalar baseline | lexical repetition |
| Fixed budget | 512 reasoning tokens |

The development result is already adverse to the generalization claim: MuRAC
utility is 0.369 versus 0.424 for fixed-512 and 0.404 for LYNX-compatible.
External replication is therefore confirmatory of a boundary condition, not a
second opportunity to select a favorable operating point.
