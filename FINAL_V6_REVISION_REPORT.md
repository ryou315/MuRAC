# MuRAC reviewer-driven V6 final revision report

Status: SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED

Target journal: *Neurocomputing*
Report date: 2026-08-11
Revision branch: `lz/murac-reviewer-v6-final-20260810`

## A. Executive summary

V6 converts the residual negative-result ambiguity into a controlled
existence--predictability--exploitability result. Harmful continuation persists
through 4096 tokens after horizon-specific training. A retrospective
next-transition oracle improves the prespecified median matched targets in every
training seed and model--cohort cell, whereas the learned damage component does
not show a directionally consistent matched-token, matched-accuracy, or Pareto
advantage. The oracle establishes retrospective headroom only: revealing the
realized gold-defined event improves replay. The result does not establish that
damage-specific information is prospectively accessible or distinct from
generic privileged outcome knowledge, and the tested learned predictor and
action-value integration do not recover the oracle direction consistently.

The new horizon-adapted family removes the historical zero-shot
feature-coordinate and training-domain confounds under a protocol frozen before
V6 controller outputs. It uses one prospectively locked MATH-train development
cohort, horizon-truncated future-information-free views and normalizers, five
fixed controller-training seeds, development-only common margins, and frozen
MATH-500 final trajectories. Those trajectories and base outcomes were known
from earlier rounds, so this is a preregistered corrective robustness study on
known-results trajectories, not outcome-independent confirmation. Its
heterogeneous learned effects narrow the conclusion to the tested mechanism
rather than an extrapolation artifact.

Question 1: Does harmful continuation exist?

Yes. It occurs in the original MATH-500 trajectories, in the prospectively
locked confirmation cohort subject to its disclosed post-outcome scoring
correction, and in every V6 model--horizon panel. Horizon-adapted harmful-
trajectory rates are 7.3--16.1% for Qwen and 9.4--12.8% for DeepSeek.

Question 2: Does it persist beyond the original 1024-token regime?

Yes. It remains observable at 2048 and 4096 tokens even while full-budget
accuracy rises. The historical zero-shot estimate and the new horizon-adapted
estimate are reported separately.

Question 3: Can it be predicted prospectively?

Only weakly and model-dependently in this experiment. Horizon-adapted damage
AUPRC means range from 0.059 to 0.150 at adjacent-transition harmful-event prevalences of
0.024--0.035. These rare-event discrimination results and their calibration
errors do not support a risk guarantee.

Question 4: Does learned damage information improve the matched accuracy--compute frontier?

Not stably. Original/confirmation matched-token accuracy means range from
-2.82 to +0.28 percentage points. Horizon-adapted means range from -1.46 to
+0.50 points; all but the adverse Qwen-1024 cell have seed ranges crossing
zero. Every adapted matched-accuracy token range also spans both signs.

Question 5: Would perfect damage information improve that frontier?

The retrospective positive control says yes for the realized adjacent event.
At the prespecified median matched-token target, oracle-minus-disabled accuracy improves by
2.50--3.40 points in every seed and model--cohort cell. At matched accuracy, it
saves 36.3--67.1 generated-output tokens on average and every seed-level
contrast is favorable. The oracle is clairvoyant and nondeployable.

Question 6: Are conclusions stable across controller-training seeds?

The within-scope retrospective-headroom direction is consistent; the learned
effect is not. Five-seed learned contrasts change sign across model, horizon,
margin, and matched target, while the oracle direction is favorable in all
seeds. Here ``not stable'' means that the observed five-seed range crosses zero
and/or signs differ; it is descriptive, not a hypothesis, equivalence, or
optimizer-population test. No confidence interval spanning zero is interpreted
as equivalence.

Question 7: Which findings generalize, and which remain horizon/model/protocol dependent?

Harmful continuation was observed in both tested model lineages, MATH-500, the locked
public-MATH confirmation cohort, and all tested horizons; this is within-scope
replication, not evidence of broader generalization. Oracle headroom is
directionally stable across the four original/confirmation model--cohort cells.
Prediction strength, learned-policy effects, utility ordering, and operating
points remain model-, seed-, horizon-, checkpoint-, corpus-, and preference-
dependent. No claim is made for larger models, new domains, native published
systems, black-box APIs, or production serving.

## B. Oracle damage findings

The oracle protocol SHA-256 is
`2bfee0be9dc171c772cce12b140d4c9fc755363013414a69d797c6712ce0c360`.
Twenty frozen model--cohort--seed units completed over 14,000 trajectory
decisions and 54,565 checkpoint score rows without base-model generation. The
oracle starts from the same-seed damage-disabled action values and subtracts
the fixed 0.5 penalty only from a valid adjacent CONTINUE action whose realized
transition is correct-to-incorrect. It does not use the remaining suffix.

At median matched tokens, its accuracy gains are +2.50 points for Qwen
MATH-500, +2.55 for Qwen confirmation, +3.08 for DeepSeek MATH-500, and +3.40
for DeepSeek confirmation. At median matched accuracy, its mean token
contrasts are -67.1, -41.4, -37.5, and -36.3. Every seed-level direction is
favorable. These results establish diagnostic headroom, not attainable
foresight or a deployable method.

## C. Matched-frontier findings

The original/confirmation matched-frontier protocol SHA-256 is
`04f667257673c4ea2d905153bffe72f2c21b6fc0015b279885bf7e926f74d9ab`.
The horizon matched-frontier protocol SHA-256 is
`9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34`.
Both analyses enumerate exact deterministic action-gap thresholds, collapse
duplicate stop signatures, restrict targets to common observed overlap, and
forbid interpolation and extrapolation.

The original/confirmation analysis contains 702,000 text-free policy rows,
300 matched-token rows, and 850 matched-accuracy rows. Learned matched-token
accuracy means are +0.28, -0.90, -2.82, and -1.15 points across the four cells;
learned matched-accuracy token means are +1.1, +36.1, +75.1, and +55.0. The
learned plug-in bridge also fails to reproduce the oracle direction.

The horizon replay completes all 30 model--horizon--seed units, six overlap
panels, and 240 paired-inference rows. Matched-token means are -1.46, +0.04,
and +0.20 points for Qwen and +0.50, +0.28, and -0.40 for DeepSeek. At matched
accuracy, token means are +56.8, +7.2, -22.2, -3.7, -3.2, and +35.9; every
min--max range crosses zero. Learned and disabled controllers both contribute
at least one exact nondominated point in all five seeds in every panel.

## D. Long-horizon adapted results

The horizon-adaptation protocol SHA-256 is
`18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559`.
The deterministic 500-item MATH-train development cohort contains 281
probe-training, 75 probe-validation, 62 calibration, and 82 evaluation items,
with zero exact-question overlap with MATH-500 or the locked confirmation
cohort. One 4096-token collection per model supplies horizon-truncated 1024/2048/4096
views; all future-information-removal flags pass. The formal orchestration
completes 16 collection, 16 feature, 16 reliability, 60 training, 6 margin,
and 60 final-evaluation units. Each of the six final jobs contains 500 items,
1,000 trajectories, and five controller-training seeds.

Carry-forward full-horizon MATH-500 accuracy is 53.6%, 61.3%, and 67.2% for Qwen and 47.3%,
56.2%, and 61.2% for DeepSeek at horizons 1024, 2048, and 4096. Harmful-
trajectory rates are 7.3%, 12.3%, and 16.1% for Qwen and 9.4%, 11.7%, and
12.8% for DeepSeek. Common-margin full-minus-disabled accuracy means are
-2.86, -0.34, and +1.36 points for Qwen and +3.62, +6.62, and -3.26 for
DeepSeek; every seed range includes or crosses zero. The new adapted result
removes the historical coordinate/OOD confound but does not reverse the learned
boundary.

## E. Utility sensitivity

The utility-sensitivity protocol SHA-256 is
`476b431a102927255723089329b31ef9e5e7b266060ce78b860bce9ed8b90dd8`.
Frozen policies and margins are recomputed at token-cost coefficients
0.2, 0.4, 0.6, and 0.8. At 0.8, learned full-minus-disabled mean utility is
+0.0108 for Qwen MATH-500, -0.0007 for Qwen confirmation, +0.0226 for
DeepSeek MATH-500, and +0.0270 for DeepSeek confirmation. At 0.2, those means
are 0.0000, -0.0088, -0.0062, and -0.0011. Adapted common-margin means span
-0.0084 to +0.0160. Positive values are preference-weighted tradeoffs that can
coexist with accuracy loss; they are not quality-preserving or complete
service-cost claims.

## F. Manuscript corrections

- Reordered the scientific narrative around existence, predictability, learned
  intervention, matched frontiers, oracle headroom, longer horizons, and
  confirmation.
- Added the horizon-adapted protocol, raw operating points, common-margin
  effects, matched-token and matched-accuracy effects, and Pareto contributions.
- Separated the historical V5 zero-shot controller transfer from the V6
  horizon-adapted estimand.
- Added the nondeployable next-transition oracle and kept it distinct from the
  separate suffix upper bound and the learned damage-logit plug-in.
- Replaced overbroad accounting language with the declared generated-output-
  token boundary and retained excluded service-cost components.
- Replaced outcome-independent-confirmation wording with a prospectively locked cohort
  and disclosed post-outcome gold-scoring correction.
- Consolidated the OpenAI Codex declaration outside figure captions.
- Retained functional baseline names and explicit non-equivalence to native
  published systems.

## G. GPQA status

**ROUTE B COMPLETE.** The author selected deterministic removal on 2026-08-11.
The current submission namespace contains no GPQA empirical claim, number,
table, macro, figure panel, or source-data artifact. The frozen V5/RR3 archives
remain byte-unchanged on local storage and are excluded from the Route-B public
package. No authorization claim is made or needed for the removed study.

## H. Claim changes

### claims strengthened

- Harmful continuation persists under longer horizons and horizon-specific
  training.
- Revealing the realized gold-defined event produces retrospective in-domain
  replay headroom in every tested seed and cohort; damage specificity and
  prospective accessibility remain unproven.
- Exact matched-frontier and Pareto evidence replaces inference from one common
  numerical margin.

### claims weakened

- Explicit learned damage modeling has no directionally consistent accuracy or quality-preserving
  advantage in the tested conditions.
- Positive scalar utility is coefficient- and preference-dependent.
- Generalization remains limited to the tested models, mathematics cohorts,
  interfaces, and horizons.

### claims removed

- General MuRAC superiority or best-controller framing.
- Any implication that adapted functional baselines are native reproductions.
- Bellman-consistent language for the horizon-pooled open-loop surrogate.
- All GPQA empirical reporting from the current submission namespace.
- Any description of the generated-output-token ledger as complete service
  cost.

### claims newly supported

- retrospective oracle headroom: revealing the realized gold-defined event
  improves replay, but damage specificity and prospective
  accessibility remain unproven.
- The negative learned boundary remains after horizon-specific retraining
  removes the historical zero-shot coordinate confound.
- Exact learned and disabled curves cross: both contribute nondominated points,
  but neither has a directionally consistent matched-target advantage.

## I. Validation results

Current completed gates:

- accepted oracle, matched-frontier, utility, horizon, and horizon-frontier
  reports all have status `ok` and verified input/output seals;
- the compact reviewer-V6 namespace contains exactly 80 ledgered files;
- Linux verifies all 80 V6 and 27 frozen V5 ledger entries;
- V6 ledger SHA-256 is
  `f6f288c28f9759390b1321d84c50126cdafbc0be45269f09e16afdc3adfb4cce`;
- V5 ledger SHA-256 remains
  `0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7`;
- the server validation clone passes Ruff and all 347 tests;
- the independent package verifier forces canonical Git-archive bytes and is
  regression-tested against a caller-level `core.autocrlf=true` configuration;
- the Route-B candidate compiles a 49-page main PDF and a 37-page supplement
  with resolved citations and references and no overfull boxes; package QA
  records the exact final clean-clone commit;
- all 86 PDF pages were rasterized and inspected, with no empty page, clipping,
  overlap, unresolved marker, replacement character, or TODO/TBD/PENDING text;
- rebuilt cover-letter and highlights DOCX files pass structural,
  page-geometry, text-consistency, and accessibility audits with zero findings;
  Microsoft Word 16.0 exports were rasterized with Poppler and all three pages
  were visually inspected without clipping, overlap, or font failure;
- the 250-word abstract, six keywords, and five highlights (82, 83, 74, 78,
  and 62 characters) match the generated portal metadata;
- the frozen RR3 ZIP and bundle still hash to
  `f5fe0968d8d2604bd6cf7b64bf5f3ed0c5393b38180c21da0cc2d233611f8ed7`
  and `cec5809079a75f11810c6138947e532f60c24c30f2bdda5e2945b88cf76d5ae1`,
  and the bundle retains complete history.

Independent methodology, domain, and hostile re-reviews found no unresolved
CRITICAL or MAJOR scientific issue after the reader-facing repairs. The final
non-smoke package verification remains a separate post-seal delivery gate; no
author-controlled declaration is treated as completed by this scientific
status.

## J. Remaining reviewer risks

1. The oracle is clairvoyant and retrospective; it is a positive control, not a
   feasible service policy. Its gain does not isolate damage-specific information
   from generic privileged outcome knowledge or added ranking capacity.
2. Learned effects remain highly variable across exactly five training seeds;
   absence of a directionally consistent advantage is not a population-level
   equivalence result.
3. The adapted family removes one horizon confound but remains in-domain and
   limited to two 8B model lineages, one architecture, and one checkpoint rule.
4. Rare damage events and calibration error constrain prospective prediction.
5. The confirmation label analysis required a disclosed post-outcome scoring
   correction, although all generated payloads remain hash-verified unchanged.
6. Utility and matched frontiers do not establish production latency, energy,
   input/prefill, cache, or full service cost.
7. Route B removes GPQA empirical reporting rather than providing cross-domain
   evidence; the remaining study is limited to mathematics cohorts.
8. Author identity, affiliations, CRediT roles, funding, competing interests,
   repository DOI/version/licence, article type, sign-off, and publication route
   remain AUTHOR INPUT REQUIRED and are not invented here.
