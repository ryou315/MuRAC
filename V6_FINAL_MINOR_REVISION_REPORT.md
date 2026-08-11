# MuRAC V6 final minor revision report

Status: **COMPLETE — AUTHOR INPUT REQUIRED BEFORE SUBMISSION**

## 39.1 Executive summary

This bounded revision polishes the Route B manuscript without adding, rerunning,
or retuning experiments. It sharpens the existence--predictability--exploitability
decomposition, distinguishes trajectory-level incidence from adjacent-transition
prevalence, promotes matched operating-point and oracle evidence over secondary
common-margin and utility diagnostics, and preserves the negative and
heterogeneous learned-controller result.

The final title is **“Does Modeling Harmful Continuation Improve Reasoning-Time
Control? A Controlled Study in Mathematical Reasoning Models.”** Current empirical
scope is restricted to the evaluated MATH and AIME settings and two 8B model
lineages. GPQA was removed under Route B; no authorization for the removed study is
asserted or required for the current submission.

## 39.2 Reviewer concern mapping

| Concern | Final action | Status |
|---|---|---|
| Existence, predictability, and exploitability were conflated | Reorganized the Abstract, Results, Discussion, and Conclusion around the three questions | Addressed |
| Harmful-continuation denominators were ambiguous | Defined trajectory-level incidence and adjacent-transition prevalence separately | Addressed |
| Long-horizon language could imply greater per-transition danger | Added the opportunity-accumulation interpretation and rejected that inference | Addressed |
| Common-margin and utility evidence were too prominent | Made exact matched-token, matched-accuracy, Pareto, and oracle results primary; retained common-margin and utility analyses as secondary | Addressed |
| Oracle wording could suggest a deployable predictor | Defined it as retrospective, clairvoyant, coefficient-specific, privileged, and nondeployable | Addressed |
| “Accuracy--compute” exceeded the accounting boundary | Replaced headline wording with accuracy--generated-output-token frontier and stated the excluded costs | Addressed |
| Main-paper float density was excessive | Moved the secondary common-margin horizon table to the Supplement and used standard floats | Addressed |
| Deployment guidance was too permissive | Stated that no tested learned controller passes the reliability gate and adaptive stopping should remain disabled | Addressed |
| Route B scope needed tighter wording | Restricted title, claims, figures, tables, source data, cover letter, and highlights to current mathematical-reasoning evidence | Addressed |
| Author-controlled fields remained unresolved | Retained a fail-closed author submission gate | Open — author action required |

## 39.3 Final supported claims

1. Harmful continuation occurs in the evaluated mathematical-reasoning
   trajectories across both model lineages and all V6 horizons.
2. Trajectory-level incidence and adjacent-transition prevalence are distinct
   estimands. Longer horizons add event opportunities without establishing that
   each eligible transition is more dangerous.
3. The evaluated damage predictor operates in a rare-event regime and has limited
   AUPRC and calibration quality.
4. Across five frozen controller-training seeds, the learned damage mechanism does
   not provide a directionally consistent matched-token, matched-accuracy, or
   Pareto-frontier gain.
5. A retrospective, clairvoyant, privileged, nondeployable oracle shows measurable
   accuracy--generated-output-token headroom under the frozen damage coefficient of
   0.5. This is a construct-validity control, not evidence that the required signal
   is prospectively recoverable.
6. Utility ordering varies with explicit preference coefficients and is not a
   preference-invariant superiority result.

## 39.4 Estimands and accounting boundary

The manuscript defines trajectory-level harmful-continuation incidence as the
fraction of trajectories with at least one correct-to-incorrect continuation
event. Adjacent-transition harmful-event prevalence is the fraction of eligible
adjacent checkpoint transitions that are correct-to-incorrect. The
horizon-adapted results report incidence of 7.3--16.1% for Qwen and 9.4--12.8%
for DeepSeek, alongside adjacent-transition prevalence of 2.43--3.54%.

All efficiency claims use the declared generated-output-token ledger. This is a
compute proxy and does not include prompt or probe input tokens, prefill, KV-cache
operations, queueing, latency, energy, or complete service cost. Historical V4
budget features use a denominator of 1024; V6 horizon-adapted budget features use
the evaluated horizon H; the utility normalization denominator remains the fixed,
declared 1024-token reference.

## 39.5 Evidence hierarchy and uncertainty

The Results sequence is existence, predictability, five-seed learned intervention,
exact matched frontiers, retrospective oracle headroom, horizon-adapted evaluation,
and prospectively locked confirmation. Common-margin and utility results are
secondary. Captions distinguish optimizer-seed ranges from item-clustered
uncertainty intervals. ECE is descriptive and is not used to rank methods.

The oracle observes the realized next transition. It does not demonstrate a
deployable stopping policy, accessible damage-specific information, or an
architecture-independent effect. The reported comparison is specific to the
frozen coefficient and controller construction.

## 39.6 Route B and restricted-content audit

Current empirical claims, tables, figures, result macros, and source-data products
do not use GPQA. Historical audit records may mention the removed study only to
document the Route B decision; they are not current empirical evidence. The final
scope makes no claim about coding, open-domain question answering, agents, or
general planning.

## 39.7 Validation record

The manuscript source at scientific commit
`47cfdbe4efc965a832b3b8edcced2bdb13afb4a8` passed the following checks:

- server lint: all checks passed;
- server test suite: **347 passed, 0 failed**;
- scientific completion audit: **36/36 passed, 0 failed**;
- metadata audit: 231-word Abstract, five highlights, and synchronized title and
  keywords;
- clean-clone LaTeX build: main manuscript **37 pages**, Supplement **44 pages**;
- LaTeX logs: no overfull boxes, undefined references, or undefined citations;
- page-level visual QA: all **81 pages** reviewed with no clipping, unresolved
  markers, or stranded primary tables;
- five-person hostile re-review: **0 CRITICAL and 0 MAJOR** unresolved findings;
- V5 and V6 evidence ledgers: **27/27** and **80/80** entries rehashed;
- frozen RR3 ZIP and git-bundle hashes are checked again during final package
  sealing.

The final delivery is accepted only after the external, non-smoke
`verify_submission_package_v6.py` report passes against the sealed outer ZIP and
its SHA-256 sidecar. That report and the manifest are distributed beside the ZIP,
avoiding a circular package-self-hash claim inside the source tree.

## 39.8 Independent review conclusion

The final independent reviews found no unresolved scientific or methodological
CRITICAL/MAJOR issue. Remaining risks are the two 8B-lineage scope, concentration
on mathematical reasoning, rare event counts, checkpoint and finalizer dependence,
one learned controller architecture, the disclosed confirmation scoring
correction, and the retrospective oracle's privileged information. These are
explicit limitations and do not support broader claims.

## 39.9 Deployment conclusion

No evaluated learned controller satisfies the stated reliability gate. Adaptive
stopping should therefore remain disabled in the evaluated deployment setting.
Full-budget or fixed-budget operation is a validated operational fallback under
the declared ledger; it is not claimed to be intrinsically immune to harmful
continuation.

## 39.10 Author-controlled submission gate

`FINAL_SUBMISSION_GATE.md` remains fail-closed. On 11 August 2026, the author
provided the five-author order, affiliation mapping, email addresses, ORCID iDs,
equal-contribution note, and Zhuo Chen's corresponding-author designation; these
records are now integrated without inference. Complete postal addresses, CRediT
roles, funding, conflicts of interest, ethics declarations if applicable,
repository/DOI and licence choices, final AI-assistance wording, and all-author
approval must still be completed and verified by the authors. The manuscript
must not be uploaded until every remaining author checkbox is completed.
