# Independent multi-perspective review — V6 final minor revision

## Review contract

Five reviewers inspected the manuscript independently and read-only. Reviewers
were instructed not to edit the shared source, not to rely on another
reviewer's report, and to distinguish scientific defects from author-controlled
upload fields. The panel comprised:

1. a Neurocomputing associate editor for efficient neural inference;
2. an ML benchmarking and statistical-design reviewer;
3. a reasoning-time-control and early-stopping domain reviewer;
4. an ML systems deployment and reliability reviewer; and
5. a Devil's Advocate focused on alternative explanations and overclaim.

The reviews were performed on successive frozen polishing candidates. The
final post-repair PDFs have SHA-256
`AA5180CE68C719746B8625D65C83A6A188229980AFFAFC5443A5B74E193BAD92`
(main, 37 pages) and
`039D69AF88A60EACCA4C161480D7613EAF9CF96A768B126A031FDE02AAE38D83`
(Supplement, 44 pages). Root-level post-repair verification checked the exact
sources and both PDFs after every reviewer-requested textual change.

## Independent outcomes

| Reviewer | Pre-repair recommendation | Confidence | Critical | Major | Minor focus |
|---|---|---:|---:|---:|---|
| Associate editor | Minor Revision | 4/5 | 0 | 0 | Float hierarchy, contribution density |
| Methodology/statistics | Minor Revision | 5/5 | 0 | 0 | Uncertainty labels, observed-overlap targets, oracle coefficient, descriptive ECE |
| Reasoning-time-control domain | Minor Revision / accept after wording | 0.93 | 0 | 0 | Architecture-specific negative claim, baseline adaptation wording, scope |
| Systems/deployment | Minor Revision | 5/5 | 0 | 0 | Token proxy terminology, explicit disable verdict, operational fallback |
| Devil's Advocate | Minor Revision | 0.90 | 0 | 0 | Recoverability overclaim, oracle interpretation, feature/utility denominators |

No reviewer identified a scientific CRITICAL or MAJOR issue, and no reviewer
found that a new large experiment was required.

## Strongest skeptical interpretation

The negative result establishes that the evaluated open-loop, horizon-pooled
controller family did not recover a stable independent benefit from explicit
damage supervision under the tested architecture, checkpoints, models, and
mathematics cohorts. It does not establish that harmful continuation is
intrinsically unlearnable or unusable by every controller. The retrospective
oracle directly observes the next gold-defined transition; it is a frozen 0.5
construct-validity control, not evidence that a recoverable damage-specific
signal exists. Exact matched comparisons are descriptive inversions within the
observed common curve overlap, not frontier-wide causal or population claims.
The final manuscript now states all three boundaries explicitly.

## Repairs made in response

- Moved the secondary common-margin horizon table to the Supplement and restored
  ordinary floats for the primary figure and result tables.
- Reduced the scientific contribution list from six items to four and treated
  packaging as reproducibility support.
- Replaced prominent `accuracy--compute` language with
  `accuracy--generated-output-token` and retained the full-service-cost
  exclusion.
- Replaced `prespecified median target` language with rule-defined targets in
  the observed common overlap.
- Distinguished optimizer-seed brackets from item-clustered intervals in the
  primary captions.
- Stated that oracle magnitudes are specific to the frozen 0.5 perturbation and
  are not coefficient-invariant bounds.
- Labeled ECE descriptive and excluded it from controller ranking.
- Stated that no evaluated learned controller passes the reliability gate;
  adaptive stopping remains disabled, and fixed/full-budget policies are only
  validated operational fallbacks after task- and horizon-specific checks.
- Narrowed the conclusion from an intrinsic predictability claim to failure of
  the evaluated predictor and controller to recover and exploit the signal.
- Reframed the oracle throughout as a retrospective, clairvoyant,
  nondeployable construct-validity/sanity control.
- Clarified that V4 budget-derived features use 1024, V6 adapted features use
  each horizon, and the preference utility deliberately retains 1024.

## Post-repair decision

**Scientific decision: Accept.** The central negative result, denominator
distinctions, exact matched-frontier analysis, correction disclosure,
accounting boundary, Route-B mathematics-only scope, and oracle
nondeployability survive the hostile review. There are no unresolved CRITICAL
or MAJOR scientific issues.

**Submission decision: do not upload yet.** Author identities, affiliations,
corresponding-author details, CRediT roles, funding, competing interests,
repository URL/DOI/licence, AI-declaration approval, and all-author approval
remain the author-controlled gates recorded in `FINAL_SUBMISSION_GATE.md`.
