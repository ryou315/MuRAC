# Draft cover letter - Neurocomputing

> **AUTHOR INPUT REQUIRED BEFORE UPLOAD:** add the public repository release
> record, confirm the article type shown by the live portal, and confirm
> originality/exclusive submission. The author names,
> order, affiliations, emails, ORCID iDs, equal-contribution note, and
> corresponding-author designation below were supplied by the author on
> 11 August 2026.

11 August 2026

Dear Editor,

Please consider our manuscript, “Does Modeling Harmful Continuation
Improve Reasoning-Time Control? A Controlled Study in Mathematical Reasoning
Models,” for publication in *Neurocomputing*.

The manuscript tests a narrow but consequential question for adaptive neural
inference: does explicitly predicting a correct-to-incorrect transition add
control value beyond matched checkpoint controllers that receive the same
trajectories, online information, token accounting, and utility? MuRAC provides
the controlled intervention. The study separates three claims that are often
conflated—whether harmful continuation exists, whether it is predictable, and
whether a deployed controller can exploit that prediction beneficially.

The evidence spans two open-weight 8B model lineages, MATH-500, AIME 2024–2025,
five controller-training
seeds, frozen-margin sweeps, a prospectively locked 200-item public MATH
confirmation cohort, a retrospective next-transition oracle, exact matched
frontiers, and a separately trained 1024/2048/4096-token controller family.
Harmful continuation is measurable and reappears on the locked confirmation
cohort, whose post-outcome gold-scoring correction is disclosed. We report the
resulting model-, seed-, margin-, horizon-, and preference-dependent boundaries
rather than claim uniform superiority.

The horizon-adapted study removes the earlier zero-shot feature-coordinate
confound. It uses one prospectively locked MATH-train development cohort,
horizon-specific future-information-free views and normalizers, and no final-test retuning. From
1024 to 4096 tokens, MATH-500 carry-forward full-horizon accuracy rises from
53.6% to 67.2% for Qwen and from 47.3% to 61.2% for DeepSeek, while harmful
continuation persists. Trajectory-level harmful-continuation incidence ranges
from 7.3% to 16.1%, while adjacent-transition harmful-event prevalence remains
2.43% to 3.54%. Damage AUPRC means range from 0.059 to 0.150 in this rare-event
regime. At exact matched-token targets, learned
full-minus-disabled accuracy means range from -1.46 to +0.50 percentage points;
at matched accuracy, every seed range for the token contrast spans both signs.
Both controllers contribute exact nondominated points in every panel, so the
curves cross without a stable learned-damage advantage.
The V6 controller outputs were unseen at protocol freeze, but the underlying
MATH-500 trajectories and base outcomes were known from earlier rounds; this is
a preregistered corrective robustness study, not outcome-independent confirmation.

The retrospective oracle supplies the in-domain positive control. At the
rule-defined median matched-token target within the observed common overlap it improves accuracy by 2.50 to 3.40 percentage points in
every training seed and model-by-cohort cell, and at matched accuracy it reduces
generated-output tokens in every seed. This demonstrates construct-validity
separation under a frozen retrospective 0.5 control; it does not establish that
damage-specific information is prospectively accessible, distinct from generic
privileged outcome knowledge, or recoverable by a learned controller. The tested
predictor and action-value integration do not recover the oracle direction
consistently, and the oracle is explicitly nondeployable.
Frozen scalar utility can favor the learned controller in some cells when token
savings outweigh accuracy loss, but the ordering changes with the declared
token-cost coefficient and is not presented as a quality-preserving result.

A prospectively frozen rule-faithful Answer Consistency adaptation provides a complementary
baseline boundary. Its three-answer agreement threshold fired on 99.5% of
trajectories, yet accuracy was 25.1% and premature-stop errors occurred on
32.9%, compared with 2.3% of trajectories on which stopping prevented
full-budget damage. We charge every generated answer-readout output token and state the model,
prompt, segmentation, horizon, and serving deviations explicitly; the result is
not presented as an absolute reproduction of the published native system. Probe
input/prefill tokens, caching effects, and online latency are not measured, so
the ledger is not presented as complete service cost.

The submission also makes its limitations auditable. It distinguishes
item-clustered decoder uncertainty from controller-training uncertainty,
retains frozen margins despite unfavorable hindsight, quarantines an invalid
all-zero confirmation scoring report, and discloses that the corrected pass
changed only post-outcome gold extraction and scoring while generation payloads
remained hash-identical. GPQA Route B is implemented: no GPQA empirical claim,
number, table, figure panel, or current source-data artifact is included in the
submission namespace.

We believe the work fits *Neurocomputing* because it contributes and audits a
learned sequential controller, repeated-continuation supervision, matched
mechanism interventions, and deployability-focused evaluation of neural
reasoning systems. The submission package contains the author-attributed editable
manuscript, supplementary material, highlights, editable figures, source data,
and a reproducibility archive.

Every author has approved the manuscript, authorship, ethics, acknowledgements,
funding, competing-interest, AI-assistance declaration, and submission. The
authors selected the subscription publication route. Before upload, the
corresponding author must still confirm that the manuscript is original and is
not under consideration elsewhere, and insert the final public repository
release record and licence details.

Thank you for your consideration.

Sincerely,

Zhuo Chen

Chalmers University of Technology

SE-412 96 Gothenburg

Sweden

zhuoc@chalmers.se

Telephone: +46 31 772 10 00 (Chalmers switchboard)
