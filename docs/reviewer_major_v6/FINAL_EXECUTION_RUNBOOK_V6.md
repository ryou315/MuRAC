# MuRAC reviewer-driven V6 final execution runbook

This runbook applies only after the formal horizon process exits normally. It
does not authorize parameter, cohort, feature, margin, seed, or interpretation
changes. Negative, sparse, heterogeneous, and undefined strict-caliper results
remain publication results.

## 1. Immutable roots and hashes

```text
Formal horizon source: /root/murac-reviewer-v6-horizon-20260810
Formal horizon commit: 54b62083d82754bec2eadf5da38f5ee09000a994
Formal horizon output: /root/murac-reviewer-v6-horizon-results-20260810
Horizon protocol SHA-256: 18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559

Pre-outcome frontier source: /root/murac-reviewer-v6-horizon-frontier-20260810
Pre-outcome frontier commit: 99f6683235cb4f6ebd31f539ce8488f4a2c2d637
Failed-closed first output: /root/murac-reviewer-v6-horizon-frontier-results-20260810
Accepted execution source: /root/murac-reviewer-v6-horizon-frontier-v2-20260811
Accepted execution commit: 61c90d13b646cb6174bdb07f07413fd589d04c89
Accepted output: /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811
Frontier protocol SHA-256: 9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34
```

The formal source, original frozen frontier source, and accepted execution
source must be clean and at the exact commits above. The first frontier run
failed before producing an accepted report because an auxiliary controller-gap
array was passed through a fixed summary interface. Commit `61c90d1` only
narrows that function call to its declared summary arrays and adds a regression
test; the frozen protocol, inputs, models, seeds, margins, matching rules, and
interpretation contract are unchanged. The failed output remains retained.

## 2. Accept the formal horizon orchestration

Require `orchestrator/orchestration_summary.json` to have `status=ok`, the exact
horizon protocol hash, and these exact counts:

```text
collection_results: 16
feature_results: 16
reliability_results: 16
training_results: 60
margin_results: 6
evaluation_results: 60
expected_controller_units: 60
base_model_generation_invoked: true
final_test_margin_calibration_invoked: false
```

Require six development and six final causal views. Every final view must have
500 items and 1,000 trajectories; every future-information-removal flag must be
true. Then run the analysis from the unchanged formal source:

```bash
cd /root/murac-reviewer-v6-horizon-20260810
PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/analyze_horizon_adaptation_v6.py \
  --manifest configs/experiment/reviewer_v6/horizon_adaptation_v6.yaml \
  --output-root /root/murac-reviewer-v6-horizon-results-20260810 \
  --report-dir /root/murac-reviewer-v6-horizon-results-20260810/analysis
```

The accepted report must have `status=ok`, exactly six model/horizon jobs, 500
items, 1,000 trajectories, and five frozen training seeds per job. Do not read
or quote any numerical outcome before these gates pass.

## 3. Run the pre-frozen horizon matched-frontier supplement

This is controller-only scoring. It must not invoke either base language model.
Run all 30 model/horizon/training-seed units from the accepted execution commit:

```bash
cd /root/murac-reviewer-v6-horizon-frontier-v2-20260811
PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/orchestrate_horizon_frontier_v6.py \
  --protocol configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml \
  --protocol-sha256 9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34 \
  --horizon-root /root/murac-reviewer-v6-horizon-results-20260810 \
  --output-root /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811/score-replays \
  --gpu-devices 0,1,2,3,4,5,6,7

PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/analyze_horizon_frontier_v6.py \
  --protocol configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml \
  --protocol-sha256 9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34 \
  --score-root /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811/score-replays \
  --output-root /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811/analysis
```

Require 30 completed units, 500 items and 1,000 trajectories per unit, exact
observed gap enumeration, no interpolation or extrapolation, and
`base_model_generation_invoked=false`. A strict-caliper miss is `N/A`; never
replace it with the nearest unmatched point.

## 4. Compact import and source-data seal

Use the fail-closed importers from the current integration branch. The horizon
import admits exactly 14 files plus its generated import manifest. The frontier
import admits exactly nine files plus its generated import manifest.

```bash
PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/import_horizon_adaptation_v6.py \
  --artifact-root /root/murac-reviewer-v6-horizon-results-20260810 \
  --manifest configs/experiment/reviewer_v6/horizon_adaptation_v6.yaml \
  --destination /root/murac-reviewer-v6-horizon-compact-20260810

PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/import_horizon_frontier_v6.py \
  --protocol configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml \
  --score-root /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811/score-replays \
  --analysis-root /root/murac-reviewer-v6-horizon-frontier-results-v2-20260811/analysis \
  --destination /root/murac-reviewer-v6-horizon-frontier-compact-v2-20260811
```

Download only those compact directories. Re-run both validators locally before
moving them atomically to:

```text
paper/source_data/current/reviewer_v6/horizon_adaptation
paper/source_data/current/reviewer_v6/horizon_matched_frontier
```

Then regenerate the three existing V6 tables, build the horizon-adapted table,
and seal the final reviewer-V6 source ledger from the current integration
commit:

```bash
PYTHONPATH=src:. python scripts/build_reviewer_v6_tables.py --repo-root .
PYTHONPATH=src:. python scripts/build_reviewer_v6_source_hashes.py \
  --root paper/source_data/current/reviewer_v6
```

The four expected table outputs are
`table_oracle_matched_v6.tex`, `table_oracle_operating_metrics_v6.tex`,
`table_utility_sensitivity_v6.tex`, and `table_horizon_adapted_v6.tex`. The
ledger must contain exactly 80 entries and exactly match the actual file tree.
Rehash the 27-entry reviewer-V5 ledger before and after this operation; its
ledger SHA-256 must remain
`0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7`.

## 5. Evidence-led manuscript integration

Report separately:

1. fixed-horizon base-model accuracy and harmful-event prevalence;
2. damage-head predictability, emphasizing AUPRC under imbalance;
3. raw full and damage-disabled operating points across five seeds;
4. common-margin full-minus-disabled effects;
5. strict matched-token and matched-accuracy effects;
6. Pareto contribution or non-contribution;
7. historical V5 zero-shot transfer versus new horizon-adapted training.

Do not pool decoder seeds, items, controller-training seeds, horizons, or models.
Do not turn a confidence interval spanning zero into evidence of equivalence.
Do not describe an undefined sparse-event metric as zero. Revise the Abstract,
Results, Discussion, Conclusion, Supplement, revision report, cover letter,
highlights, metadata, and tracker only after the accepted reports are available.

GPQA Route B is complete. Author identity, CRediT, funding, COI, repository
DOI/version/licence, article type, and sign-off remain author gates.

## 6. Final validation and packaging

At the final clean commit:

1. run Ruff and the complete pytest suite on the server;
2. run all scientific, artifact, metadata, citation, claim, credential, and
   restricted-content validators;
3. compile main and supplement from a clean clone and require resolved
   references;
4. render and inspect every PDF page;
5. rebuild and visually inspect the cover-letter and highlights DOCX files;
6. run the independent academic-paper-reviewer re-review and repair actionable
   findings;
7. complete `FINAL_V6_REVISION_REPORT.md` with sections A--J and status
   `SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED`;
8. generate the final submission ZIP, source ZIP, complete Git bundle, manifest,
   and SHA-256 sidecars;
9. run the independent package verifier without `--allow-smoke` and recheck the
   frozen RR3 ZIP/bundle hashes.

Use the directly revalidated immutable RR3 inputs on the server; do not search
for or substitute a newer package at seal time:

```bash
RR3_ZIP=/root/MuRAC_Neurocomputing_Submission_Package_REREVIEW3_REVISION_2026-08-08.zip
RR3_BUNDLE=/root/MuRAC_REREVIEW3_2026-08-08.bundle
sha256sum "$RR3_ZIP" "$RR3_BUNDLE"
git -C "$SOURCE_REPO" bundle verify "$RR3_BUNDLE"

PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/assemble_submission_package_v6.py \
  --rr3-zip "$RR3_ZIP" \
  --rr3-bundle "$RR3_BUNDLE" \
  --source-repo "$SOURCE_REPO" \
  --main-pdf "$MAIN_PDF" \
  --supplement-pdf "$SUPPLEMENT_PDF" \
  --output-root "$PACKAGE_ROOT" \
  --outer-zip "$OUTER_ZIP"

PYTHONPATH=src:. /root/murac/.venv/bin/python \
  scripts/verify_submission_package_v6.py \
  --outer-zip "$OUTER_ZIP" \
  --sidecar "${OUTER_ZIP}.sha256" \
  --report "$PACKAGE_VERIFY_REPORT"
```

Before the block, bind `SOURCE_REPO`, `MAIN_PDF`, `SUPPLEMENT_PDF`,
`PACKAGE_ROOT`, `OUTER_ZIP`, and `PACKAGE_VERIFY_REPORT` to resolved absolute
paths. The expected RR3 hashes are
`f5fe0968d8d2604bd6cf7b64bf5f3ed0c5393b38180c21da0cc2d233611f8ed7`
and `cec5809079a75f11810c6138947e532f60c24c30f2bdda5e2945b88cf76d5ae1`.
The final verifier command intentionally omits `--allow-smoke`.

The final report in step 7 must contain these exact headings:

```text
## A. Executive summary
## B. Oracle damage findings
## C. Matched-frontier findings
## D. Long-horizon adapted results
## E. Utility sensitivity
## F. Manuscript corrections
## G. GPQA status
## H. Claim changes
## I. Validation results
## J. Remaining reviewer risks
```

It must reproduce all five frozen V6 protocol SHA-256 values, identify the
supported interpretation as retrospective oracle headroom, and answer these seven questions
explicitly:

```text
Question 1: Does harmful continuation exist?
Question 2: Does it persist beyond the original 1024-token regime?
Question 3: Can it be predicted prospectively?
Question 4: Does learned damage information improve the matched accuracy--compute frontier?
Question 5: Would perfect damage information improve that frontier?
Question 6: Are conclusions stable across controller-training seeds?
Question 7: Which findings generalize, and which remain horizon/model/protocol dependent?
```

Section G must record `ROUTE B COMPLETE` and confirm that no GPQA empirical
reporting is present in the submission namespace. The remaining author-only
metadata gates stay `AUTHOR INPUT REQUIRED`. Section H must separately label
`claims strengthened`, `claims weakened`, `claims removed`, and
`claims newly supported`. These are fail-closed content gates, not optional
reporting style.

The goal is complete only when all non-author gates pass and the package is
independently reproducible. Open author-controlled fields are preserved, never
invented.
