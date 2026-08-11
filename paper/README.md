# MuRAC manuscript build

This directory contains the author-attributed, editable Neurocomputing submission
source. The manuscript asks whether explicit harmful-continuation modeling adds
independent checkpoint-control value under matched trajectories, information,
token accounting, and utility. It separates three claims that must not be
collapsed: harmful continuation can exist, can be predicted, and can be
exploited beneficially by a controller.

The reviewer-driven v5 evidence is additive to the frozen RR3/v4 record. Earlier
artifacts are never overwritten or retuned. Completed v5 evidence includes the
five-training-seed analysis, frozen-margin stability analysis, and the
prospectively locked 200-item public MATH confirmation analysis with a
disclosed post-outcome gold-scoring correction. The accepted formal
long-budget report is integrated after collection, replay, provenance, count,
schema, and hash gates passed. The near-native answer-consistency report is also
integrated after its 1,000 trajectories, five-shard accounting, cumulative
probe-token identity, provenance hashes, and non-equivalence declaration passed
the same fail-closed acceptance process. V6 completes retrospective
next-transition-oracle, exact matched-frontier, utility-sensitivity, and
horizon-adaptation analyses, including a separately frozen controller-only
matched-frontier replay at 1024/2048/4096, without changing the accepted V5
evidence. All six adapted model--horizon jobs contain 500 final-test items,
1,000 trajectories, and five controller-training seeds; every matched-token and
matched-accuracy comparison is defined without interpolation or extrapolation.
The V6 controller protocol was frozen before its outputs, but the reused frozen
MATH-500 trajectories and base outcomes were known from earlier rounds; the
adapted family is a corrective robustness study rather than outcome-independent
confirmation.
Current status is recorded in
`../docs/reviewer_major_v6/EXECUTION_TRACKER_V6.md`.

Route B is implemented in the current submission namespace: no GPQA empirical
claim, row, table, macro, figure panel, or source-data artifact is included.
Frozen historical archives remain outside the submission package and are not
modified by the current build.

## Evidence layout

- `source_data/current/`: current manuscript table and figure sources.
- `source_data/current/reviewer_v5/`: machine-readable v5 reports, per-seed
  summaries, safe row-level derived outcomes, README files, and SHA-256
  manifests.
- `source_data/current/reviewer_v6/`: accepted compact V6 protocol records,
  machine reports, safe derived summaries, and its SHA-256 manifest.
- `tables/`: LaTeX tables included by the main manuscript or supplement.
- `figures/`: editable SVG/PDF plus TIFF/PNG exports and their CSV/JSON sources.
- `legacy/`: superseded authoring and review records excluded from the current
  build graph.

Large raw formal artifacts remain outside Git. The checked-in safe row-level
exports contain no benchmark or generation text. Every manuscript number must
trace to a frozen report or generated source-data file; pilot logs are not
publication evidence.

## Fail-closed build order

1. Verify source commit, manifest hashes, cohort hashes, and start-gate records.
2. Audit merged trajectories/features and frozen controller identities.
3. Run exact replays before accepting each formal report.
4. Require report status `ok` and validate all declared counts and hashes.
5. Copy only accepted machine reports into `source_data/current/reviewer_v5/`
   and regenerate its SHA-256 manifest.
6. Rebuild tables, macros, figures, and highlights from accepted sources.
7. Compile main and supplementary PDFs from a clean source snapshot.
8. Run page-by-page visual QA, hostile-claim search, citation audit, credential
   scan, and restricted-content scan before packaging.

From the repository root, the principal build entry points are:

```bash
python scripts/build_manuscript_tables.py \
  --artifact-root artifacts/corrective-v3/evaluation
python scripts/plot_manuscript_figures.py \
  --artifact-root artifacts/corrective-v3/evaluation \
  --trajectory-root artifacts/final \
  --legacy-policy-root artifacts/final \
  --ablation-report artifacts/corrective-v3/ablation-matrix-qwen3-8b/ablation_matrix_report.json \
  --figures all
python scripts/plot_long_budget_reliability_v5.py \
  --report paper/source_data/current/reviewer_v5/long_budget_report.json \
  --source-csv paper/figures/supplement_long_budget_reliability_source.csv \
  --output-prefix paper/figures/supplement_long_budget_reliability
python scripts/build_reviewer_v5_result_tables.py \
  --long-manifest paper/source_data/current/reviewer_v5/long_budget_manifest.yaml \
  --long-report paper/source_data/current/reviewer_v5/long_budget_report.json \
  --near-native-report paper/source_data/current/reviewer_v5/answer_consistency_report.json \
  --output-dir paper/tables \
  --summary-path paper/source_data/current/reviewer_v5/reviewer_v5_result_summary.json
python scripts/build_reviewer_v5_source_hashes.py \
  --root paper/source_data/current/reviewer_v5
python scripts/build_reviewer_v6_tables.py --repo-root .
python scripts/build_reviewer_v6_source_hashes.py \
  --root paper/source_data/current/reviewer_v6
python scripts/build_highlights_docx.py
```

The figure workflows use Python/matplotlib and emit editable SVG/PDF,
publication raster exports, and CSV/JSON source data. The long-budget
reliability figure contains only exact report-derived bins and retains all five
controller-training seeds. Generated numerical tables and `result_macros.tex`
must not be hand-edited to disagree with their accepted reports.

## Compile

Compile from this directory with Elsevier's `elsarticle` class and BibTeX:

```bash
tectonic -X compile main.tex
tectonic -X compile supplement.tex
```

`highlights.docx` is the standalone editable upload generated from
`highlights.txt`. The builder rejects fewer than three or more than five items,
items longer than 85 characters, fake text bullets, unsynchronized author
metadata, and decorative title borders.

The author order, affiliations, email addresses, ORCID iDs, equal-contribution
note, corresponding-author designation, and cover-letter signatory are now
integrated. The official Chalmers correspondence address, institutional
switchboard, and author-supplied AI manuscript-preparation purpose are also
integrated. Before portal upload, the authors must complete the remaining
fields listed in `../AUTHOR_INPUT_REQUIRED.md`: repository DOI/version/license,
ethics/acknowledgement confirmation, final AI-declaration and all-author
approval, and the publication/open-access route.
