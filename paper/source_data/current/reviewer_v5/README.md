# Reviewer-driven v5 source data

These files are byte-identical copies of the frozen machine-readable reports
used for the reviewer-driven robustness and untouched-confirmation results.

- `confirmation_report.json` and `confirmation_per_seed.csv` are the corrected
  confirmation analysis. The original all-zero report is invalid and is not a
  scientific source.
- `seed_robustness_report.json` and `seed_robustness_per_seed.csv` support the
  five-controller-training-seed analysis on the original frozen trajectories.
- `margin_stability_report.json` supports the prespecified operating-margin
  diagnostic.
- `long_budget_report.json`, its manifest/start gate, orchestration summaries,
  CSV exports, and text summary support the 1024/2048/4096-token sensitivity
  analysis. The accepted report SHA-256 is
  `1e574e67deb0c989f3e6e9a08dab5c1c156d977fcebfbfa99e88e93d435bf465`.
- `answer_consistency_report.json`, its manifest/start gate, and orchestration
  summary support the 1,000-trajectory near-native feasibility adaptation. The
  accepted report SHA-256 is
  `d04a9586301199faa2314520fc43d3a4b6d7b77f311b1eb0de626c90c7899c86`.

The long-budget fixed-horizon rule uses an exact requested checkpoint when
present and otherwise carries a verified natural terminal state forward. Every
reported exact/carried count closes to the prespecified trajectory denominator.
Existence, predictability, and exploitability are retained as separate report
families; single-class discrimination metrics remain explicitly undefined.

The answer-consistency decision is gold-free and charges every greedy
answer-readout output through the stopping decision. The frozen record declares
the segmentation, model, prompt, horizon, and offline-serving deviations and
sets `equivalence_claim` to `false`.

The confirmation correction changed only gold extraction, correctness, and
derived transition labels. Cohort membership and all generated model payloads
were verified unchanged. See `CONFIRMATION_SCORING_CORRECTION_V5.md` in the
reviewer-major documentation for the complete before/after audit.
