# Reviewer-driven V6 source data

This additive namespace contains accepted V6 diagnostic and sensitivity
outputs. It does not modify the frozen `reviewer_v5/` ledger.

- `oracle_damage/` contains the accepted start gate, orchestration summary,
  per-model/cohort/training-seed oracle reports, and input/output seals. Large
  checkpoint-score and operating-point files remain in the external formal
  artifact root; the compact archive contains no benchmark or generation text.
- `matched_frontier/` contains exact matched-token and matched-accuracy
  summaries, the Pareto report, the full report, input/output hashes, and the
  gzip-compressed text-free row-level policy outcomes.
- `utility_sensitivity/` contains the frozen-margin and post-hoc frozen-grid
  sensitivity outputs for token-cost coefficients 0.2, 0.4, 0.6, and 0.8.
- `horizon_adaptation/` is populated only after the prospectively frozen
  horizon-specific experiment completes and passes its start-gate, count,
  causal-view, training, margin, and final-test replay checks.
- `horizon_matched_frontier/` is populated only after the completed
  horizon-adapted controllers pass a separate controller-only exact-gap replay.
  It reports matched-token, matched-accuracy, and Pareto results without new
  base-model generation, interpolation, extrapolation, or test-set calibration;
  failed strict-caliper matches remain explicitly undefined.

The primary oracle is retrospective and clairvoyant. It uses the same-seed
damage-disabled action values and subtracts the frozen damage penalty from a
valid adjacent CONTINUE action exactly when the realized next transition is
correct-to-incorrect. It is a positive control for exploitable information,
not a deployable method. Exact curve matching uses observed deterministic
points only; interpolation and extrapolation are forbidden.

`SHA256SUMS.txt` is generated only after every accepted V6 result has been
copied and the final source-data namespace is sealed.
