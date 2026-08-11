# Current paper source data (reviewer-driven v5)

These are the current deterministic generation inputs for the synchronized
paper tree:

- `figure1_method_source.json`, `figure2_checkpoint_dynamics_source.csv`, and
  `figure4_mechanism_source.csv` support the corresponding current figures;
- `all_learned_policy_operating_curves_v5.csv` is the sole canonical 136-point
  Route-B Figure 3/S1--S6 fact source;
- `figure5_systems_source.csv` and `system_paired_comparisons_v4.json` support
  Figure 5;
- `table_main_results.csv`, `table_external_damage_v4.csv`, and
  `aime_sparse_event_bounds_v5.csv` support the current result tables and
  sparse-event reporting;
- `reviewer_v5/` contains the frozen five-training-seed, margin-stability, and
  corrected reports for the prospectively locked confirmation cohort used by
  the revised manuscript.

Every reviewer-v5 report is byte-identical to its frozen analysis output and
has a local SHA-256 manifest. The LaTeX build consumes frozen `.tex` tables and
figure PDFs; these data are included so the current paper has no hidden
generation-source dependency.
