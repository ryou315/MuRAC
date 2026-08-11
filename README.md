# MuRAC

MuRAC is a controlled study of reasoning-time checkpoint control. The central
question is whether explicitly modeling correct-to-incorrect continuation adds
deployable value beyond matched controllers that use the same trajectories,
checkpoint information, token accounting, and utility.

This repository contains the author-attributed Neurocomputing revision source and the
fail-closed analysis pipeline. The reviewer-driven v5 work is additive to the
frozen RR3/v4 record: it does not overwrite earlier artifacts or silently retune
their operating points. The added evidence comprises five controller-training
seeds, frozen-margin sweeps, a prospectively locked 200-item public MATH
confirmation cohort with a disclosed post-outcome gold-scoring correction,
longer-horizon evaluation, and a near-native answer-consistency accounting
study. Reviewer-driven V6 completes retrospective next-transition-oracle,
exact matched-frontier, utility-sensitivity, and horizon-adapted
1024/2048/4096-token experiments. The adapted family uses one prospectively
locked MATH-train development cohort, horizon-specific future-information-free views and
normalizers, five controller-training seeds, and no final-test retuning. It
removes the historical zero-shot coordinate confound without producing a
directionally consistent learned-damage advantage. The V6 controller protocol
was frozen before its outputs, but the underlying MATH-500 trajectories and
base outcomes were known from earlier rounds; this is corrective robustness,
not outcome-independent confirmation. The current execution status and exact protocol hashes are tracked in
`docs/reviewer_major_v6/EXECUTION_TRACKER_V6.md`.

## Quick start

```bash
uv sync --frozen --all-extras
uv run ruff check .
uv run pytest
uv run python -m murac.cli doctor
uv run python -m murac.cli smoke --config configs/experiment/smoke.yaml
```

Formal GPU experiments must use the frozen manifests under
`configs/experiment/reviewer_v5/` or `configs/experiment/reviewer_v6/`, as
applicable. Do not substitute pilot outputs for formal reports, alter a
manifest after its start gate, or bind the analysis scripts to a different
source checkout through `PYTHONPATH`.

## Evidence boundary

- MATH-500 and AIME 2024--2025 remain the frozen primary mathematical tasks.
- The v5 confirmation cohort contains 200 prospectively frozen public MATH test
  items after exact MATH-500 overlap exclusion.
- Route B removes every GPQA empirical claim and result artifact from the
  current submission namespace. Frozen historical archives remain local and
  are excluded from the new submission package.
- The invalid all-zero confirmation score report is quarantined. Corrected
  scoring changed only the post-outcome gold adapter and was verified against
  immutable generation payload hashes.

The machine-readable v5 and V6 manuscript sources are under
`paper/source_data/current/reviewer_v5/` and
`paper/source_data/current/reviewer_v6/`. Large raw formal artifacts remain
outside Git; their manifests, hashes, audit reports, and replay checks belong in
the reproducibility archive. The V6 compact namespace contains exactly 80
ledgered files and no benchmark or generation text.

## Research integrity

- Within each frozen protocol, its final-evaluation outputs are not used for
  feature, threshold, loss-weight, checkpoint, seed, or margin selection. V6
  reuses previously inspected MATH-500 trajectories and states that boundary.
- Existence of harmful continuation, its predictability, and its exploitability
  for control are reported as separate questions.
- The retrospective next-transition oracle and the separate suffix oracle are
  diagnostic controls, not deployable policies. Revealing the realized event
  establishes replay headroom, not prospectively accessible damage-specific
  information.
- Forced-finalization and probe costs are reported under explicit accounting
  rules rather than hidden inside online efficiency results.
- Negative, null, unstable, and corrected findings are retained and disclosed.
- The RR3/v4 and accepted V5 records are immutable and rehashed before the V6
  package is sealed.

See `paper/README.md` for the manuscript build order and
`docs/reviewer_major_v6/SUBMISSION_CHECKLIST_V6.md` for the remaining scientific,
author, and packaging gates.
