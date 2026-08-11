# External damage-attribution protocol amendment v1.1

**Frozen before any accepted attribution audit:** 2026-08-05

All eight external replays and both paired comparison reports completed at the
frozen clean evaluation commit. The first audit command then stopped before
checking any variant because its Qwen training-provenance lookup used the new
protocol label `damage-full`, while the already accepted v3 ablation directory
is named `full`. No external row, report, configuration, or statistic was
changed or excluded.

The audit-only repair maps Qwen `damage-full` to the immutable `full` training
directory. All other paths and every frozen invariant remain unchanged. The
accepted audit must still verify the original training commits, evaluation
commit, selected margins, 1,000 paired item/seed identities per cell, unique
method labels, final-test status, and comparison family.
