# MuRAC architecture ablation protocol v1

**Frozen before execution:** 2026-08-05

## Purpose and status

The author-supplied implementation plan requires a last-layer-only ablation.
The primary v3, integrated-systems, and external damage-attribution outcomes
are already known. This extension therefore supplies a missing development
diagnostic; it is not a new confirmatory test and cannot change a primary
operating point or repair the unavailable GPQA study.

## Frozen comparison

The comparison uses the Qwen3-8B development trajectories, repeated-
continuation labels, causal v3 feature arrays, item split, seed, optimizer,
epoch budget, loss weights, and validation replay grid already used by the
accepted v3 ablation matrix. It runs one additional cell:

```text
last-layer-only
```

The cell changes only `controller.layer_pooling` from learned attention over
the four relative depths to the final relative depth. It still uses the same
last-token, recent-mean, and recent-standard-deviation summary at that depth,
the same scalar branch, GRU history, heads, and training objective.

## Outputs and interpretation

The runner writes resolved training/evaluation configurations, controller
weights, a training report, row-level development replay, and a one-cell
ablation report under `artifacts/architecture-ablation-v1`. Accuracy, total
tokens, flip metrics, and the development-selected stop margin are reported.
The comparison is descriptive because the development outcomes are used for
margin selection and the study was added after external results were known.

No final-test trajectory is loaded, no existing artifact is overwritten, and
no primary manuscript comparison family is changed.
