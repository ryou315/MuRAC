# M3 Controller End-to-End Smoke Report

**Date:** 2026-08-04  
**Model features:** Qwen3-8B, 72 training-derived GSM8K items  
**Examples:** 288 checkpoints (61 train trajectories, 11 validation trajectories)  
**Status:** engineering smoke only; prohibited as scientific evidence

## Pipeline verified

The eight feature shards completed without loss and merged to 288 checkpoint records. Each record contains pooled hidden states from four relative transformer depths (`25%`, `50%`, `75%`, `100%`) plus 13 online scalar features. The merged artifact hash and all eight source hashes were recorded.

The binary recurrent controller then completed 20 epochs and wrote an atomic best checkpoint, scalar normalizer, training history and validation report. The best validation loss occurred at epoch 12. Its validation action balanced accuracy was 77.3%; the validation damage AUPRC was 1.0 with only two positive events (6.1% prevalence).

## Interpretation

This run establishes only that the following implementation path is executable:

```text
frozen trajectories -> multi-layer/scalar features -> trajectory split
-> normalized recurrent controller -> multi-task loss -> best-checkpoint report
```

The apparent validation metrics are statistically meaningless because the split contains only 11 items/trajectories, two validation damage events, labels from one realized future, and no external test data. They must not appear as performance evidence in the paper.

The next scientific run must replace realized labels with repeated-continuation empirical expectations, enlarge item-level training/validation data, and evaluate a frozen policy against direct baselines.

