# Systems benchmark protocol amendment v1.1

**Frozen before any successful model load or measured request:** 2026-08-04

The first command launched from protocol v1 failed while importing both model
classes. The newly generated lock file had resolved PyTorch 2.13.0 and
Transformers 5.14.1 while the host exposed torchvision 0.26.0 built for the
installed PyTorch 2.11.0 runtime. Importing torchvision therefore failed before
model construction, warmup, or a measured request. Both run groups exited
nonzero and are rejected in full.

This amendment pins PyTorch 2.11.0 and Transformers 5.8.0, the host versions
for which direct imports of `Qwen3ForCausalLM` and `LlamaForCausalLM` pass. No
benchmark item, policy, threshold, method order, metric, device assignment, or
interpretation rule changes. The lock file, amendment, and resulting test suite
must be committed cleanly before the complete batch-1 groups are restarted.
