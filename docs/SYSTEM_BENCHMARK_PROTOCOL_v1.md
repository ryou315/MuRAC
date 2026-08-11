# MuRAC integrated systems benchmark protocol v1

**Frozen before any integrated benchmark request:** 2026-08-04
**Policy status:** additional known-results systems study using the accepted v3
controllers without retuning.

## Question and scope

The benchmark tests whether policy-level token differences translate into
end-to-end latency, throughput, peak allocated GPU memory, and measured board
energy once checkpoint features and controllers execute inside generation. It
does not re-estimate external accuracy and cannot repair the missing GPQA or
external damage-attribution gates.

## Frozen request set and decoding

- Source: the immutable MATH-500 trajectory manifest, used only to recover the
  public question and prompt text.
- Selection: one seed-0 row per item, ordered by
  `sha256("murac-systems-v1\\0" + item_id)`; the first 24 are measured and the
  next one is warmup-only. Outcomes do not enter selection.
- Models and revisions: the exact Qwen3-8B and
  DeepSeek-R1-Distill-Llama-8B revisions used in v3.
- Reasoning: temperature 0.6, top-p 0.95, seed 0, checkpoints 128/256/512/1024,
  and a 1,024-token maximum.
- Finalization: the frozen deterministic prompt, seed 314159, and at most 32
  tokens. Finalization time and tokens are charged.

## Frozen policies

The method order is fixed as: fixed 512, MuRAC, Re-FORC, LYNX, fixed 1024.
MuRAC uses v3 weights and margins 0.10 (Qwen) or 0.30 (DeepSeek). Re-FORC uses
cost 0.8. LYNX uses the already selected confidence-0.8 threshold: 0.54919964
for Qwen and 0.89638209 for DeepSeek. No systems result may change a policy,
threshold, request, or exclusion.

## Integrated implementation contract

- Reasoning is decoded token by token with `past_key_values` retained across
  checkpoints. No prefix is re-prefilled after a CONTINUE decision.
- Learned policies request live hidden states. MuRAC additionally constructs
  all 13 scalar inputs from the current prefix; its budget scalars divide by
  the configured 1,024-token ceiling.
- Forced finalization is a new chat intervention and is therefore prefetched
  from its full rendered input, exactly as in the scientific evaluation.
- The ledger separates prefill, decode, finalization, feature construction,
  host transfer, controller, residual synchronization/cache work, and queueing.
  Cache preservation and rebuild count are audited per request.
- Prefix hashes at every common checkpoint must agree across policies for the
  same item; otherwise the run fails.

## Load regimes and hardware

- Batch 1: one persistent model replica on one RTX 5090.
- Concurrent load: four persistent replicas on four separate RTX 5090 GPUs,
  with 24 requests assigned round-robin. This is explicitly replica-serving
  concurrency, not four simultaneous requests inside one GPU.
- Qwen uses GPUs 0--3 and DeepSeek GPUs 4--7. The two model jobs may run in
  parallel because they do not share devices.
- Static assignment has no external scheduler, so recorded queue time is zero.
  This limits claims about production queueing.

## Measurement and inference

- Each replica performs one excluded warmup request per policy.
- CUDA synchronization brackets measured components and the complete request.
- Peak allocated GPU memory includes resident model and policy weights.
- NVML board power is sampled every 20 ms and integrated without subtracting an
  idle baseline; missing or fewer than two samples invalidate energy for that
  request.
- Report mean and P50/P95/P99 end-to-end latency, throughput, component means,
  peak memory, total tokens, and mean energy. Latency and mean-energy estimates
  receive 10,000-resample item bootstrap intervals. P99 is descriptive because
  only 24 requests are measured.
- A method block with failed requests, non-preserved cache, any cache rebuild,
  mismatched common-prefix hashes, dirty source provenance, or incomplete
  energy samples is rejected rather than partially reported.

## Interpretation boundary

The benchmark can support hardware-specific statements for this two-model,
24-item, RTX-5090 replica-serving setup. It cannot establish cloud cost,
same-GPU dynamic batching, scheduler queueing, or platform-general speedups.
