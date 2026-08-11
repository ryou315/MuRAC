# Systems benchmark protocol amendment v1.2

**Frozen before any accepted systems artifact:** 2026-08-04

After the v1.1 runtime repair, both batch-1 groups loaded their base models and
executed the fixed-512 block, but failed on the first learned-policy warmup. Live
hidden tensors remained BF16, whereas the frozen controller/probe weights are
FP32. The offline feature path had converted stored float16 arrays to float32;
the integrated path omitted that explicit boundary. No worker wrote request
rows or a systems report, so both groups and all in-memory fixed-512 timings are
rejected.

The repair converts the stacked checkpoint hidden tensor to FP32 immediately
before any learned policy. It changes neither generation, checkpoint features,
weights, thresholds, requests, metrics, nor the FP32 computation already used
by the accepted offline evaluation. Unit tests, a one-item-per-policy excluded
integration smoke, and a clean commit are required before both full batch-1
groups restart from their first policy.
