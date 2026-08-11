# Reviewer-v5 safe row-level outcomes

This directory contains only redistributable, derived numerical outcomes used
to audit the reviewer-v5 analyses. It deliberately excludes benchmark text,
gold answers, prompts, generated reasoning, final answers, token IDs, hidden
states, and model weights.

`ROW_LEVEL_MANIFEST.json` records the source hashes, output hashes, byte sizes,
and exact row counts. The six CSV files contain 146,642 rows in total:

- checkpoint outcomes for the four long-budget jobs and two corrected public
  MATH confirmation jobs;
- replay-policy outcomes for every frozen method, variant, and training seed;
- rule-faithful Answer Consistency policy outcomes and stopping decisions.

The rows permit independent recomputation of the reported paired comparisons,
bootstrap summaries, stopping outcomes, and generated-output-token ledger. They
do not permit regeneration of upstream language-model trajectories, measurement
of unrecorded prompt/prefill or KV-cache costs, or reproduction of gated GPQA
content. Run `scripts/build_reviewer_v5_source_hashes.py` from the repository
root to rebuild the encompassing source-data ledger.
