# Frozen Model Registry

| Role | Repository | Revision | Architecture lineage | Access | Status |
|---|---|---|---|---|---|
| Development / primary | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Qwen3 | Open, non-gated | Downloaded; single-GPU hidden-state smoke passed |
| Cross-architecture replication | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `6a6f4aa4197940add57724a7707d069478df56b1` | Llama 3.1, DeepSeek-R1 distilled | Open, non-gated | Downloaded; corrected-tokenizer two-item M1 smoke passed |

The original `DeepSeek-R1-Distill-Qwen-7B` option is removed from the primary two-model design because it would leave both models in the Qwen architecture family. It may appear only as a secondary within-family robustness check after the primary experiment is complete.

For every frozen run, the tokenizer revision equals the repository revision above unless an explicit separate tokenizer hash is recorded. Generation templates and decoding parameters are versioned in the experiment configuration.

### Tokenizer compatibility note

With Transformers 5.8, `AutoTokenizer` selected an incompatible SentencePiece-style decoder for the DeepSeek Llama checkpoint, causing spaces/newlines to disappear and exposing raw byte-level markers during decoding. The runner now executes a whitespace/newline round-trip probe and falls back to `PreTrainedTokenizerFast`, whose byte-level decoder reproduces the input exactly. The original invalid engineering smoke remains under `artifacts/m1/smoke-deepseek-r1-distill-llama-8b`; it is excluded from every analysis.
