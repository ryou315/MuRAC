# Frozen Dataset Registry and Leakage Boundary

| Role | Repository | Revision | Source split | MuRAC split | Scope |
|---|---|---|---|---|---|
| Development | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `train` | Stable item-hash train/validation/internal-test | Controller fitting, calibration and development evaluation only |
| Development replication | `EleutherAI/hendrycks_math` | `21a5633873b6a120296cce3e2df9d5550074f4a3` | `train` | Stable item-hash train/validation/internal-test | Optional controller-training replication |
| Frozen final evaluation | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test` | `final_test` | All 500 items |
| Frozen final evaluation | `allenai/aime-2022-2025` | `73e1eba765ad5847cdb5d1e2e7aaf7b22b585798` | `train` | `final_test` | Years 2024 and 2025 only (60 items) |
| Frozen final evaluation (gated) | `Idavidrein/gpqa` | `633f5ee89ab8ad4522a9f850766b73f62147ffdd` | `train`, config `gpqa_diamond` | `final_test` | Expected 198 items; execution requires authorized access |

The source split name is a property of the upstream repository and does not
determine its role in MuRAC. In particular, the AIME repository stores public
competition questions in a split named `train`; MuRAC's registry marks the
selected 2024/2025 questions as evaluation-only and assigns every item to
`final_test`.

## Enforcement

- Evaluation-only repositories cannot be loaded through
  `load_training_items`.
- M1 final-test configurations must explicitly set `selection: final_test`.
- Metadata filters are applied before any item limit.
- Every output records the frozen repository revision and task metadata needed
  for subject/year stratification.
- No threshold, loss weight, architecture choice, checkpoint schedule or
  fallback is selected from final-test outcomes.

## GPQA Diamond status

GPQA Diamond is registered with a pinned official revision, deterministic
option permutation, task-specific prompts, and strict A--D scoring. The
historical use record dated 2026-08-05 reports 198 rows at the pinned revision,
but repository provenance is not documentary proof of authorization. The
original access grant/terms/date or signed institutional confirmation remains
an author submission gate. A
pre-generation structural check found two official rows with one duplicated
distractor each. No model was loaded and no trajectory was produced. Protocol
amendment v1.1 preserves those official final fields verbatim, permutes source
slots deterministically, and continues to fail closed on empty options or a
correct answer duplicated as a distractor. Raw benchmark content remains
restricted and must not enter the public reproducibility archive.

The first source-compatible generation attempt was subsequently quarantined
because unconstrained forced finalization produced an explicit A--D choice at
only 45.5% of Qwen and 17.9% of DeepSeek checkpoint records. Amendment v1.2
replaces that technically invalid free-text readout with deterministic
single-token decoding constrained to A--D. The failure was detected from answer
format alone before any correctness or policy metric was inspected.
