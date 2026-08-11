# MuRAC V6 Revision Manifest

**Revision namespace:** `reviewer_v6`

**Manifest opened:** 2026-08-10 (Asia/Shanghai)

**Starting branch:** `lz/murac-reviewer-v6-final-20260810`

**Frozen V5 starting commit:** `b57c5903ac7aac41c677551e25c575e6cdc4ee60`

**Frozen V5 commit time:** 2026-08-10T01:20:16+08:00

**Frozen V5 commit subject:** `Normalize manuscript source line endings`

This manifest was opened before any V6 outcome analysis or manuscript result
rewrite. Sealed V5 result directories and compact evidence files are immutable
inputs: V6 experiments must write only to new `reviewer_v6` namespaces.
Reader-facing documentation and source comments may receive terminology-only
corrections, with the frozen starting commit preserving their historical form.
Historical result artifacts are not deleted or overwritten.

## 1. Frozen V5 evidence seal

The accepted V5 compact result ledger is
`paper/source_data/current/reviewer_v5/SHA256SUMS.txt`; its SHA-256 is:

```text
0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7
```

All 27 ledger entries were independently rehashed before the V6 branch was
opened and matched. The frozen entries are:

```text
358fbdf135cb5392f0b5374c2d822e059e99182357340842fc2586c92b5c5233  answer_consistency_manifest.yaml
90ac76d522f85327453bfe12bdeaefda37fd74e3e6561675a59c760a3a3bfed3  answer_consistency_orchestration_summary.json
d04a9586301199faa2314520fc43d3a4b6d7b77f311b1eb0de626c90c7899c86  answer_consistency_report.json
c9d166f350e2c08ce4d717e6477dbe1131a5c5f7dac6b8a787a9f1cf8b82a0b0  answer_consistency_start_gate.json
3a1bc4ecaf3a11f6cc9251349d0886e9567a0e8f6cc3762e65d44a0edcd99a92  confirmation_per_seed.csv
5f1e1e059857067164c5e4500eaea32379e4c7456e38d311bfaf19d703e3bb17  confirmation_report.json
841f97fea08686e27fdab93285b170637526102e0c3ea2ca5a933d65420da1cf  confirmation_summary.txt
55ddb00328afce6d773f9cb7381c2a77ecacc2a72b824e9d3aed0de71dde071e  long_budget_exploitability.csv
89b5f9da31ce6a1eadb9dae492a3362fa16b43bdd7d9f0186ebf643b6627c7e2  long_budget_manifest.yaml
fde50c49bf519d55b5b2472cc3e9743df089f9370919d1d1657aaa0c0ce79c11  long_budget_orchestration_summary.json
7575b7d2dbcbe29d570b4fcddf8e83852d5cf753befafd4e3c5a11210949e135  long_budget_predictability.csv
6a23a60807cde5d320d342bfcd727ed7a36997a3bc4014003065e578137a4096  long_budget_replay_summary.json
1e574e67deb0c989f3e6e9a08dab5c1c156d977fcebfbfa99e88e93d435bf465  long_budget_report.json
d312f88028921dfaf3439ec36339d42ab4b1e91a99e3afb281025bf2ca68cdd6  long_budget_start_gate.json
de7594afb80bd2bcccc2a50f1e8016ecd5183ac4d98683da4aa60d3db7544619  long_budget_summary.txt
af55fe9ebf64efcfc1bd3a08c0be2eabe40426a39514d1675f41a0d81b6df245  margin_stability_report.json
4bffa2e68c023221cae2b33874a1f551d282d7a1c881482ea27057341ec6db80  reviewer_v5_result_summary.json
ae5c85b0a55468e72134c9ff5a4717470693c3837eaac706b5787836abd2f24e  row_level/ROW_LEVEL_MANIFEST.json
d59ac52d09f6e7cf78f64e7537c428eab293933ce3294fc1ecec7d817cacf2ca  row_level/answer_consistency_decisions.csv
1338e0158d0552362461b01ca1ff5aa7170268454f8363b627dfdcdab5984e71  row_level/answer_consistency_policy_outcomes.csv
f72ae35f9cecfee20a77a6bc936f111d059444588c5da1eba66a62768f7e5cb7  row_level/confirmation_checkpoint_outcomes.csv
20153288d5a950df5bd9a5ee02706e8f528232b0c65e9e05610d1eedac02f611  row_level/confirmation_policy_outcomes.csv
2014201788d175439099364b438d62805e15d68a965157e7065d84d59f99ce20  row_level/long_budget_checkpoint_outcomes.csv
742538ffac1ec3ecfd302ed785aef5340f5e2e6d7edea654069930880a21771e  row_level/long_budget_policy_outcomes.csv
9d800069f84844094c99011aaa20a1b03638a08bd2d3198ce1f61cd8693ce0c7  seed_robustness_per_seed.csv
e30131f238647b28a4fde39e7ac0944e4c2cc8446766f981f6fcf4227fe931f0  seed_robustness_report.json
4e28ffad9d2ce4ea688eb52316da96f7c534317032398f5b3fc38a2643d56142  seed_robustness_summary.txt
```

The authoritative source remains the hash ledger itself. A V6 final gate will
rehash it and all entries again. Any transcription difference in this Markdown
copy must fail against the authoritative ledger rather than alter V5.

## 2. Frozen data and model identities

| Role | Identifier | Frozen revision/configuration |
|---|---|---|
| Controller development | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` |
| Controller development | `EleutherAI/hendrycks_math` | `21a5633873b6a120296cce3e2df9d5550074f4a3` |
| Main evaluation | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`; 500 items |
| Sparse boundary | `allenai/aime-2022-2025` | `73e1eba765ad5847cdb5d1e2e7aaf7b22b585798`; AIME 2024--2025 |
| Base model | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Base model | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `6a6f4aa4197940add57724a7707d069478df56b1` |

Route B excludes the historical GPQA study and all derived empirical reporting
from the current submission namespace. Frozen historical archives remain local
and byte-unchanged.

## 3. Frozen generation and controller protocol

- Generation checkpoints: 128, 256, 512, and 1024 reasoning tokens.
- Long-budget diagnostic checkpoints: 128, 256, 512, 1024, 2048, and 4096;
  report horizons 1024, 2048, and 4096.
- Decoder trajectory seeds: 0 and 1, nested within item.
- Forced-finalization seed: 314159; maximum output 32 tokens.
- Sampling: temperature 0.6 and top-p 0.95.
- Controller-training seeds: 20260804, 20260811, 20260818, 20260825, 20260901.
- Primary controller: two-layer GRU, hidden/input size 128, dropout 0.1,
  30 epochs, batch size 8, learning rate 3e-4, weight decay 1e-4.
- Frozen V5 utility: correctness minus 0.8 times normalized reported
  generated-output tokens minus
  0.5 times the harmful-transition indicator.
- Frozen V5 stop margins: Qwen 0.0; DeepSeek 0.5.
- Accepted V5 seed experiment/training commit:
  `e8fa44d0a5850b535a16f82df3f96c4076d5716d`.
- Accepted long-budget data-collection commit:
  `5a22b59ef643b3af9ef3cf06a40f665bbbfc3b8e`.
- Accepted long-budget replay commit:
  `2945b8acb130673781ef30ac66bb96a0eae06771`.
- Accepted long-budget analysis commit:
  `5261ed85665f2090e67ec21a7028ab3e48a0395c`.
- Accepted seed-robustness analysis commit:
  `3b034f71c45dfbb48af4a7d63d63bca924005fde`.

V6 does not change these V5 facts. Any horizon-adapted model, if feasible, will
be an explicitly new controller and will not be described as V5.

## 4. V6 pre-registered analysis namespace

The repository convention is retained:

```text
configs/experiment/reviewer_v6/
paper/source_data/current/reviewer_v6/
docs/reviewer_major_v6/
artifacts/reports/reviewer_v6/
```

Planned frozen protocol files, to be hashed before outcome analysis, are:

- `configs/experiment/reviewer_v6/oracle_damage_v6.yaml`;
- `configs/experiment/reviewer_v6/matched_frontier_v6.yaml`;
- `configs/experiment/reviewer_v6/utility_sensitivity_v6.yaml`;
- `configs/experiment/reviewer_v6/horizon_adaptation_v6.yaml`;
- `configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml`.

The protocol will predeclare eligible cohorts, exact harmful-continuation
labels, oracle substitution, interpolation and nearest-point rules, clustering
unit, bootstrap seeds/counts, utility coefficients, matching tolerances, and
fail-closed completeness checks. No coefficient or margin may be changed after
V6 outcome inspection.

## 5. Software and hardware environment

Accepted V5/V6 server audit on 2026-08-10:

```text
OS: Linux 5.15.0-94-generic x86_64, glibc 2.39
Python: 3.12.3
PyTorch: 2.11.0+cu130
CUDA runtime reported by PyTorch: 13.0
Transformers: 5.8.0
NumPy: 2.3.5
pandas: 3.0.5
scikit-learn: 1.9.0
SciPy: 1.18.0
PyYAML: 6.0.3
GPU: 8 x NVIDIA GeForce RTX 5090, 32607 MiB each
NVIDIA driver: 595.58.03
```

The base SSH interpreter did not expose `datasets`; experiment commands must
therefore use the same project environment/import path that generated the
accepted artifacts, and every V6 start gate must record the resolved interpreter
and package versions. The local document runtime is Python 3.12.13 on Windows
11; it is used for document/PDF tooling, not as the scientific experiment
environment.

## 6. Protocol and artifact hash ledger

This table is append-only. Hashes are added before the corresponding outcome is
read or after a generated artifact is sealed, as indicated.

| Item | SHA-256 | Gate state |
|---|---|---|
| V5 compact ledger | `0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7` | verified before V6 |
| Oracle-damage protocol | `2bfee0be9dc171c772cce12b140d4c9fc755363013414a69d797c6712ce0c360` | frozen before outcome analysis |
| Matched-frontier protocol | `04f667257673c4ea2d905153bffe72f2c21b6fc0015b279885bf7e926f74d9ab` | frozen before outcome analysis |
| Utility-sensitivity protocol | `476b431a102927255723089329b31ef9e5e7b266060ce78b860bce9ed8b90dd8` | frozen before outcome analysis |
| Horizon-adapted protocol | `18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559` | frozen before base-model generation or outcome analysis |
| Horizon matched-frontier protocol | `9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34` | frozen during generation and before horizon outcome analysis |
| Independent verification re-review contract | `331a238cbf9835b30736317ca2686c6388a73a552550fda119d2d9323f39b270` | frozen before final horizon outcome analysis |
| V6 compact result ledger | `f6f288c28f9759390b1321d84c50126cdafbc0be45269f09e16afdc3adfb4cce` | sealed 80-entry final evidence ledger |

## 7. Non-negotiable interpretation boundaries

- Oracle damage is clairvoyant, retrospective, and diagnostic; it is not a
  deployable policy.
- Same margin is not treated as the same operating point.
- Matching uses only observed overlap; no extrapolation is permitted.
- Items are the clustering/paired unit, decoder seeds remain nested within
  items, and controller-training seeds are summarized separately.
- Zero-shot long-horizon transfer and horizon-adapted training are separate
  estimands.
- Negative and heterogeneous V6 controller results are reported under protocols
  frozen before those outputs. The underlying MATH-500 trajectories and base
  outcomes were known from earlier rounds, so the adapted study is corrective
  robustness on known-results trajectories rather than outcome-independent
  confirmation.
- The oracle denotes retrospective replay headroom from revealing the
  realized gold-defined event; damage specificity and prospective accessibility
  are not established.
- Author identity, CRediT, funding, conflicts, repository DOI, and other
  author-controlled declarations remain
  `AUTHOR INPUT REQUIRED` unless documentary evidence is supplied.
