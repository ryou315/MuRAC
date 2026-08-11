# Verification Review Report

## Decision

Accept

This is the post-repair scientific, source-verification, and manuscript-layout
decision. The author selected deterministic Route B: all GPQA empirical
reporting and derived GPQA submission artifacts were removed. GPQA
authorization is therefore no longer a submission gate. Final delivery remains
fail-closed on the external, post-seal, non-smoke package verifier, while
author-controlled metadata and declarations remain upload gates.

## Revision Response Checklist

| ID | Status | Independent verification |
|---|---|---|
| R1 | FULLY_ADDRESSED | Accuracy, generated-output tokens, and preference-weighted utility are reported separately in `paper/main.tex`, `paper/tables/table_utility_sensitivity_v6.tex`, and the frozen utility report. All declared coefficients and seed-sign heterogeneity are retained. |
| R2 | FULLY_ADDRESSED | Historical zero-shot transfer is separated from the 1024/2048/4096 horizon-adapted family. The adapted family uses one locked MATH-train development cohort, horizon-truncated causal views, horizon-specific normalizers and controllers, development-only margins, and no final-test calibration. Its known-results corrective status is explicit. |
| R3 | FULLY_ADDRESSED | Common margins are mechanism diagnostics. Exact observed-threshold matched-token, matched-accuracy, and Pareto analyses are separate, prohibit interpolation or extrapolation, and preserve N/A caliper failures. |
| R4 | FULLY_ADDRESSED | Every headline token claim uses the declared generated-output-token boundary and explicitly excludes input/prefill, cache, latency, energy, and full service cost. |
| R5 | FULLY_ADDRESSED | The 24-item RTX 5090 systems study is bounded as a laboratory microbenchmark and is not used to claim deployment, cache integrity, cloud cost, or a full-versus-disabled serving effect. |
| R6 | FULLY_ADDRESSED | Target shaping, the auxiliary damage head, deployed action values, the learned plug-in, suffix oracle, and next-transition oracle are distinguished. The positive control is clairvoyant, retrospective, nondeployable, and not evidence of damage-specific prospective access. |
| R7 | FULLY_ADDRESSED | Confirmation membership and generated payloads are prospectively locked and hash-verified unchanged; post-outcome gold extraction, scoring, and derived-label correction are separately and repeatedly disclosed. |
| R8 | FULLY_ADDRESSED | Functional baseline names, native-reproduction boundaries, HCC, PUMA, Statistical Early Stopping, degradation, risk stopping, and temporal-convergence work are positioned. The manuscript cites 37 unique keys and the bibliography contains the same 37 keys, with no missing, unused, or duplicate entry. |
| R9 | FULLY_ADDRESSED | The source-side reproducibility boundary is closed by 80/80 V6 and 27/27 V5 ledger checks, complete compact matched-policy evidence, clean-clone builds, exact-source tests, and zero-failure safety scans. The assembler and verifier are fail-closed: final delivery is valid only after the externally retained non-smoke verifier passes. That post-seal report cannot be embedded in the source archive whose bytes it verifies; a failed post-seal run invalidates delivery. |
| R10 | FULLY_ADDRESSED | Provenance is never called authorization. The author selected deterministic Route B. Current submission PDFs, tables, figures, macros, result CSVs, package inputs, and reader-facing claims contain no GPQA empirical study. Frozen historical evidence is retained outside the submission namespace and is not redistributed. |

## New Issues

No unresolved CRITICAL or MAJOR issues.

## Independent Review Sequence

At commit `3f035f0`, the Devil's Advocate issued Major Revision because three
reader-facing phrases still indirectly implied a removed gated or third
benchmark: “public and gated reasoning benchmarks,” “three benchmark
families,” and “three benchmark replays” with 36 baseline evaluations. The
methodology and domain reviewers independently found no scientific CRITICAL or
MAJOR issue but flagged the same stale language as a reader-facing correction.

The repair replaced those phrases with “public mathematics benchmarks,” “two
benchmark families,” and retained MATH-500/AIME replay wording with 24 baseline
evaluations. Post-repair methodology and domain re-reviews at commit
`ace0c7a587d582f8de0a128bdef6b280ebd9682a` both passed with no new scientific,
methodological, domain, or delivery blocker. The final main PDF is 49 pages
(SHA-256 `5765b0a8dee229bfd9c03bd96f4246475bda6e67bbef56f5b7cd872a2e6c1963`),
and the final supplement is 37 pages (SHA-256
`a944c69d4158e4d1269c7e9affbf92c41f141d59f7d74609b3f19d6101bc64ea`).
All 86 final pages were rasterized and inspected. Pixel comparison against the
previously inspected Route-B build isolated changes to main pages 3 and 36 and
supplement pages 33 and 34; the other 82 pages were pixel-identical. The four
changed pages passed manual visual inspection.

## Decision Rationale

Independent methodology, domain, and hostile reviews agree after repair that
the scientific claims are bounded and that no unresolved CRITICAL or MAJOR
scientific issue remains. The evidence supports existence of harmful
continuation, weak and rare-event-limited prospective predictability,
retrospective oracle headroom when the realized adjacent gold event is
revealed, and no directionally consistent matched benefit from the tested
learned damage mechanism across five frozen training seeds. It does not support
deployability, damage-specific foresight, equivalence, general superiority, or
complete service-cost claims.

Post-repair checks also verify synchronized 82/83/74/78/62-character
highlights, unchanged 80-entry V6 and 27-entry V5 ledgers, and a closed 37/37
citation set. Route B narrows the empirical scope to public mathematics
benchmarks; it does not alter any retained numeric result. The delivery verifier
and author upload gates remain separate fail-closed steps.

## Residual Issues

- The oracle is retrospective and privileged; it does not establish a
  prospectively accessible damage-specific signal.
- Five optimizer seeds expose heterogeneity but do not establish population
  equivalence.
- Horizon adaptation is limited to two 8B lineages, mathematics, one controller
  family, and previously inspected MATH-500 base trajectories.
- Full service cost and production deployment value are not measured.
- Per-prefix horizon-prediction rows remain outside the compact public bundle;
  this limitation is disclosed.
- Author identity, CRediT, funding, conflicts, licences or repository DOI,
  article type, AI declaration approval, and final sign-off remain
  `AUTHOR INPUT REQUIRED` and block upload.
- The final outer ZIP is accepted only if the post-seal verifier passes without
  `--allow-smoke` and the RR3 hashes remain unchanged.
