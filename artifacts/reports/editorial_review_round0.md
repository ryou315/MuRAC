# MuRAC Editorial Review — Round 0

**Target:** *Neurocomputing*  
**Material reviewed:** `MuRAC_Codex_Implementation_Plan.md`  
**Review stage:** pre-experiment protocol review  
**Decision:** **Major Revision — Experimental Hold**  
**Direct-submission prognosis:** **Reject—Premature**

## Executive decision

MuRAC addresses a journal-relevant problem and has unusually strong plans for provenance, manifests, test isolation and automatic result generation. It is not ready for full experiments or submission, because the proposed local oracle is inconsistent with repeated online decisions, the three-action space does not yet identify a useful `LONG` action, the damage labels are not shown to be reliable, and the closest recent methods are not direct baselines.

These are repairable pre-experiment defects rather than a reason to abandon the project. Formal experiments are held until the gates in `docs/RESEARCH_PROTOCOL_AMENDMENT_v2.md` pass.

## Independent panel

| Reviewer | Recommendation | D1 Originality | D2 Rigor | D3 Evidence | D4 Clarity | D5 Significance/Fit |
|---|---|---:|---:|---:|---:|---:|
| Editor-in-Chief | Major Revision / hold | 48 block | 44 block | 73 warn | 66 warn | 70 warn |
| Methodology | Major Revision / delay | 72 warn | 46 block | 86 pass | 58 block | 78 pass |
| Domain expert | Major Revision / do not freeze | 38 block | 45 block | 58 block | 68 warn | 72 warn |
| Systems perspective | Major Revision | 70 warn | 46 block | 43 block | 62 warn | 40 block |
| Devil's Advocate | 0 critical, 4 major | — | — | — | — | — |

Silence by a reviewer was not counted as agreement. All four scored reviews independently blocked D2. No Devil's Advocate objection was judged irreparable.

## Atomic findings

| ID | Finding | Support | Editorial status |
|---|---|---:|---|
| SC-1 | The broad novelty story is not separated from recent neighboring methods. | EIC, Domain, DA | block before freeze |
| SC-2 | The local future-termination utility is not a Bellman-consistent oracle for repeated checkpoint decisions. | EIC, Methods, Domain, DA | consensus-3; block |
| SC-3 | With zero intermediate controller cost, `SHORT` weakly dominates `LONG` by preserving the option to stop. | EIC, Domain, DA | block |
| SC-4 | One forced finalization confounds reasoning change with suffix, sampling and extraction noise. | EIC, Methods, Domain, DA | consensus-3; block |
| SC-5 | Direct recent baselines and an information/compute-matched comparison protocol are missing. | EIC, Methods, Domain | consensus-3; block |
| SC-6 | A damage penalty is an asymmetric utility preference, not automatically a risk guarantee. | EIC, Domain | required clarification |
| SC-7 | Statistics need item clustering, seed nesting, non-inferiority, matched-risk analysis and frozen Holm families. | EIC, Methods, Domain | consensus-3; block |
| SC-8 | Two Qwen-lineage models do not establish cross-architecture generalization. | EIC, Domain | claim must change |
| SC-9 | Hidden-state access, feature extraction, synchronization, controller and KV-cache costs are absent from the primary boundary. | all four | consensus-4; block |
| SC-10 | Batching, queueing, tails, memory, energy, fallback and drift need an operational protocol. | Systems | required |
| SC-11 | Fixed-token checkpoints need a semantic-boundary comparison. | Systems | required |

## Closest-work boundary

The following primary sources must appear in the related-work and baseline registry:

- [Re-FORC](https://arxiv.org/abs/2511.02130): partial-trace future-reward prediction over continuation horizons and sequential allocation.
- [LYNX](https://arxiv.org/abs/2512.05325): forced exits, multi-layer hidden-state probing and conformal stopping.
- [DEER / Dynamic Early Exit](https://arxiv.org/abs/2504.15895): dynamic early-exit reasoning.
- [TERMINATOR](https://arxiv.org/abs/2603.12529): learned stopping for reasoning models.
- [Thinking Past the Answer](https://arxiv.org/abs/2606.02835): empirical evidence on harmful overthinking.
- [ASAG](https://arxiv.org/abs/2606.15070): adaptive stopping/generation.
- [REFRAIN](https://aclanthology.org/2026.acl-long.1256/): adaptive reasoning-effort control.
- [LearnStop](https://arxiv.org/abs/2606.30852): learned stopping.
- [Conformal Thinking](https://arxiv.org/abs/2602.03814): risk-controlled stopping.
- [e1](https://arxiv.org/abs/2510.27042): test-time compute reduction.

Direct strong baselines are Re-FORC, LYNX, TERMINATOR, LearnStop and Conformal Thinking. DEER, ASAG and REFRAIN form the second tier. The exact implementation, information set, tuning budget and full online cost must be registered before comparison.

## Defensible contribution

Only the following claim is provisionally defensible, and only if the experiments support it:

> MuRAC introduces a learned checkpoint-level controller for frozen reasoning language models that jointly forecasts horizon-specific future-answer correctness and the asymmetric probability that additional reasoning will convert a currently correct state into an incorrect one, and uses this transition-damage estimate together with compute cost to select continuation horizons online.

No “first” claim is permitted. Hidden-state probing, future-reward forecasting, early exit and adaptive token allocation are not separately novel here.

## Required revisions

1. Replace the local oracle with a finite-horizon MDP/SMDP and backward induction. Keep `LONG` only if measured intermediate-control overhead makes it non-dominated.
2. Freeze a closest-work matrix across state, actions, signal, label, risk, objective, cost, theory and evaluation.
3. Run a deterministic-finalization plus `K>=8` repeated-continuation reliability pilot before full label generation.
4. Run a `damage head on/off x decision penalty on/off` factorial ablation, with matched-risk and matched Accuracy–Token comparisons.
5. Freeze non-inferiority margin, risk positioning, primary endpoints, item-clustered hierarchical bootstrap and Holm families before final evaluation.
6. Measure full serving cost: generation, hidden-state capture, features, synchronization, controller, KV cache, finalization, batching, queueing, P95/P99, memory, energy and fallbacks.
7. Add a non-Qwen architecture or explicitly narrow all generalization language to the Qwen family.
8. Compare fixed-token and semantic-boundary checkpoints under equal information, tuning budget and serving cost.

## Go / No-Go sequence

| Gate | GO condition | NO-GO action |
|---|---|---|
| G0 Novelty | Atomic contribution survives direct closest-work matrix. | Narrow or replace claim. |
| G1 Sequential validity | Oracle and deployment share Bellman semantics; every action cost is complete. | Delete `LONG` or stop the sequential claim. |
| G2 Label validity | Frozen agreement and suffix-sensitivity tolerances pass. | Redesign finalization/labels. |
| G3 Oracle headroom | At item-level CI, save >=15% tokens within the frozen accuracy non-inferiority margin, or improve accuracy >=1 pp at matched tokens. | Stop complex controller training and retain a negative result. |
| G4 System viability | Full end-to-end cost remains a net saving and tails/fallbacks are acceptable. | Simplify checkpoints/features or stop the efficiency claim. |
| G5 Learned increment | MuRAC beats the strongest direct baseline at the frozen operating point and damage is attributable in the 2x2 ablation. | Remove unsupported components/claims. |
| G6 Generalization | A non-Qwen model reproduces the direction of effect. | Restrict claim to Qwen-family models. |
| G7 Freeze | G0–G6 pass and no final test data have been accessed. | Do not create the final evaluation lockfile. |

## Final editorial note

The project is suitable to continue in revision mode. Its strongest existing asset is experimental governance; its largest scientific risk is that the only novel component—transition-damage-aware horizon selection—may not add reproducible value over modern stopping and future-reward baselines after full serving cost is counted. The revised experiments must be designed to make that hypothesis genuinely falsifiable.

