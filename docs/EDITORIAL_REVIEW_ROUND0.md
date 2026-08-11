# MuRAC independent editorial review: round 0

**Target:** *Neurocomputing*

**Material reviewed:** author-supplied MuRAC implementation plan

**Stage:** pre-experiment protocol review

**Decision:** **Major Revision -- Experimental Hold**

## Independent panel

Five perspectives reviewed the plan independently. Silence was not counted as
agreement, and the panel was asked to identify conditions that would falsify
the central mechanism rather than merely improve presentation.

| Perspective | Recommendation | Principal concern |
|---|---|---|
| Editor-in-Chief | Major revision / hold | Novelty boundary and sequential validity were not yet demonstrated. |
| Methodology | Major revision / delay | The local oracle was not Bellman-consistent and repeated-label reliability was unknown. |
| Domain | Major revision / do not freeze | The `LONG` action and damage-specific value were not identifiable. |
| Systems | Major revision | Full hidden-state, synchronization, cache, latency-tail, memory, and energy costs were absent. |
| Devil's Advocate | Four major objections | The proposed novel component might add no value beyond future-reward or stopping baselines. |

All scored perspectives independently blocked the original rigor claim. No
objection was judged intrinsically irreparable, so the recommendation was to
amend the protocol before accessing final-test outcomes.

## Consensus findings

1. The local future-termination utility was inconsistent with repeated online
   decisions and needed a finite-horizon MDP/SMDP backup.
2. With zero intermediate invocation cost, `SHORT` weakly dominated `LONG` by
   preserving the option to stop.
3. One forced finalization confounded reasoning change with suffix, sampling,
   and extraction noise; repeated continuations were required.
4. The closest modern methods needed direct, information-matched baselines.
5. A damage penalty expressed an asymmetric preference, not a formal risk
   guarantee; a damage-head by decision-penalty factorial intervention was
   necessary for attribution.
6. Statistics needed item clustering, nested-seed handling, paired inference,
   a frozen accuracy margin, and multiplicity control.
7. Two related Qwen checkpoints would not establish architectural
   generalization; a non-Qwen lineage or a narrower claim was required.
8. Hidden-state capture, feature construction, synchronization, controller,
   cache, finalization, batching/load, latency tails, memory, energy, and
   fallback costs needed an operational protocol.
9. Fixed-token checkpoints required a semantic-boundary diagnostic.

## Required pre-experiment revisions

- Replace the local oracle with expectation-first finite-horizon Bellman
  supervision and label clairvoyant expectation-of-max only as an upper bound.
- Retain `LONG` only if measured overhead makes it non-dominated.
- Freeze and pass an eight-continuation reliability study.
- Register Re-FORC, LYNX, TERMINATOR, LearnStop, and Conformal Thinking as the
  direct strong-baseline family, with implementation deviations disclosed.
- Freeze the damage-head on/off by penalty on/off intervention.
- Use item-clustered paired uncertainty and frozen comparison families.
- Add a non-Qwen model lineage.
- Freeze an integrated serving study and a semantic-checkpoint diagnostic.

These requirements became `docs/RESEARCH_PROTOCOL_AMENDMENT_v2.md`. Later
corrective and extension protocols preserve the review's falsification logic;
post-experiment resolution is assessed separately in `paper/FINAL_REVIEW.md`.
