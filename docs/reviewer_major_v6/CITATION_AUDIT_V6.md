# V6 closest-work and citation audit

**Audit date:** 2026-08-11

**Scope:** closest work for harmful continuation/overthinking, semantic answer
convergence, and future-reward stopping. Metadata were checked against the
official arXiv records; this file supplements rather than overwrites the V5
citation ledger.

| Manuscript key | Status | Primary record | V6 assessment |
|---|---|---|---|
| `caldarella2026thinking` | verified | https://arxiv.org/abs/2606.02835 | Official record confirms the title, five authors, 1 June 2026 submission, and arXiv identifier. This is the closest phenomenon paper: it explicitly distinguishes verbose and harmful overthinking using prefix-level correctness. The manuscript cites it first and distinguishes MuRAC's fixed-checkpoint forced-finalizer estimand and controller intervention. |
| `zhou2026overthinking` | verified | https://arxiv.org/abs/2604.10739 | Official record confirms the title, six authors, 12 April 2026 submission, and arXiv identifier. Its diminishing-return and previously-correct-answer abandonment claims are represented without extending them to MuRAC's causal/control estimand. |
| `liu2025answerconvergence` | verified | https://arxiv.org/abs/2506.02536 | Official v2 record confirms the title, authors, and identifier. The manuscript accurately treats Answer Convergence as an answer-stability/consistency family and labels its own locked experiment a rule-faithful adaptation rather than a native reproduction. |
| `zabounidis2025reforc` | verified | https://arxiv.org/abs/2511.02130 | Official v2 record confirms the title, six authors, identifier, and ICML 2026 acceptance note. The manuscript compares a common-framework reward-forecasting adaptation and explicitly disclaims native reproduction. Retaining an arXiv-style BibTeX entry is conservative until a stable archival proceedings record is cited. |
| `he2026harmful` | verified | https://arxiv.org/abs/2605.29288 | Official record confirms the title, five authors, 28 May 2026 submission, and arXiv-issued DOI. HCC edits post-conclusion suffixes in answer-correct SFT traces; the manuscript distinguishes this training-data intervention from inference-time forced-finalizer control. |
| `min2026puma` | verified | https://arxiv.org/abs/2605.17672 | Official record confirms the title, six authors, 17 May 2026 submission, and arXiv-issued DOI. PUMA combines semantic-redundancy detection with answer verification; the manuscript distinguishes convergence from an explicit paired correct-to-incorrect label. |
| `xie2026statistical` | verified | https://arxiv.org/abs/2602.13935 | Official v3 record confirms the title, eight authors, 15 February 2026 initial submission, 24 July 2026 revision, and arXiv-issued DOI. Its sequential uncertainty test and nonparametric finite-sample premature-stop guarantee are not attributed to MuRAC. |

## Coverage decision

The Related Work section covers all reviewer-requested signal families:
semantic/temporal convergence, risk/statistical stopping, harmful overthinking,
training-trace harmful continuation, lost-correct/premature-stop risk,
learned/confidence exits, and future reward/value forecasting. HCC, PUMA, and
Statistical Early Stopping were added because they directly sharpen the
training-data, semantic-convergence, and finite-sample-guarantee boundaries, not
to increase citation count.

## Final source closure

- The Route-B `main.tex` and `supplement.tex` cite 37 unique keys. The
  bibliography contains exactly the same 37 keys: zero missing, unused, or
  duplicated keys. The removed GPQA study is no longer cited.
- A detached Tectonic/BibTeX build of the Route-B candidate produced a 49-page
  manuscript and 37-page supplement. The final passes contain no undefined
  citation or reference warning, and extracted PDFs contain no unresolved
  marker. The sealed clean-clone build must repeat this gate at the exact final
  commit recorded in package QA.
- Primary-record reachability checks succeeded directly for 36 of 37 recorded
  URLs. The
  legacy Routledge URL for `altman1999constrained` timed out from the audit host;
  the same title, author, and electronic ISBN were independently confirmed by
  the official Crossref record for DOI `10.1201/9781315140223` and the official
  Taylor & Francis book page, both of which returned HTTP 200.
- The three added 2026 records were independently checked against their official
  arXiv abstract pages and arXiv-issued DOI metadata. Their titles, author lists,
  identifiers, dates, and manuscript characterizations agree with those primary
  records.
- The final source-level citation disposition is **PASS**. The sealed-package
  verifier must still confirm that the same bibliography bytes are delivered.
