# Neurocomputing submission metadata template — V6

Status: **SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED**

This portal-entry template is synchronized from the manuscript sources. Author
declarations marked confirmed below were supplied on 11 August 2026; this file
is not evidence that unresolved repository records have been obtained. No
remaining bracketed field may be replaced without author verification.

## Journal and article

- Journal: *Neurocomputing*
- Article type: Research Article
- Journal section: Regular submission

## Title

Does Modeling Harmful Continuation Improve Reasoning-Time Control? A Controlled
Study in Mathematical Reasoning Models

## Abstract

Additional inference can improve reasoning models, but reasoning quality is not
monotonic: a checkpoint that is currently correct can become incorrect after
continuation. Whether this transition can be predicted prospectively and used
to improve adaptive stopping remains unclear. MuRAC is a controlled framework
that separates harmful-continuation existence, prospective predictability, and
decision-level exploitability. We evaluate two open-weight 8B model lineages on
mathematical reasoning benchmarks, multiple reasoning horizons, five frozen
controller-training seeds, exact matched accuracy--generated-output-token
comparisons, and a retrospective oracle diagnostic. A prospectively locked
200-item MATH confirmation cohort is reported with a disclosed post-outcome
gold-scoring correction. In horizon-adapted MATH-500 evaluation,
trajectory-level harmful-continuation incidence ranged from 7.3--16.1% for Qwen
and 9.4--12.8% for DeepSeek, whereas adjacent-transition harmful-event
prevalence was 2.43--3.54%. Damage-prediction AUPRC means were 0.059--0.150 in
this rare-event regime. At rule-defined median targets within the observed
common overlap, the retrospective oracle improved accuracy by 2.50--3.40
percentage points in every seed and model--cohort cell; at matched accuracy it
reduced generated-output tokens in every seed. The learned mechanism did not
reproduce this diagnostic separation: horizon-adapted matched-token contrasts
ranged from $-1.46$ to $+0.50$ percentage points, and matched-accuracy token
contrasts changed direction across seeds. Harmful continuation can be
observable and clairvoyantly action-relevant under the frozen replay without
its signal being sufficiently recovered and exploited by the evaluated
predictor and controller.

Abstract word count at this checkpoint: 231.

## Keywords

1. large language models
2. adaptive computation
3. early exit
4. test-time scaling
5. risk-aware inference
6. mathematical reasoning

## Highlights

1. Harmful-continuation incidence persists through 4096-token horizons.
2. Adjacent-transition harmful-event prevalence remains 2.43--3.54%.
3. A retrospective oracle improves matched-token accuracy in every seed.
4. Learned damage control lacks a directionally consistent matched gain.
5. Utility rankings change with the declared token-cost preference.

## Authors and affiliations

- Author order: Zhi Ling; Zhuo Chen; Shuhao Liu; Yu Yan; Ziyi Kuang.
- Equal contribution: Zhi Ling and Zhuo Chen contributed equally.
- Corresponding author: Zhuo Chen (`zhuoc@chalmers.se`).

| Author | Email | ORCID iD | Affiliation |
|---|---|---|---|
| Zhi Ling | `zhi.ling@kiwiar.com` | `0009-0003-2787-156X` | Agnes AI, Kiwiar Co., Ltd., Singapore |
| Zhuo Chen | `zhuoc@chalmers.se` | `0009-0007-7510-8648` | Chalmers University of Technology, SE-412 96 Gothenburg, Sweden |
| Shuhao Liu | `2420610137@stu.hrbust.edu.cn` | `0009-0000-2996-9868` | Harbin University of Science and Technology |
| Yu Yan | `yu.yan@kiwiar.com` | `0009-0006-4410-4444` | Agnes AI, Kiwiar Co., Ltd., Singapore |
| Ziyi Kuang | `ziyi.kuang@kiwiar.com` | `0009-0003-6335-6602` | Agnes AI, Kiwiar Co., Ltd., Singapore |

- Corresponding-author postal address: Zhuo Chen, Chalmers University of
  Technology, SE-412 96 Gothenburg, Sweden.
- Institutional telephone: `+46 31 772 10 00` (Chalmers switchboard).
- CRediT mapping finalized under author instruction:
  - Zhi Ling: Conceptualization; Methodology; Software; Formal analysis;
    Investigation; Data curation; Visualization; Validation; Writing --
    original draft.
  - Zhuo Chen: Conceptualization; Methodology; Software; Formal analysis;
    Supervision; Project administration; Validation; Writing -- original draft;
    Writing -- review and editing.
  - Shuhao Liu: Software; Investigation; Data curation; Validation; Writing --
    review and editing.
  - Yu Yan: Methodology; Formal analysis; Validation; Visualization; Writing --
    review and editing.
  - Ziyi Kuang: Resources; Data curation; Investigation; Validation; Writing --
    review and editing.

## Declarations

- Funding: This research did not receive any specific grant from funding
  agencies in the public, commercial, or not-for-profit sectors.
- Competing interests: The authors declare that they have no known competing
  financial interests or personal relationships that could have appeared to
  influence the work reported in this paper.
- Ethics/institutional-review status: Not applicable. The study uses public
  mathematical benchmarks and involves no human participants, identifiable
  personal data, clinical data, or animal experiments; institutional ethics
  review was not required.
- Acknowledgements: None.
- All-author approval of the manuscript, declarations, and submission:
  `CONFIRMED BY AUTHOR`.
- Originality and exclusive-submission declaration: `[REQUIRED BEFORE UPLOAD]`

## Data, code, and compliance

- Public repository URL and immutable release identifier: `[REQUIRED]`
- Persistent DOI/accession: `[RECOMMENDED IF AVAILABLE; NOT YET SUPPLIED]`
- Release/version, exact source commit, and publication/embargo date:
  `[REQUIRED]`
- Software licence, data rights, and controller-weight redistribution decision:
  `[REQUIRED]`
- Public/private boundary for trajectories, hidden states, and model weights:
  `[REQUIRED]`
- GPQA route: `ROUTE B REMOVAL IMPLEMENTED`
- Route-B validation: no GPQA empirical claim, number, table, macro, figure
  panel, or current source-data artifact is included in the submission
  namespace; frozen historical archives remain local.

## AI-assistance declaration

Proposed manuscript declaration:

> During the preparation of this work, the authors used AI-assisted tools for
> code review and language review, including checks of sentence clarity,
> grammar, and wording. The authors reviewed and edited all affected content
> and take full responsibility for the content of the publication.

- Declaration wording supplied and approved by the authors on 11 August 2026.
- Declaration approved by every author: `YES`
- Human responsibility and no AI authorship confirmed: `YES`

## Editorial Manager choices

- Open-access/publication route: Subscription
- Suggested reviewers and conflict screening: None supplied (optional).
- Opposed reviewers and reasons: None supplied (optional).
- Special issue/section: Regular submission; no special issue selected.
- Cover-letter signatory: Zhuo Chen (corresponding author).
- Approval of manuscript, supplement, figures, highlights, cover letter,
  editable source, source ZIP, and declarations: `CONFIRMED BY AUTHOR`

## Files expected for portal upload

- Author-attributed main manuscript PDF and editable LaTeX source.
- Supplement PDF and editable LaTeX source.
- Highlights TXT and DOCX.
- Author-attributed cover letter with remaining declaration fields marked.
- Separate figure files if requested by the live portal.
- Compact source-data/audit archive and reproducibility source archive.

Do not upload until the remaining repository and originality/exclusive-
submission fields are resolved, the final package manifest verifies, and the
outer ZIP SHA-256 sidecar matches.
