# Neurocomputing submission metadata template for MuRAC v5

Status: **SCIENTIFIC REVISION IN PROGRESS — AUTHOR INPUT REQUIRED**

This file is a portal-entry template, not evidence that author approvals have
been obtained. At package seal, the title, abstract, keywords, and highlights
must be checked byte-for-byte against the final manuscript sources.

## Journal and article

- Journal: *Neurocomputing*
- Proposed article type: Research Article
- Final article type/section selected in the portal: `[AUTHOR REQUIRED]`

## Title

Does Modeling Harmful Continuation Improve Reasoning-Time Control? A Controlled
Stress Test of Reasoning Language Models

## Abstract

Reasoning models can improve or worsen with more inference tokens. Stopping
methods model answer quality, confidence, stability, or expected improvement;
whether predicting correct-to-incorrect continuation adds control value is
unclear. MuRAC separates event existence, prospective predictability, and
exploitability. Matched damage-enabled and damage-disabled controllers share
trajectories, information, and a declared generated-output-token ledger. Two
open-weight 8B lineages are evaluated with five controller-training seeds,
operating curves, a retrospective next-transition oracle, and horizon-adapted
1024/2048/4096-token controllers trained on a prospectively locked MATH-train
development cohort and tested on frozen MATH-500 trajectories. Carry-forward
full-horizon accuracy rose from 53.6% to 67.2% for Qwen and 47.3% to 61.2%
for DeepSeek; harmful continuation affected 7.3--16.1% and 9.4--12.8% of
trajectories. Damage AUPRC means ranged from 0.059 to 0.150 at prevalences of
0.024--0.035. At prespecified median matched-token targets, the oracle improved
accuracy by 2.50--3.40 points in every seed and model--cohort cell. Learned
modeling did not recover this headroom: horizon-adapted matched-token contrasts
ranged from $-1.46$ to $+0.50$ points, and matched-accuracy token contrasts were
seed-heterogeneous. Frozen-margin utility sometimes favored the learned
controller because token savings outweighed accuracy loss, but ordering changed
with the token-cost coefficient. This is Case~1 only as retrospective headroom:
revealing the realized gold-defined event improves replay, but does not show
that damage-specific information is prospectively accessible or distinct from
generic privileged outcome knowledge. The learned mechanism showed no
directionally consistent accuracy or quality-preserving advantage across five
frozen seeds.

Abstract word count at this checkpoint: 250.

## Keywords

1. large language models
2. adaptive computation
3. early exit
4. test-time scaling
5. risk-aware inference
6. mathematical reasoning

## Highlights

1. Harmful continuation persists through 4096 tokens after horizon-specific training.
2. At median matched tokens, the retrospective oracle improves accuracy in every seed.
3. Learned damage control lacks a directionally consistent matched advantage.
4. Utility gains depend on token-cost preference and can accompany accuracy loss.
5. Confirmation discloses a post-outcome gold-scoring correction.

## Authors and affiliations

- Final author order and exact names: `[AUTHOR REQUIRED]`
- Affiliations and complete postal addresses: `[AUTHOR REQUIRED]`
- ORCID iDs: `[AUTHOR REQUIRED / NOT APPLICABLE]`
- Corresponding author: `[AUTHOR REQUIRED]`
- Corresponding-author email: `[AUTHOR REQUIRED]`
- Corresponding-author telephone, if requested: `[AUTHOR REQUIRED / NOT USED]`

## Contributor, funding, and interests

- CRediT roles for every author: `[AUTHOR REQUIRED]`
- Funding agencies and grant identifiers: `[AUTHOR REQUIRED / NONE]`
- Sponsor role: `[AUTHOR REQUIRED / NONE]`
- Competing-interest declaration approved by every author:
  `[AUTHOR REQUIRED]`
- Ethics/institutional statement beyond the manuscript text:
  `[AUTHOR REQUIRED / NOT APPLICABLE]`

## Data, code, and permissions

- Public archival repository URL: `[AUTHOR REQUIRED]`
- Repository DOI: `[AUTHOR REQUIRED]`
- Release version/tag: `[AUTHOR REQUIRED]`
- Code/data license: `[AUTHOR REQUIRED]`
- Embargo or publication date: `[AUTHOR REQUIRED]`
- Approval of the restricted-material route for raw trajectories and hidden
  states: `[AUTHOR REQUIRED]`
- Confirmation that gated GPQA questions, answers, prompts, and generations
  will not be redistributed: `[AUTHOR REQUIRED]`
- Historical GPQA access grant/terms/date or signed institutional compliance
  confirmation; otherwise remove the historical GPQA empirical results:
  `[AUTHOR REQUIRED]`

## AI-assistance declaration

Proposed manuscript declaration:

> During the preparation of this work, the authors used OpenAI Codex to assist
> with software implementation, test generation, analysis scripts, Matplotlib
> figure code, reference organization, and language editing. The authors
> independently verified the source literature, code, machine-readable results,
> figures, and text; reviewed and edited the outputs as needed; and take full
> responsibility for the content of the publication.

- Approved by every author: `[YES / NO]`
- Human responsibility and no AI authorship confirmed: `[YES / NO]`

## Cover letter and reviewer information

- Cover-letter signatory: `[AUTHOR REQUIRED]`
- Originality and exclusive-submission statement confirmed: `[YES / NO]`
- All-author manuscript approval confirmed: `[YES / NO]`
- Suggested reviewers with affiliations, emails, rationale, and conflict check:
  `[OPTIONAL]`
- Opposed reviewers with concise non-defamatory rationale: `[OPTIONAL]`
- Open-access/publication route: `[AUTHOR REQUIRED]`

## Files expected for portal upload

- Anonymous main manuscript PDF and editable LaTeX source.
- Supplement PDF and editable LaTeX source.
- Highlights TXT and DOCX.
- Cover letter after author completion.
- Separate figure files if requested by the portal.
- Compact source-data/audit archive and reproducibility source archive.

Do not upload until every `[AUTHOR REQUIRED]` and approval field is resolved,
the final package manifest verifies, and the outer ZIP SHA-256 sidecar matches.
