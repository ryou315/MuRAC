"""Build synchronized Neurocomputing V6 portal metadata from manuscript sources."""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

from scripts.audit_neurocomputing_metadata_v5 import (
    extract_abstract,
    extract_keywords,
    extract_title,
    normalize_text,
    word_count,
)

STATUS_LABELS = {
    "in-progress": "SCIENTIFIC REVISION IN PROGRESS — AUTHOR INPUT REQUIRED",
    "scientific-complete": "SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED",
}


def wrap(value: str, width: int = 79) -> str:
    return textwrap.fill(
        value,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )


def extract_ai_declaration(main: str) -> str:
    match = re.search(
        r"\\section\*\{Declaration of generative AI and AI-assisted technologies in the\s+"
        r"manuscript preparation process\}\s*(.*?)\s*"
        r"(?:\\setlength\{\\bibsep\}\{[^}]+\}\s*)?"
        r"\\(?:small|footnotesize)\s*\\bibliographystyle",
        main,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("manuscript AI declaration not found")
    return normalize_text(match.group(1))


def quote_markdown(value: str) -> str:
    return "\n".join(f"> {line}" for line in wrap(value, 76).splitlines())


def build_metadata(main_path: Path, highlights_path: Path, status: str) -> str:
    if status not in STATUS_LABELS:
        raise ValueError(f"unsupported V6 metadata status: {status}")
    main = main_path.read_text(encoding="utf-8")
    title = extract_title(main)
    abstract = extract_abstract(main)
    keywords = extract_keywords(main)
    highlights = [
        normalize_text(line)
        for line in highlights_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ai_declaration = extract_ai_declaration(main)
    keyword_rows = "\n".join(f"{index}. {value}" for index, value in enumerate(keywords, start=1))
    highlight_rows = "\n".join(
        f"{index}. {value}" for index, value in enumerate(highlights, start=1)
    )
    author_rows = "\n".join(
        f"| {name} | `{email}` | `{orcid}` | {affiliation} |"
        for name, email, orcid, affiliation in (
            (
                "Zhi Ling",
                "zhi.ling@kiwiar.com",
                "0009-0003-2787-156X",
                "Agnes AI, Kiwiar Co., Ltd., Singapore",
            ),
            (
                "Zhuo Chen",
                "zhuoc@chalmers.se",
                "0009-0007-7510-8648",
                "Chalmers University of Technology, SE-412 96 Gothenburg, Sweden",
            ),
            (
                "Shuhao Liu",
                "2420610137@stu.hrbust.edu.cn",
                "0009-0000-2996-9868",
                "Harbin University of Science and Technology",
            ),
            (
                "Yu Yan",
                "yu.yan@kiwiar.com",
                "0009-0006-4410-4444",
                "Agnes AI, Kiwiar Co., Ltd., Singapore",
            ),
            (
                "Ziyi Kuang",
                "ziyi.kuang@kiwiar.com",
                "0009-0003-6335-6602",
                "Agnes AI, Kiwiar Co., Ltd., Singapore",
            ),
        )
    )
    return f"""# Neurocomputing submission metadata template — V6

Status: **{STATUS_LABELS[status]}**

This portal-entry template is synchronized from the manuscript sources. Author
declarations marked confirmed below were supplied on 11 August 2026; this file
is not evidence that unresolved repository records have been obtained. No
remaining bracketed field may be replaced without author verification.

## Journal and article

- Journal: *Neurocomputing*
- Article type: Research Article
- Journal section: Regular submission

## Title

{wrap(title)}

## Abstract

{wrap(abstract)}

Abstract word count at this checkpoint: {word_count(abstract)}.

## Keywords

{keyword_rows}

## Highlights

{highlight_rows}

## Authors and affiliations

- Author order: Zhi Ling; Zhuo Chen; Shuhao Liu; Yu Yan; Ziyi Kuang.
- Equal contribution: Zhi Ling and Zhuo Chen contributed equally.
- Corresponding author: Zhuo Chen (`zhuoc@chalmers.se`).

| Author | Email | ORCID iD | Affiliation |
|---|---|---|---|
{author_rows}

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

{quote_markdown(ai_declaration)}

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
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--highlights", required=True, type=Path)
    parser.add_argument("--status", required=True, choices=sorted(STATUS_LABELS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    value = build_metadata(args.main, args.highlights, args.status)
    args.output.write_text(value, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
