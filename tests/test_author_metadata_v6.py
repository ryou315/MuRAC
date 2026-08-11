from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AUTHORS = (
    ("Zhi Ling", "zhi.ling@kiwiar.com", "0009-0003-2787-156X"),
    ("Zhuo Chen", "zhuoc@chalmers.se", "0009-0007-7510-8648"),
    (
        "Shuhao Liu",
        "2420610137@stu.hrbust.edu.cn",
        "0009-0000-2996-9868",
    ),
    ("Yu Yan", "yu.yan@kiwiar.com", "0009-0006-4410-4444"),
    ("Ziyi Kuang", "ziyi.kuang@kiwiar.com", "0009-0003-6335-6602"),
)
AGNES_AFFILIATION = "Agnes AI, Kiwiar Co., Ltd., Singapore"


def test_author_records_are_synchronized_across_submission_sources() -> None:
    main = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    supplement = (REPO / "paper/supplement.tex").read_text(encoding="utf-8")
    metadata = (REPO / "SUBMISSION_METADATA_TEMPLATE_V6.md").read_text(
        encoding="utf-8"
    )
    for name, email, orcid in AUTHORS:
        for value in (name, email, orcid):
            assert value in main
            assert value in supplement
            assert value in metadata

    for source in (main, supplement):
        assert AGNES_AFFILIATION in source
        assert "Agnes AI, Kiwair Co., Ltd., Singapore" not in source
        assert "ziyi.kuang@kiwair.com" not in source
        assert "Zhi Ling\\fnref{equal}" in source
        assert "Zhuo Chen\\corref{corresponding}\\fnref{equal}" in source
        assert "These authors contributed equally." in source
        assert "Corresponding author." in source

    assert metadata.count(AGNES_AFFILIATION) == 3


def test_cover_letter_uses_supplied_corresponding_author() -> None:
    cover = (REPO / "paper/cover_letter.md").read_text(encoding="utf-8")
    assert "Sincerely,\n\nZhuo Chen" in cover
    assert "Chalmers University of Technology" in cover
    assert "SE-412 96 Gothenburg" in cover
    assert "+46 31 772 10 00" in cover
    assert "zhuoc@chalmers.se" in cover
    assert "[DATE]" not in cover
    assert "[COMPLETE POSTAL ADDRESS" not in cover
    assert "[CORRESPONDING AUTHOR]" not in cover
    assert "[AFFILIATION]" not in cover
    assert "[EMAIL]" not in cover


def test_author_supplied_declarations_are_integrated() -> None:
    main = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    metadata = (REPO / "SUBMISSION_METADATA_TEMPLATE_V6.md").read_text(
        encoding="utf-8"
    )
    for value in (
        "This research did not receive any specific grant",
        "no known competing financial interests",
        "institutional ethics review was not required",
        "The authors have no acknowledgements to declare",
        "Zhi Ling:} Conceptualization",
        "AI-assisted tools for\ncode review and language review",
    ):
        assert value in main
    assert "CRediT mapping finalized under author instruction" in metadata
    assert "Funding: This research did not receive any specific grant" in metadata
    assert "Competing interests: The authors declare that they have no known" in metadata
    assert "Acknowledgements: None." in metadata
    assert "Open-access/publication route: Subscription" in metadata
    assert "Declaration approved by every author: `YES`" in metadata
