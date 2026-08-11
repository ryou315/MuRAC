# Build instructions

The source uses Elsevier's `elsarticle` class and numerical reference style.
All paths are relative to this directory.

Recommended Tectonic build:

```powershell
tectonic -X compile --outdir build_main --keep-logs main.tex
tectonic -X compile --outdir build_supplement --keep-logs supplement.tex
```

Equivalent TeX Live build:

```powershell
latexmk -pdf main.tex
latexmk -pdf supplement.tex
```

The authoritative reviewer-v6 source commit is the `git rev-parse HEAD` value
recorded in the final package QA record, README, complete-history Git bundle,
and source ZIP. The RR3 ZIP and bundle are immutable historical inputs rather
than the final source snapshot; their required SHA-256 values are enforced by
the package builder. The frozen MATH/AIME operating-point selection commit is
`9a446a338bd47a0be6fdf9cbc9f4fd56eee94a6a`. Historical RR3 inputs are verified
only as immutable local provenance anchors; GPQA empirical reporting and
GPQA-named result artifacts are excluded from the Route-B submission namespace.

Before portal upload, complete and approve every author-controlled field in
`FINAL_AUTHOR_ACTION_REQUIRED.md` and `AUTHOR_INPUT_REQUIRED.md`, insert the
final repository URL/DOI and licence, rebuild the PDFs, render them for visual
inspection, and regenerate the SHA-256 manifest. GPQA Route B is already
implemented and must remain intact.
The supplied scientific package contains the author records provided on
11 August 2026, including the Chalmers correspondence address and institutional
switchboard, and deliberately retains only unresolved author-controlled
declaration and repository placeholders.
