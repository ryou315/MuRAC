# MuRAC Reviewer-Driven V6 Submission Checklist

This checklist is fail-closed. Scientific, manuscript, validation, and package
items must be checked from direct evidence before the final package builder can
emit a non-smoke archive. Author-controlled fields remain explicit upload gates
but are not fabricated by the scientific pipeline.

## Scientific completion

- [x] Frozen V5 commit and all 27 accepted V5 source-data hashes reverified.
- [x] Retrospective oracle-damage positive control completed and accepted.
- [x] Exact matched-token, matched-accuracy, and Pareto analyses completed.
- [x] Frozen-margin and post-hoc frozen-grid utility sensitivity completed.
- [x] Horizon-adapted 1024/2048/4096 orchestration and analysis completed with every count, view, margin, and final-test gate passing.
- [x] Controller-only horizon matched-token, matched-accuracy, and Pareto replay completed from the frozen horizon-adapted weights, with strict-caliper failures retained as N/A.
- [x] Compact V6 source-data namespace sealed with a self-verifying SHA-256 ledger.
- [x] Frozen V5/RR3 hashes reverified unchanged after all V6 integration.

## Manuscript requirements

- [x] Abstract, Results, Discussion, and Conclusion reflect the final
  horizon-adapted evidence, retrospective oracle boundary, and known-results
  MATH-500 caveat without output-guided V6 retuning.
- [x] Results reordered around existence, predictability, learned exploitability, oracle headroom, long horizon, and confirmation.
- [x] Confirmation terminology, declared accounting boundary, and consolidated AI disclosure corrected.
- [x] Functional baseline names and matched-framework adaptation limits retained.
- [x] GPQA Route B removal implemented across manuscript, supplement, figures,
  tables, macros, current source data, metadata, and package namespace.
- [x] Main and supplementary tables, figures, source mapping, cover letter, highlights, revision report, and tracker agree with final V6 artifacts.
- [x] `FINAL_V6_REVISION_REPORT.md` completed with residual reviewer risks.

## Validation and packaging

- [x] Complete server pytest, Ruff, scientific audits, and artifact validators pass at the final source commit.
- [x] Clean-clone main and supplement LaTeX builds pass with no undefined references or overfull content.
- [x] Every page of both final PDFs passes visual and text-extraction QA.
- [x] Hostile-claim, citation, credential, restricted-content, dependency, and provenance audits pass.
- [x] Exact highlights file contains 3--5 lines, each no more than 85 characters including spaces, and the rebuilt DOCX matches it.
- [x] Current Elsevier AI declaration and deterministic-figure boundary pass the scientific disclosure audit; any actual generative-image use has a tool/version/use disclosure in each affected caption.
- [x] Independent academic-paper-reviewer re-review completed and actionable findings repaired or transparently retained.
- [x] V6 package smoke passes CRC, manifest, Git-bundle, source-ZIP, sidecar, and safety verification; the same verifier is ready for the post-build final archive.

The non-smoke builder consumes only the pre-build gates above. The emitted
outer ZIP, manifest, source archives, Git bundle, and SHA-256 sidecars are
reverified after assembly as a separate delivery audit; that post-build
evidence is not a precondition for constructing the archive it verifies.
Run the independent delivery audit with:

```text
python scripts/verify_submission_package_v6.py \
  --outer-zip <MuRAC_Submission_Reviewer_V6.zip> \
  --sidecar <MuRAC_Submission_Reviewer_V6.zip.sha256> \
  --report <FINAL_PACKAGE_VERIFICATION_V6.json>
```

Smoke verification uses the same command with `--allow-smoke`; final delivery
verification must omit that flag and therefore rejects incomplete scientific
records.

## Author-controlled fields

- [x] GPQA Route B removal approved and implemented on 2026-08-11.
- [x] Final author order, names, affiliations, ORCIDs, corresponding-author
  email, official institutional postal address, and switchboard supplied.
- [x] CRediT mapping finalized plus no-funding and no-competing-interest
  statements supplied under author instruction.
- [x] Every author approves the final manuscript, ethics, acknowledgements,
  AI-assistance declaration, and submission.
- [x] Manuscript-preparation AI purpose supplied and deterministic figure audit
  confirms no recorded generative-image use.
- [x] Every author approves the exact Elsevier-style AI declaration covering
  code review, language review, and human responsibility.
- [ ] Public repository URL, release identifier, licences, and public/private
  boundary supplied and tested; archival DOI/accession is recommended if
  available.
- [x] Research Article/regular-submission selection, subscription route, and
  cover-letter signatory recorded; no suggested/opposed reviewers supplied.
- [x] Every author approves the exact PDFs, editable source, source-data
  archive, and upload package.
- [ ] Originality and exclusive-submission declaration confirmed immediately
  before upload.
