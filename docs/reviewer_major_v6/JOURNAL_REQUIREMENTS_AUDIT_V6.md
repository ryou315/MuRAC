# Neurocomputing/Elsevier submission-requirements audit

**Verified:** 2026-08-10  
**Scope:** official Elsevier requirements accessible without portal login

## Verified requirements

1. Elsevier's [current highlights guidance](https://www.elsevier.support/publishing/answer/how-do-i-include-highlights-with-my-manuscript)
   specifies three to five highlights, no more than 85 characters including
   spaces per highlight, submitted as a separate editable source file unless a
   journal guide states otherwise. The current MuRAC file has five lines, each
   60--70 characters before the final horizon-result rewrite. The final audit
   must recount characters in the exact uploaded file and rebuild the DOCX.
2. Elsevier's [generative-AI policy for journals](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals),
   updated June 2026, requires a separate declaration immediately before the
   references when AI tools materially support manuscript preparation. It must
   name the tool, describe its purpose, state human review, and retain human
   responsibility. AI used in the research process must also be described in
   Methods. The current manuscript satisfies the location and responsibility
   structure, subject to final author approval of the exact wording.
3. The same policy requires caption-level disclosure if a generative-AI tool
   generated or altered an image. Repository figures are deterministic vector
   or plotting-code renders from scientific inputs, not generative-image-model
   outputs. Authors must confirm this fact. If any generative image tool was in
   fact used, the affected caption must name the tool/version and explain its
   use before submission.

## Unverified journal-specific fields

The current ScienceDirect Neurocomputing Guide for Authors returned HTTP 403
to the automated read-only check. Consequently, this audit does not infer the
current peer-review anonymity option, article subtype, portal declarations,
suggested-reviewer rules, or file-size limits. The corresponding author must
verify those fields in the live Guide for Authors and Editorial Manager at
upload time. The scientific package remains anonymous and labels those choices
`AUTHOR INPUT REQUIRED`.
