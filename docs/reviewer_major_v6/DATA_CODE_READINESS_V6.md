# V6 data and code readiness audit

**Audit date:** 2026-08-10

The scientific source package supports reconstruction of formatted results and
recomputation of policy comparisons from frozen aggregates and the available
text-free rows without redistributing benchmark text, prompts, generations,
hidden states, base-model weights, or credentials. Horizon-prediction AUPRC,
Brier, ECE, and clustered intervals are traceable to sealed aggregate reports,
but independent statistical recomputation requires per-prefix labels and scores
retained in the external formal artifact roots and excluded from the compact
archive. A durable public release is not claimed until the authors supply and
approve the repository record.

## Evidence map

| Evidence family | Package status | Supports | Final author action |
|---|---|---|---|
| Frozen configs, cohort locks, code commits, environment records, and SHA-256 ledgers | Included | Protocol and provenance | Archive the exact final commit and manifest |
| Text-free checkpoint/policy rows and compact JSON/CSV reports | Included, with horizon-prediction per-prefix rows external | Formatted tables/figures, policy contrasts, operating curves, and aggregate prediction audit | Deposit under the final record; decide whether per-prefix prediction rows can be added |
| Training/evaluation/plotting/audit code and Route-B source archive | Included in final build plan | Recalculation and software review | Select and approve a software licence |
| Redistributable controller weights | Not in compact source | Exact controller replay | Approve redistribution and archive weights or state the justified exclusion |
| MATH, AIME, and model inputs | Identifiers and immutable revisions only | Upstream generation | Cite official providers; do not relicense third-party inputs |
| Raw generations and hidden-state arrays | Excluded from compact submission | Upstream regeneration/feature reconstruction | Decide which legally redistributable subsets, if any, may be archived |
| Repository, DOI, version, and licences | **AUTHOR INPUT REQUIRED** | Durable access and citation | Create and test the final archival landing page |

## Required archival record

The final repository record should provide a persistent DOI or accession,
title, creators, affiliations, abstract, release version, publication year,
licence/rights, file list with sizes, README/data dictionary, provenance,
software environment, relation to the manuscript, and a preferred DataCite-style
citation. The DOI or anonymous reviewer route must be tested outside the
depositor account. A GitHub URL or temporary cloud link alone is insufficient.

## FAIR status

- **Findable:** file names, source mapping, hashes, and versioned commits exist;
  the public persistent identifier is missing.
- **Accessible:** the compact package contains redistributable derived evidence;
  durable public/reviewer access remains open.
- **Interoperable:** accepted source data use CSV, JSON, JSONL, YAML, LaTeX, and
  SHA-256 manifests with machine-readable schemas or documented fields.
- **Reusable:** methods, exclusions, revisions, and processing code are recorded;
  author-approved software/data licences and controller-weight rights remain
  unresolved.

## Submission blockers

1. Repository name, DOI/persistent URL, release version, and licences.
2. Author/institution decision on redistributable controller weights and raw
   MATH/AIME trajectory subsets.
3. Confirmation that the final repository file hashes exactly match the cited
   package and that no credential or restricted benchmark content is present.

Until these items are resolved, the package is scientifically reviewable but
must remain labelled `AUTHOR INPUT REQUIRED`, not portal-ready.
