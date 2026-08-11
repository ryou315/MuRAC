# Paper source-data status

`current/` contains the byte-preserved RR3 base source-data set, frozen
reviewer-driven V5 reports, and the additive reviewer-driven V6 namespace.
Base files remain copied byte-for-byte from the prior submission package. The
`current/reviewer_v5/` records remain covered by their 27-entry SHA-256 manifest
(`0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7`).
The `current/reviewer_v6/` oracle, matched-frontier, utility, horizon-adapted,
and horizon-frontier compact reports are covered by the sealed 80-entry ledger
(`f6f288c28f9759390b1321d84c50126cdafbc0be45269f09e16afdc3adfb4cce`).
The V6 namespace is additive and does not rewrite V5 or RR3 evidence.

Superseded top-level paper inputs were moved to `../legacy/source_data/`. They are retained
only for provenance comparison, are outside the current LaTeX dependency graph,
and must not be used to regenerate current empirical labels, tables, figures,
or PDFs.
