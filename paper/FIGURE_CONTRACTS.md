# Major-revision figure contract

Backend: Python/matplotlib only. Final exports: editable SVG, PDF, 600-dpi TIFF,
PNG preview, source CSV/JSON, and the generating script.

## Figure 1 — method and information boundary

- Core conclusion: the deployed controller is reactive, but its archived
  repeated-continuation supervision is a horizon-pooled open-loop surrogate,
  not a state-conditional Bellman feedback target.
- Evidence chain: (a) standardized forced-answer transitions; (b) pooling by
  nominal horizon and one open-loop plan; (c) history-aware controller.
- Archetype: schematic-led composite.
- Review risks: never imply that future sampled features were observed; label
  the pathwise suffix oracle as an unavailable-information diagnostic.

## Figure 3 — full operating curves

- Core conclusion: all six learned-policy families have genuine, method-specific
  prespecified curves, and none supplies a model- and benchmark-invariant
  accuracy--token frontier; each frozen point must be read inside its full grid.
- Archetype: quantitative grid. MATH-500 is the hero column and AIME is the
  small-sample boundary column.
- Backend: Python/matplotlib exclusively for drawing, previewing, exporting, and
  visual QA.
- Final size: 183 mm wide main figure, white background, editable SVG/PDF text;
  PDF/SVG/300-dpi PNG/600-dpi LZW TIFF for Figure 3.
- Panel map: (a--b) Qwen3-8B on MATH-500 and AIME 2024--2025; (c--d)
  DeepSeek-R1-Distill-Llama-8B in the same order.
- Evidence hierarchy: hero evidence is the complete method-specific grid for all
  six learned policies; black-edged stars identify the one development- or
  calibration-selected point per curve; supplement figures isolate one policy
  family at a time for readability.
- Statistics: 136 real points in 24 method x model x dataset groups; accuracy,
  reasoning-token, total-token, and event-rate intervals use 2,000
  item-clustered percentile-bootstrap replicates with seed 20260804; decoder
  seeds are nested within items.
- Source data: the Route-B `all_learned_policy_operating_curves_v5.csv`; the
  plotting source copy must hash-match the audited non-GPQA CSV.
- Image integrity: vector-native lines/text; no raster manipulation, smoothing,
  interpolation, jitter, copied points, or filled missing values.
- Review risks: lines only connect ordered tuning grids and do not imply
  interpolation; no final-test selection; no selective curve omission;
  adaptation names retain `-style`; dataset-specific y-scales are declared;
  interval overlap is not equivalence.

## Figure 4 — damage attribution

- Core conclusion: the damage head and damage penalty are compared without
  cell-specific-margin confounding, at the full-cell development margin and
  across every common margin.
- Evidence chain: common-margin point estimates, full 2×2 curves, and paired
  full-minus-ablation intervals with Holm-adjusted families.
- Archetype: quantitative grid.
- Review risks: distinguish forced-answer transition events from latent-model
  harm; show accuracy and compute jointly; do not promote sparse event changes
  without nondegenerate uncertainty.

## Supplement Figure S7 - long-budget damage reliability

- Core conclusion: longer-horizon damage scores remain poorly calibrated, and
  their low absolute AUPRC must not be read as reliable event probability.
- Archetype: quantitative 2-by-2 grid; rows are model lineages and columns are
  adjacent 1024--2048 and 2048--4096 transitions.
- Backend: Python/matplotlib exclusively for source derivation, rendering,
  export, and visual QA.
- Evidence: ten equal-width reliability bins for each of five frozen
  controller-training seeds; zero-count bins are omitted from the drawing but
  retained in the 200-row source CSV.
- Statistics: descriptive bin means and empirical rates. Marker area encodes
  bin count; AUPRC variability is mean and sample SD across controller-training
  seeds. No evaluation interval is implied by connecting bin points.
- Natural termination: prediction uses only trajectories with an exact state
  at the interval's starting horizon; existence rates separately carry verified
  terminal correctness forward.
- Export: 183 mm wide editable SVG/PDF, 300-dpi PNG preview, 600-dpi LZW TIFF,
  source CSV, and tracked generating script.
- Review risks: do not pool controller seeds as independent samples, hide
  single-class AIME cells, smooth curves, or claim native Answer Convergence
  calibration.

## QA contract

- 183 mm maximum width, white background, restrained colorblind-safe palette.
- 5–7 pt text at final size, bold lowercase panel labels, no redundant legends.
- Each quantitative legend states items, nested seeds, metric, interval,
  baseline, and multiplicity scope.
- Source rows must trace to clean-commit reports; withdrawn v2/v3 outputs may
  appear only in clearly marked audit sensitivity panels.
