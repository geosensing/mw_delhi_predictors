# Planned Safetipin Audit Study

This document records the pre-analysis protocol for linking restricted
Safetipin street-safety audits in Delhi NCR with archived street photographs.
No Safetipin records are stored in this repository yet.

## Target dataset

- **Unit of analysis:** one Safetipin audit visit.
- **Source:** [World Bank Reproducibility Package 565](https://reproducibility.worldbank.org/catalog/565),
  covering 26,560 audits in Delhi NCR from November 2013 through January 2016.
- **Fields to request:** visit timestamps, point coordinates with their
  coordinate reference system, audit IDs, and any original audit photographs
  with permission for automated analysis.
- **Validation on arrival:** check both
  [coordinate pairs](https://microdata.worldbank.org/catalog/8299/data-dictionary/F10)
  against the point file. Keep all restricted files under gitignored
  `data/raw/safetipin/`.

## Pilot checks before scaling

1. **Match coverage and selection:** compare all audits to audits with nearby
   imagery by neighborhood, time of day, and crowd rating. Inspect candidate
   photo-to-audit pairs within 25 m on the same street, checking camera
   heading, parallel streets, and date gaps. Repeat at 10 m and 50 m. Report
   distinct streets and visits as well as image counts.
2. **Human vs. vision-model validation:** on permitted images, compare two
   independent human ratings with Muse Contributor using the
   [blind coding prompt](vision_coding_prompt.txt) (adapted from the
   `streetsense` litter rubric). Sample across camera sequences. Report
   disagreements, false positives, missed features, and unclear rates
   separately by feature (`streetlamp`, `lamp_lit`, `litter`, `sidewalk`). Use
   same-visit photos for transient features (litter and nighttime
   illumination); extend coverage for fixed infrastructure (sidewalks and lamp
   fixtures) in stages below.
3. **Out-of-sample prediction of gender use:** use crowd rating to separate
   empty streets from occupied ones. Predict the ordered gender-use rating on
   occupied streets (which can include children; see
   [Table A3](https://documents1.worldbank.org/curated/en/723631626710146405/pdf/Safety-First-Perceived-Risk-of-Street-Harassment-and-Educational-Choices-of-Women.pdf#page=61)).
   Compare time alone, then individual audit features, then image features on
   the same visits in held-out neighborhoods using mean absolute error in
   rating steps. Exclude the composite safety score because it includes the
   outcome. If matched imagery covers too few neighborhoods for held-out
   comparison, keep images for measurement checks only.

## Staged use of later archived imagery

Archive coverage during the 2013–2016 audit window is sparse: only 157 of
1,371 New Delhi Global Streetscapes frames fall in the audit months, all from
two days in 2015, and only seven align with later 2021 revisits (see
[outputs/archive_inventory.csv](../outputs/archive_inventory.csv) and
[outputs/revisits.csv](../outputs/revisits.csv)). Once the audits arrive:

- **Start with in-window photos:** record the date gap to each visit even
  within the audit window (a 2015 photo can be two years after a 2013 visit).
- **Expand in time bands:** add photos through 2018, then through 2021, then
  newer imagery if available. Retain the closest-in-time usable photo per
  visit among same-street candidates, breaking ties by distance. Keep the
  original match when extending coverage and report added visits and
  neighborhoods at each stage.
- **Separate measurement change from sample change:** where both early and
  later photos exist for the same visit, replace early photos with later ones
  holding the visits and neighborhood splits fixed. Report differences by time
  gap and imagery provider. If usable overlap is absent, label expanded
  analyses as conditional on infrastructure stability.
- **Handle occlusion and transient features explicitly:** record unobservable
  features as `unclear`, and compare results excluding frames with zero
  detected road pixels. Treat later litter and operating streetlights as
  exploratory predictors only, never as observations of historical conditions.
