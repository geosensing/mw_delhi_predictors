# What Predicts Women's Presence on Delhi Streets?

[Data](data/README.md) · [Planned audit study](docs/audit_study_plan.md) · [Coding prompt](docs/vision_coding_prompt.txt)

## Question and motivation

How much of women's visible presence on Delhi streets is explained by how many
people are already on the street versus built-environment features such as
sidewalks and streetlights? This repository contains an offline pilot study on
299 New Delhi street photographs, alongside an imagery-coverage check and
pre-analysis protocol for a planned linkage to restricted
[Safetipin](https://reproducibility.worldbank.org/catalog/565) street-safety
audits (26,560 Delhi NCR visits, November 2013–January 2016).

Two scope limits apply up front:

1. **Photo detections, not Safetipin ratings.** The runnable pilot predicts
   whether a vision model (Muse) detected at least one female pedestrian in a
   street photograph. No Safetipin audit labels enter the current models.
2. **Co-detection, not a causal effect.** More people in a frame mechanically
   create more chances to see at least one woman even when the female share of
   pedestrians is constant. The composition check separates that mechanical
   crowd effect from changes in gender mix.

## Data and research design

- **Pilot dataset (`data/build/pilot.csv`):** 299 New Delhi street photos
  (2015–2021) from [Global Streetscapes](https://huggingface.co/datasets/NUS-UAL/global-streetscapes/tree/7bd2e7697a3cb5f74ff05bd718babdb927f8b60d/data/parquet)
  with at least one person or rider detected by Mask2Former, paired with Muse
  pedestrian counts from the companion study
  [`geosensing/mw_crowdphotos`](https://github.com/geosensing/mw_crowdphotos).
- **Outcome and predictors:** binary indicator for whether Muse counted at
  least one female pedestrian (`women_count > 0`, positive in 44 of 299
  photos). Predictors are `ln(1 + P)` where `P` is Mask2Former people plus
  riders (a separate detector from the outcome), `ln(1 + M)` where `M` is Muse
  male pedestrians, and binary indicators for any detected sidewalk or
  streetlight pixels.
- **Spatial cross-validation:** hold out each 300 m × 300 m grid cell in UTM
  Zone 43N (36 cells). Exclude training photos within 100 m of any held-out
  photo or sharing an OpenStreetMap road ID. Models are fit with
  L2-regularized logistic regression (`C = 1`) and compared by held-out Brier
  score (average squared probability error; lower is better). Pooled AUC is
  reported in `outputs/predictions.csv` but can be distorted across splits
  with different training base rates; use Brier for comparisons.
- **Sensitivity checks:** `exclude_cluster` drops nine 2017 frames taken at
  nearly identical coordinates (which account for 90 of 138 total female
  pedestrian sightings); `road_visible` restricts to the 287 frames with
  positive detected road pixels.

## Key findings

### 1. Crowd counts drive prediction; sidewalk and streetlight detections add little

On all 299 photos, the fitted two-predictor log odds are
`−4.926 + 1.123 ln(1 + P) + 1.236 ln(1 + M)` (convert log odds `z` to
probability via `1 / (1 + exp(−z))`). Dropping male pedestrian count from the
four-predictor (`extended`) model raises held-out Brier error by **17.1%** on
all photos and **7.9%** after excluding the nine clustered 2017 frames.
Dropping sidewalk or streetlight indicators does not worsen error.

| Sample | Photos (positive) | Base Brier | Both (`P`, `M`) Brier | Extended Brier | Omit `men` | Omit `people` | Omit `sidewalk` | Omit `lamp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all` | 299 (44) | 0.1294 | 0.0904 | 0.0909 | +17.1% | +3.4% | −0.6% | +0.1% |
| `exclude_cluster` | 290 (35) | 0.1086 | 0.0892 | 0.0902 | +7.9% | +2.8% | −1.0% | −0.1% |
| `road_visible` | 287 (36) | 0.1123 | 0.0910 | 0.0917 | +9.6% | +3.0% | −0.6% | −0.1% |

Source: [outputs/predictions.csv](outputs/predictions.csv) and
[outputs/predictor_importance.csv](outputs/predictor_importance.csv).

### 2. Higher presence on crowded streets mostly reflects crowd size

Excluding the nine clustered 2017 frames, the pooled female share among
Muse-classified pedestrians is `p = 48 / 329 = 14.6%`. Holding `p` constant
and keeping each photo's observed count `n` of classified pedestrians gives a
mechanical benchmark `mean(1 − (1 − p)^n)` for the fraction of photos with at
least one woman. Among frames with 8+ detected people, observed presence
(**30.7%**) closely matches this constant-share benchmark (**29.2%**).

| Crowd size (`P`) | Photos | Observed presence | Constant-share benchmark | Observed female share |
|---|---:|---:|---:|---:|
| 1–3 | 110 | 4.5% (5/110) | 6.4% | 11.8% (6/51) |
| 4–7 | 105 | 6.7% (7/105) | 8.4% | 13.2% (9/68) |
| 8+ | 75 | 30.7% (23/75) | 29.2% | 15.7% (33/210) |

Source: [outputs/crowd_composition.csv](outputs/crowd_composition.csv)
(`exclude_cluster` sample). Note that `M` and the outcome share a classifier
and visibility conditions, and group travel can violate independence.

### 3. Archived street-photo coverage during the 2013–2016 audit window is sparse

Of 1,371 Global Streetscapes frames tagged New Delhi, India, only **157** fall
inside the Safetipin audit months (November 2013–January 2016), all from two
days in 2015 (152 on 2015-09-06; 5 on 2015-11-26). Only **7** early frames
match a later frame within 10 m, 25 m, or 50 m on the same OpenStreetMap road
with headings within 30°—all comparing one September 2015 Mapillary sequence
with December 2021 KartaView frames on two roads, with zero detected road
pixels in all seven early frames. See
[outputs/archive_inventory.csv](outputs/archive_inventory.csv),
[outputs/revisits.csv](outputs/revisits.csv), and
[docs/audit_study_plan.md](docs/audit_study_plan.md).

Expanding to live APIs across all of Delhi NCR (76.8–77.6 E, 28.3–28.9 N)
via KartaView v2.0 (192 tiles of 0.05° × 0.05°) and Mapillary v4 vector tiles
(`mly1_public` z=14, 1,184 tiles) yields **197,592** unique frames (**188,289**
Mapillary, **9,303** KartaView):

- **In-window (Nov 2013–Jan 2016):** **6,783** Mapillary frames across **267**
  sequences (1,136 in 2014 across 41 300 m cells; 3,858 in 2015 across 344
  cells; 1,789 in Jan 2016 across 35 cells) and **0** KartaView frames.
- **Post-2016:** **190,793** frames (**181,490** Mapillary, **9,303**
  KartaView), concentrated in 2021 (17,786), 2024 (15,907), 2025 (49,061), and
  2026 (71,072).
- **2013–2016 vs. post-2016 revisits (heading within 30°):** **822** early
  frames across **133** 300 m cells within 10 m, **1,143** across **153** cells
  within 25 m, and **1,362** across **164** cells within 50 m (compared with 7
  frames in Global Streetscapes). Note that Mapillary vector tiles do not carry
  OSM `way_id`, so Mapillary revisit counts screen on distance and heading
  alignment rather than OSM road ID.

See [outputs/ncr_imagery_coverage.csv](outputs/ncr_imagery_coverage.csv) and
[outputs/ncr_imagery_revisits.csv](outputs/ncr_imagery_revisits.csv).
`fetch_ncr_imagery.py` reads `MAPILLARY_TOKEN` from the environment or
`~/.config/mapillary/auth.json`.

### 4. Across five Delhi datasets, male crowd count leads and larger crowds under-shoot i.i.d. presence

Comparing `data/build/pilot.csv` against Delhi records from four sibling
repositories (`mw_bikecam_india`, `mw_survey_delhi`, `streetsight`, and
`mw_streetview`; 5,431 total geocoded frames) under the same 300 m UTM Zone 43N
spatial holdouts with 100 m buffers shows two consistent patterns:

- **Crowd count drives held-out prediction across all large sources:** on all
  geocoded frames, `ln(1 + men)` reduces held-out Brier error by **21.7%** in
  `survey_delhi` (n=1,948), **17.8%** in `streetsight_delhi` (n=769), and
  **9.9%** in `bikecam_delhi` (n=2,274). Adding street-infrastructure indicators
  does not improve over `men` in `pilot_streetscapes` or `streetsight_delhi`,
  and adds a modest +1.3 percentage points of Brier skill in `bikecam_delhi`
  (driven mainly by `bus_station` and `footpath`).
- **Female share is 15%–20%, but larger crowds show spatial clustering:**
  pooled female pedestrian share is 14.6% (`pilot`, ex-2017), 15.8%
  (`streetview`), 18.0% (`survey`), 19.2% (`streetsight`), and 20.1%
  (`bikecam`). In all three large datasets, observed female presence in 4–7 and
  8+ pedestrian crowds falls **7–29 percentage points below** the i.i.d.
  constant-share benchmark `mean(1 − (1 − p)^n)`, indicating gender clustering
  across scenes rather than independent arrivals.

See [outputs/expanded_sources.csv](outputs/expanded_sources.csv),
[outputs/expanded_predictions.csv](outputs/expanded_predictions.csv),
[outputs/expanded_predictor_importance.csv](outputs/expanded_predictor_importance.csv),
and [outputs/expanded_crowd_composition.csv](outputs/expanded_crowd_composition.csv).

### 5. Large-N spatial-zone and cross-source OOS benchmark (5,132 geocoded frames)

Pooling all four geocoded Delhi datasets (`bikecam_delhi`, `survey_delhi`,
`streetsight_delhi`, `streetview_delhi`; **5,132** frames, **1,185** positive)
with uniform OpenStreetMap transit, POI, and road-network features under
10-fold contiguous spatial-zone CV (2 km blocks, 500 m buffer) and
leave-one-source-out (LOSO) transfer shows:

- **Ex-ante predictability (no `men_count`) is real but modest, driven by local
  street density:** `osm_only` L2 logistic regression achieves **+5.12%**
  held-out Brier skill on all 5,132 frames (dominated by `road_density_250m`
  and non-highway streets; dropping `road_network` increases OOS Brier error by
  +4.0%). On the 3,043 frames with both OSM and photo-coded infrastructure
  (`bikecam` + `streetsight`), combining both reaches **+7.27%** Brier skill
  (vs. +4.80% OSM alone and +2.88% photo infrastructure alone).
- **Crowd size dominates presence and transfers cleanly across sources:**
  `men_only` reaches **+21.80%** spatial-zone Brier skill (calibration slope
  0.995; +22.50% with OSM + source FE) and transfers across completely
  different cameras, years, and annotators (`+21.7%` recalibrated skill on
  `survey_delhi`, `+18.1%` on `streetsight_delhi`, `+10.0%` on `bikecam_delhi`,
  calibration slopes `0.94–1.05`). Regularized logistic regression consistently
  outperforms `HistGradientBoostingClassifier` OOS.
- **OSM built-environment features do not predict female share OOS:** on the
  2,907 occupied frames, binomial L2 logistic regression of
  `women / (women + men)` has **−1.91%** (`osm_only`) and **−0.97%**
  (`osm_plus_source_fe`) held-out weighted Brier skill. Built-environment
  features predict *foot traffic*, not the *gender ratio* of pedestrians.

See [outputs/oos_spatial_benchmark.csv](outputs/oos_spatial_benchmark.csv),
[outputs/oos_cross_source.csv](outputs/oos_cross_source.csv), and
[outputs/oos_feature_effects.csv](outputs/oos_feature_effects.csv). Run
`make oos` to rebuild from cached Overpass layers and sibling repositories.

### 6. External NCR out-of-sample test (1,040 stratified 2024–2026 Mapillary frames)

To test generalization on brand-new Delhi NCR neighborhoods, we sampled up to
two non-panoramic 2024–2026 Mapillary frames per 1 km UTM Zone 43N cell across
all **521** covered cells (**424** completely unseen cells with zero overlap
against the 5,132 training frames), screened all **1,040** frames locally with
frozen `YOLO11s` (**492** detector-positive), and counted all 492 positive
frames via `muse-spark-1.3` (`$2.27` total reported spend, `0` failures). All
1,040 photos, manifests, detections, counts, and SHA-256 checksums are archived
in a **restricted Zenodo deposition**:
[doi:10.5281/zenodo.25769785](https://doi.org/10.5281/zenodo.25769785)
([receipt](outputs/zenodo_archive.json)).

- **External OOS transfer (trained strictly on the 5,132 Phase 1 frames):**
  outer-NCR car-mounted imagery has a lower base rate (`2.4%` overall, `5.1%`
  on YOLO-positive frames; 25 women-positive frames), yet `men_only` L2
  logistic regression transfers with recalibrated Brier skill **+4.14%**
  overall (**+4.02%** on YOLO-positive frames, calibration slope `1.04`).
  Combining crowd count and OSM features via `gbdt` (`men_plus_osm`) achieves
  the best external skill on every slice: **+5.62%** overall, **+4.07%** on the
  424 unseen 1 km cells, and **+5.72%** on YOLO-positive frames (calibration
  slope `1.08`). Ex-ante `osm_only` (`gbdt`) retains positive skill
  (**+1.42%** overall, **+2.59%** on YOLO-positive frames).
- **Crowd composition replicates externally:** pooled female pedestrian share
  is **15.84%** (32 women / 202 classified pedestrians), matching
  `streetview_delhi` (15.79%) and reproducing the same negative presence gap in
  larger crowds (`4–7` bin: 46.2% observed vs. 58.2% i.i.d. benchmark,
  `−12.1 pp`).

See [outputs/external_ncr_oos.csv](outputs/external_ncr_oos.csv),
[outputs/external_ncr_composition.csv](outputs/external_ncr_composition.csv),
and [outputs/zenodo_archive.json](outputs/zenodo_archive.json).

## Reproduce

The pilot analysis runs offline from `data/build/pilot.csv` with no external
data or API keys:

```sh
python3 -m pip install -r requirements.txt
make check
```

`make check` runs `make analysis` (rebuilding `outputs/predictions.csv`,
`outputs/predictor_importance.csv`, and `outputs/crowd_composition.csv`), the
unit test suite (`tests/`), and `black`, `isort`, and `flake8`.

To rebuild the Global Streetscapes archive tables (`outputs/archive_inventory.csv`
and `outputs/revisits.csv`), download the pinned Parquet snapshot linked above
and run `make archive` (or pass the Parquet directory to each script directly).
To refresh the Delhi NCR KartaView/Mapillary metadata tables, run `make imagery`
(set `MAPILLARY_TOKEN` to include Mapillary v4). To rebuild the five-source
Delhi comparison from sibling checkouts, run `make expanded`.

## Files and pipeline

| Path | Contents |
|---|---|
| `data/build/pilot.csv` | 299-photo analysis table with precomputed spatial splits; see [data/README.md](data/README.md) |
| `data/raw/safetipin/` | Ignored by Git; local landing folder for restricted Safetipin audit files |
| `data/raw/imagery/` | Ignored by Git; resumable per-tile `.jsonl.gz` checkpoints and `frame.parquet` |
| `data/extracted/` | Ignored by Git; parsed `ncr_imagery_metadata.parquet`, `SCHEMA.json`, and `CHECKSUMS` |
| `docs/audit_study_plan.md` | Pre-analysis protocol for linking Safetipin audits and staged imagery |
| `docs/vision_coding_prompt.txt` | Blind street-feature coding prompt for human and model validation |
| `scripts/paths.py` | Central paths and pinned Global Streetscapes snapshot revision |
| `scripts/inventory_archive.py` | Counts New Delhi Global Streetscapes frames by provider and audit window |
| `scripts/match_revisits.py` | Pairs in-window (2015) and later (2021) frames on the same road and heading |
| `scripts/fetch_ncr_imagery.py` | Resumable tiled metadata fetcher for KartaView v2.0 and Mapillary v4 over Delhi NCR |
| `scripts/parse_ncr_imagery.py` | Offline parser producing typed Parquet, `SCHEMA.json`, `CHECKSUMS`, and NCR coverage/revisit CSVs |
| `scripts/predict_presence.py` | Builds `data/build/pilot.csv` (optional) and fits spatially held-out logistic models |
| `scripts/interpret_predictors.py` | Computes leave-one-predictor-out Brier importance and crowd composition benchmarks |
| `scripts/compare_delhi_sources.py` | Cross-source spatial prediction and constant-share crowd decomposition across five Delhi datasets |
| `outputs/archive_inventory.csv` | Frame and sequence counts by source and period (Global Streetscapes) |
| `outputs/revisits.csv` | Seven screened 2015–2021 revisit pairs with pixel-share features (`_pct`) |
| `outputs/ncr_imagery_coverage.csv` | NCR-wide KartaView coverage by period and year (frames, sequences, OSM ways, 300 m cells) |
| `outputs/ncr_imagery_revisits.csv` | NCR-wide 2013–2016 vs. post-2016 and cross-year post-2016 revisit counts |
| `outputs/predictions.csv` | Held-out Brier scores, AUCs, and full-sample logistic coefficients (pilot) |
| `outputs/predictor_importance.csv` | Percentage change in held-out Brier error when omitting each predictor (pilot) |
| `outputs/crowd_composition.csv` | Observed female presence vs. constant-share benchmark by crowd size (pilot) |
| `outputs/expanded_sources.csv` | Sample sizes, base rates, female shares, and spatial cell counts across five Delhi sources |
| `outputs/expanded_predictions.csv` | Spatially held-out Brier scores, Brier skill, AUCs, and coefficients across sources |
| `outputs/expanded_predictor_importance.csv` | Leave-one-predictor-out Brier importance for sources with infrastructure features |
| `outputs/expanded_crowd_composition.csv` | Constant-share crowd decomposition across five Delhi sources |
| `tests/` | Unit tests for date windows, revisit screening, spatial buffers, imagery checkpoints, and composition denominators |

## Related repositories

- [`geosensing/mw_crowdphotos`](https://github.com/geosensing/mw_crowdphotos) — Global 101-city street-photo pedestrian study (supplies the coded New Delhi photo counts used to build `data/build/pilot.csv`).
- [`geosensing/mw_survey_delhi`](https://github.com/geosensing/mw_survey_delhi) — Delhi street-survey study on missing women.
- [`geosensing/mw_bikecam_india`](https://github.com/geosensing/mw_bikecam_india) — Wearable-camera study across four Indian cities.
- [`geosensing/streetsense`](https://github.com/geosensing/streetsense) — Source of the litter rubric adapted in `docs/vision_coding_prompt.txt`.
