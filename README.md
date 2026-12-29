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

## Files and pipeline

| Path | Contents |
|---|---|
| `data/build/pilot.csv` | 299-photo analysis table with precomputed spatial splits; see [data/README.md](data/README.md) |
| `data/raw/safetipin/` | Ignored by Git; local landing folder for restricted Safetipin audit files |
| `docs/audit_study_plan.md` | Pre-analysis protocol for linking Safetipin audits and staged imagery |
| `docs/vision_coding_prompt.txt` | Blind street-feature coding prompt for human and model validation |
| `scripts/paths.py` | Central paths and pinned Global Streetscapes snapshot revision |
| `scripts/inventory_archive.py` | Counts New Delhi Global Streetscapes frames by provider and audit window |
| `scripts/match_revisits.py` | Pairs in-window (2015) and later (2021) frames on the same road and heading |
| `scripts/predict_presence.py` | Builds `data/build/pilot.csv` (optional) and fits spatially held-out logistic models |
| `scripts/interpret_predictors.py` | Computes leave-one-predictor-out Brier importance and crowd composition benchmarks |
| `outputs/archive_inventory.csv` | Frame and sequence counts by source and period |
| `outputs/revisits.csv` | Seven screened 2015–2021 revisit pairs with pixel-share features (`_pct`) |
| `outputs/predictions.csv` | Held-out Brier scores, AUCs, and full-sample logistic coefficients |
| `outputs/predictor_importance.csv` | Percentage change in held-out Brier error when omitting each predictor |
| `outputs/crowd_composition.csv` | Observed female presence vs. constant-share benchmark by crowd size |
| `tests/` | Unit tests for date windows, revisit screening, spatial buffers, and composition denominators |

## Related repositories

- [`geosensing/mw_crowdphotos`](https://github.com/geosensing/mw_crowdphotos) — Global 101-city street-photo pedestrian study (supplies the coded New Delhi photo counts used to build `data/build/pilot.csv`).
- [`geosensing/mw_survey_delhi`](https://github.com/geosensing/mw_survey_delhi) — Delhi street-survey study on missing women.
- [`geosensing/mw_bikecam_india`](https://github.com/geosensing/mw_bikecam_india) — Wearable-camera study across four Indian cities.
- [`geosensing/streetsense`](https://github.com/geosensing/streetsense) — Source of the litter rubric adapted in `docs/vision_coding_prompt.txt`.
