# Data

| Path | What it is | Status |
|---|---|---|
| `data/build/pilot.csv` | 299 New Delhi street photos (2015–2021) with Muse pedestrian counts, Mask2Former person/rider counts, segmentation flags, and precomputed spatial cross-validation splits | Tracked in Git |
| `data/raw/mapillary_sample/` | 1,040 stratified 2024–2026 Mapillary NCR street photos across 521 1 km cells (424 unseen), YOLO11s detections, and Muse (`muse-spark-1.3`) counts | Ignored by Git; restricted archive at [doi:10.5281/zenodo.25769785](https://doi.org/10.5281/zenodo.25769785) |
| `data/raw/safetipin/` | Restricted Safetipin Delhi NCR audit records (26,560 visits, Nov 2013–Jan 2016) | Ignored by Git; request from [World Bank Reproducibility Package 565](https://reproducibility.worldbank.org/catalog/565) |

## Rebuilding `data/build/pilot.csv`

The public analysis starts from `data/build/pilot.csv` and runs offline. To
rebuild `data/build/pilot.csv` from upstream sources, run:

```sh
python3 -c 'from scripts.predict_presence import prepare_data; prepare_data()'
```

This step requires two external inputs not stored in this repository:

1. The sibling [`geosensing/mw_crowdphotos`](https://github.com/geosensing/mw_crowdphotos)
   checkout at `../mw_crowdphotos/outputs/coded_photo_place_metadata.csv`.
2. The pinned [Global Streetscapes](https://huggingface.co/datasets/NUS-UAL/global-streetscapes/tree/7bd2e7697a3cb5f74ff05bd718babdb927f8b60d/data/parquet)
   Parquet snapshot (`simplemaps.parquet`, `metadata_common_attributes.parquet`,
   `osm.parquet`, `segmentation.parquet`, and `places365.parquet`) in the
   Hugging Face cache.

## Privacy and spatial splits

`data/build/pilot.csv` omits raw camera coordinates (`lat`, `lon`) and photo
identifiers. To keep spatial cross-validation reproducible without publishing
coordinates, `prepare_data()` precomputes one role column (`fit`, `test`, or
`skip`) per 300 m UTM Zone 43N grid cell for each analysis sample (`all`,
`exclude_cluster`, `road_visible`). Training rows within 100 m of any held-out
photo or sharing an OpenStreetMap road ID are marked `skip`.
