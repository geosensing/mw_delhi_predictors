"""Shared paths and archive snapshot constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = DATA_DIR / "extracted"
BUILD_DIR = DATA_DIR / "build"
OUTPUTS_DIR = ROOT / "outputs"

PILOT_CSV = BUILD_DIR / "pilot.csv"
PREDICTIONS_CSV = OUTPUTS_DIR / "predictions.csv"
IMPORTANCE_CSV = OUTPUTS_DIR / "predictor_importance.csv"
COMPOSITION_CSV = OUTPUTS_DIR / "crowd_composition.csv"

IMAGERY_RAW_DIR = RAW_DIR / "imagery"
IMAGERY_FRAME_PARQUET = IMAGERY_RAW_DIR / "frame.parquet"
NCR_IMAGERY_PARQUET = EXTRACTED_DIR / "ncr_imagery_metadata.parquet"
NCR_COVERAGE_CSV = OUTPUTS_DIR / "ncr_imagery_coverage.csv"
NCR_REVISITS_CSV = OUTPUTS_DIR / "ncr_imagery_revisits.csv"

OSM_RAW_DIR = RAW_DIR / "osm"
DELHI_POOLED_PARQUET = EXTRACTED_DIR / "delhi_pooled_features.parquet"
OOS_SPATIAL_CSV = OUTPUTS_DIR / "oos_spatial_benchmark.csv"
OOS_CROSS_SOURCE_CSV = OUTPUTS_DIR / "oos_cross_source.csv"
OOS_FEATURE_EFFECTS_CSV = OUTPUTS_DIR / "oos_feature_effects.csv"
EXTERNAL_NCR_OOS_CSV = OUTPUTS_DIR / "external_ncr_oos.csv"
EXTERNAL_NCR_COMPOSITION_CSV = OUTPUTS_DIR / "external_ncr_composition.csv"

EXPANDED_SOURCES_CSV = OUTPUTS_DIR / "expanded_sources.csv"
EXPANDED_PREDICTIONS_CSV = OUTPUTS_DIR / "expanded_predictions.csv"
EXPANDED_IMPORTANCE_CSV = OUTPUTS_DIR / "expanded_predictor_importance.csv"
EXPANDED_COMPOSITION_CSV = OUTPUTS_DIR / "expanded_crowd_composition.csv"

ARCHIVE_REV = "7bd2e7697a3cb5f74ff05bd718babdb927f8b60d"
HF_CACHE_DIR = Path.home() / ".cache/huggingface/hub"
DEFAULT_ARCHIVE_DIR = (
    HF_CACHE_DIR
    / f"datasets--NUS-UAL--global-streetscapes/snapshots/{ARCHIVE_REV}/data/parquet"
)
CROWDPHOTOS_CSV = ROOT.parent / "mw_crowdphotos/outputs/coded_photo_place_metadata.csv"
BIKECAM_DELHI_PARQUET = (
    ROOT.parent / "mw_bikecam_india/data/delhi/analysis_data.parquet"
)
SURVEY_DELHI_CSV = ROOT.parent / "mw_survey_delhi/data/batch_2808915_batch_results.csv"
STREETSIGHT_CSV = ROOT.parent / "streetsight/notebooks/outputs/combined_annotations.csv"
DELHI_ROADS_CSV = ROOT.parent / "streetsight/data/roads/delhi_roads.csv"
STREETVIEW_IMAGES_CSV = ROOT.parent / "mw_streetview/data/images.csv.gz"
STREETVIEW_LOCATIONS_CSV = ROOT.parent / "mw_streetview/data/locations.csv.gz"
