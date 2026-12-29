"""Shared paths and archive snapshot constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BUILD_DIR = DATA_DIR / "build"
OUTPUTS_DIR = ROOT / "outputs"

PILOT_CSV = BUILD_DIR / "pilot.csv"
PREDICTIONS_CSV = OUTPUTS_DIR / "predictions.csv"
IMPORTANCE_CSV = OUTPUTS_DIR / "predictor_importance.csv"
COMPOSITION_CSV = OUTPUTS_DIR / "crowd_composition.csv"

ARCHIVE_REV = "7bd2e7697a3cb5f74ff05bd718babdb927f8b60d"
HF_CACHE_DIR = Path.home() / ".cache/huggingface/hub"
DEFAULT_ARCHIVE_DIR = (
    HF_CACHE_DIR
    / f"datasets--NUS-UAL--global-streetscapes/snapshots/{ARCHIVE_REV}/data/parquet"
)
CROWDPHOTOS_CSV = ROOT.parent / "mw_crowdphotos/outputs/coded_photo_place_metadata.csv"
