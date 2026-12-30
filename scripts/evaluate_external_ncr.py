"""Evaluate Phase 1 Delhi models on 2024-2026 Mapillary NCR external frames."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from scripts.compare_delhi_sources import compute_classified_composition
from scripts.fetch_osm_features import attach_osm_features
from scripts.paths import (
    DELHI_POOLED_PARQUET,
    EXTERNAL_NCR_COMPOSITION_CSV,
    EXTERNAL_NCR_OOS_CSV,
    RAW_DIR,
)
from scripts.run_oos_benchmark import (
    OSM_FEATURES,
    _calibration_stats,
    _fit_predict_binary,
)

SAMPLE_DIR = RAW_DIR / "mapillary_sample"


def load_external_ncr_dataset(sample_dir=SAMPLE_DIR):
    manifest = pd.read_csv(sample_dir / "manifest.csv", dtype={"image_id": str})
    yolo = pd.read_csv(sample_dir / "yolo_detections.csv", dtype={"image_id": str})
    muse = pd.read_csv(sample_dir / "muse_counts.csv")
    muse["image_id"] = (
        muse["image"].astype(str).str.replace(r"\.[^.]+$", "", regex=True)
    )

    df = manifest.merge(yolo, on="image_id", how="inner")
    muse_cols = [
        "image_id",
        "women_count",
        "men_count",
        "women_twowheeler",
        "men_twowheeler",
        "unclear_count",
    ]
    df = df.merge(
        muse[muse_cols].drop_duplicates(subset=["image_id"]),
        on="image_id",
        how="left",
    )

    # Keep all YOLO-negative frames (0 people) and all Muse-scored YOLO-positive frames.
    is_neg = df["n_person"] == 0
    for col in muse_cols[1:]:
        df.loc[is_neg, col] = 0.0
    scored = df[is_neg | df["women_count"].notna()].copy().reset_index(drop=True)
    scored["women_count"] = scored["women_count"].astype(float)
    scored["men_count"] = scored["men_count"].astype(float)
    scored["men"] = np.log1p(scored["men_count"])
    scored["people"] = np.log1p(scored["n_person"].astype(float))
    scored["seen"] = (scored["women_count"] > 0).astype(int)

    # Drop any pre-existing x_m/y_m before attach_osm_features recomputes them.
    scored = scored.drop(columns=[c for c in ("x_m", "y_m") if c in scored.columns])
    scored = attach_osm_features(scored)
    return scored


def evaluate_external(train_df, ext_df):
    slices = [
        ("external_all", ext_df),
        (
            "external_unseen_1km",
            ext_df[ext_df["is_unseen_1km_cell"]].reset_index(drop=True),
        ),
        (
            "external_detector_occupied",
            ext_df[ext_df["n_person"] >= 1].reset_index(drop=True),
        ),
    ]
    feature_sets = {
        "osm_only": OSM_FEATURES,
        "men_only": ["men"],
        "men_plus_osm": ["men", *OSM_FEATURES],
    }

    y_tr = train_df["seen"].to_numpy()
    base_rate_tr = float(y_tr.mean())
    rows = []

    for fset_name, cols in feature_sets.items():
        x_tr = train_df[cols].to_numpy(dtype=float)
        for model_kind in ("logistic_l2", "gbdt"):
            for slice_name, te in slices:
                if te.empty:
                    continue
                y_te = te["seen"].to_numpy()
                x_te = te[cols].to_numpy(dtype=float)
                pred = np.clip(
                    _fit_predict_binary(x_tr, y_tr, x_te, model_kind),
                    1e-6,
                    1.0 - 1e-6,
                )
                base_rate_te = float(y_te.mean())
                brier_tr_base = brier_score_loss(y_te, np.full(len(y_te), base_rate_tr))
                brier_te_base = brier_score_loss(y_te, np.full(len(y_te), base_rate_te))
                brier = brier_score_loss(y_te, pred)
                ll = log_loss(y_te, pred)
                c_int, c_slope = _calibration_stats(y_te, pred)
                logit_p = np.log(pred / (1.0 - pred))
                delta = np.log(
                    np.clip(base_rate_te, 1e-6, 1 - 1e-6)
                    / (1.0 - np.clip(base_rate_te, 1e-6, 1 - 1e-6))
                ) - np.log(
                    np.clip(pred.mean(), 1e-6, 1 - 1e-6)
                    / (1.0 - np.clip(pred.mean(), 1e-6, 1 - 1e-6))
                )
                p_recal = 1.0 / (1.0 + np.exp(-(logit_p + delta)))
                recal_brier = brier_score_loss(y_te, p_recal)
                rows.append(
                    dict(
                        slice=slice_name,
                        feature_set=fset_name,
                        model=model_kind,
                        train_n=len(train_df),
                        test_n=len(te),
                        test_positive=int(y_te.sum()),
                        test_pos_pct=100.0 * base_rate_te,
                        test_cells_1km=int(te["cell_1km"].nunique()),
                        brier=brier,
                        brier_skill_vs_train_base_pct=100.0
                        * (1.0 - brier / brier_tr_base),
                        recal_brier=recal_brier,
                        recal_skill_vs_test_base_pct=100.0
                        * (1.0 - recal_brier / brier_te_base),
                        log_loss=ll,
                        cal_intercept=c_int,
                        cal_slope=c_slope,
                    )
                )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    args = parser.parse_args(argv)

    train_df = pd.read_parquet(DELHI_POOLED_PARQUET)
    ext_df = load_external_ncr_dataset(args.sample_dir)
    oos_df = evaluate_external(train_df, ext_df)
    comp_df = pd.DataFrame(compute_classified_composition(ext_df))

    EXTERNAL_NCR_OOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    oos_df.to_csv(EXTERNAL_NCR_OOS_CSV, index=False, float_format="%.6f")
    comp_df.to_csv(EXTERNAL_NCR_COMPOSITION_CSV, index=False, float_format="%.6f")

    print(
        f"External NCR scored: {len(ext_df)} frames "
        f"({int((ext_df['n_person'] >= 1).sum())} YOLO-positive, "
        f"{int(ext_df['seen'].sum())} women-positive, "
        f"{ext_df['cell_1km'].nunique()} 1 km cells)",
        file=sys.stderr,
    )
    print(f"Wrote {len(oos_df)} rows -> {EXTERNAL_NCR_OOS_CSV}", file=sys.stderr)
    print(
        f"Wrote {len(comp_df)} rows -> {EXTERNAL_NCR_COMPOSITION_CSV}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
