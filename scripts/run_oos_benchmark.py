"""Large-N out-of-sample benchmark for women's street presence in Delhi."""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.compare_delhi_sources import (
    load_bikecam,
    load_streetsight,
    load_streetview,
)
from scripts.fetch_osm_features import attach_osm_features
from scripts.paths import (
    DELHI_POOLED_PARQUET,
    OOS_CROSS_SOURCE_CSV,
    OOS_FEATURE_EFFECTS_CSV,
    OOS_SPATIAL_CSV,
    SURVEY_DELHI_CSV,
)

OSM_FEATURES = [
    "dist_center_km",
    "log_dist_metro_m",
    "log_dist_bus_m",
    "bus_stops_250m",
    "log_dist_commercial_m",
    "commercial_250m",
    "education_500m",
    "health_500m",
    "parks_500m",
    "worship_500m",
    "is_major_road",
    "is_residential_road",
    "road_density_250m",
]

PHOTO_INFRA_FEATURES = ["footpath", "litter", "potholes", "street_vendor"]

TIME_FEATURES = ["hour_sin", "hour_cos", "is_afternoon_evening"]

OSM_GROUPS = {
    "centrality": ["dist_center_km"],
    "transit": ["log_dist_metro_m", "log_dist_bus_m", "bus_stops_250m"],
    "commercial": ["log_dist_commercial_m", "commercial_250m"],
    "institutional": ["education_500m", "health_500m"],
    "civic_green": ["parks_500m", "worship_500m"],
    "road_network": ["is_major_road", "is_residential_road", "road_density_250m"],
}


def _parse_hour(series):
    parts = series.fillna("").astype(str).str.extract(r"^(\d{1,2}):")[0]
    return pd.to_numeric(parts, errors="coerce")


def build_pooled_delhi_frame():
    """Harmonize all 4 geocoded Delhi datasets and attach uniform OSM features."""
    bc = load_bikecam()
    bc_std = pd.DataFrame(
        {
            "source": "bikecam_delhi",
            "lat": bc["lat"],
            "lon": bc["lon"],
            "women_count": bc["women_count"],
            "men_count": bc["men_count"],
            "men": bc["men"],
            "seen": bc["seen"],
            "footpath": bc["footpath"],
            "litter": bc["litter"],
            "potholes": bc["potholes"],
            "street_vendor": bc["street_vendor"],
            "hour": pd.to_numeric(bc["frame_hour"], errors="coerce"),
        }
    )

    raw_sv = pd.read_csv(SURVEY_DELHI_CSV)
    raw_sv["total_people"] = pd.to_numeric(
        raw_sv["Answer.total_people"], errors="coerce"
    )
    raw_sv["total_men"] = pd.to_numeric(raw_sv["Answer.total_men"], errors="coerce")
    sv = raw_sv.groupby("Input.unique_id", as_index=False).agg(
        lat=("Input.lat", "first"),
        lon=("Input.long", "first"),
        exif_time=("Input.exif_time", "first"),
        people_med=("total_people", "median"),
        men_med=("total_men", "median"),
    )
    sv = sv.dropna(subset=["lat", "lon", "people_med", "men_med"]).reset_index(
        drop=True
    )
    sv_men = sv["men_med"].clip(lower=0).astype(float)
    sv_women = (sv["people_med"] - sv["men_med"]).clip(lower=0).astype(float)
    sv_std = pd.DataFrame(
        {
            "source": "survey_delhi",
            "lat": sv["lat"].astype(float),
            "lon": sv["lon"].astype(float),
            "women_count": sv_women,
            "men_count": sv_men,
            "men": np.log1p(sv_men),
            "seen": (sv_women > 0).astype(int),
            "footpath": np.nan,
            "litter": np.nan,
            "potholes": np.nan,
            "street_vendor": np.nan,
            "hour": _parse_hour(sv["exif_time"]),
        }
    )

    ss = load_streetsight()
    ss_std = pd.DataFrame(
        {
            "source": "streetsight_delhi",
            "lat": ss["lat"],
            "lon": ss["lon"],
            "women_count": ss["women_count"],
            "men_count": ss["men_count"],
            "men": ss["men"],
            "seen": ss["seen"],
            "footpath": ss["footpath"],
            "litter": ss["litter"],
            "potholes": ss["potholes"],
            "street_vendor": ss["street_vendor"],
            "hour": np.nan,
        }
    )

    gsv = load_streetview()
    gsv_std = pd.DataFrame(
        {
            "source": "streetview_delhi",
            "lat": gsv["lat"],
            "lon": gsv["lon"],
            "women_count": gsv["women_count"],
            "men_count": gsv["men_count"],
            "men": gsv["men"],
            "seen": gsv["seen"],
            "footpath": np.nan,
            "litter": np.nan,
            "potholes": np.nan,
            "street_vendor": np.nan,
            "hour": np.nan,
        }
    )

    pooled = pd.concat([bc_std, sv_std, ss_std, gsv_std], ignore_index=True)
    pooled = attach_osm_features(pooled)
    pooled["hour_sin"] = np.sin(2.0 * np.pi * pooled["hour"] / 24.0)
    pooled["hour_cos"] = np.cos(2.0 * np.pi * pooled["hour"] / 24.0)
    pooled["is_afternoon_evening"] = (pooled["hour"] >= 15).astype(float)
    pooled.loc[pooled["hour"].isna(), "is_afternoon_evening"] = np.nan

    for src in ("bikecam_delhi", "survey_delhi", "streetsight_delhi"):
        pooled[f"src_{src}"] = (pooled["source"] == src).astype(float)
    return pooled


def build_spatial_block_folds(df, block_m=2000.0, buffer_m=500.0, max_folds=10):
    """Hold out contiguous spatial zones of 2 km blocks with a 500 m buffer."""
    xy = df[["x_m", "y_m"]].to_numpy(dtype=float)
    block_coords = np.floor(xy / block_m)
    uniq_blocks, block_idx = np.unique(block_coords, axis=0, return_inverse=True)
    block_idx = block_idx.ravel()
    if max_folds is not None and len(uniq_blocks) > max_folds:
        km = KMeans(n_clusters=max_folds, n_init=10, random_state=42)
        block_fold = km.fit_predict(uniq_blocks)
        fold_ids = block_fold[block_idx]
    else:
        fold_ids = block_idx

    splits = []
    for fid in np.unique(fold_ids):
        test = np.flatnonzero(fold_ids == fid)
        far = cdist(xy, xy[test]).min(axis=1) > buffer_m
        train = np.flatnonzero(far)
        if len(train) and len(test):
            splits.append((train, test))
    return splits


def _fit_predict_binary(x_tr, y_tr, x_te, model_kind):
    if len(np.unique(y_tr)) < 2:
        return np.full(len(x_te), float(y_tr.mean()))
    if model_kind == "logistic_l2":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    elif model_kind == "gbdt":
        model = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=30,
            learning_rate=0.05,
            max_iter=150,
            l2_regularization=1.0,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")
    model.fit(x_tr, y_tr)
    return model.predict_proba(x_te)[:, 1]


def _calibration_stats(y, p):
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    if len(np.unique(y)) < 2 or np.std(logit_p) < 1e-8:
        return np.nan, np.nan
    cal = LogisticRegression(C=1e6, max_iter=500).fit(logit_p.reshape(-1, 1), y)
    return float(cal.intercept_[0]), float(cal.coef_[0][0])


def evaluate_spatial_presence(df, splits, feature_sets, label, estimand):
    y = df["seen"].to_numpy()
    base_pred = np.full(len(y), np.nan)
    for train, test in splits:
        base_pred[test] = y[train].mean()
    valid_base = np.isfinite(base_pred)
    base_brier = brier_score_loss(y[valid_base], base_pred[valid_base])
    base_ll = log_loss(y[valid_base], np.clip(base_pred[valid_base], 1e-6, 1.0 - 1e-6))
    rows = [
        dict(
            dataset=label,
            estimand=estimand,
            feature_set="base",
            model="base",
            photos=int(valid_base.sum()),
            positive=int(y[valid_base].sum()),
            blocks=len(splits),
            brier=base_brier,
            brier_skill_pct=0.0,
            log_loss=base_ll,
            cal_intercept=np.nan,
            cal_slope=np.nan,
        )
    ]

    for fset_name, cols in feature_sets.items():
        x = df[cols].to_numpy(dtype=float)
        for model_kind in ("logistic_l2", "gbdt"):
            pred = np.full(len(y), np.nan)
            for train, test in splits:
                pred[test] = _fit_predict_binary(
                    x[train], y[train], x[test], model_kind
                )
            valid = np.isfinite(pred)
            p_v = np.clip(pred[valid], 1e-6, 1.0 - 1e-6)
            brier = brier_score_loss(y[valid], p_v)
            ll = log_loss(y[valid], p_v)
            c_int, c_slope = _calibration_stats(y[valid], p_v)
            rows.append(
                dict(
                    dataset=label,
                    estimand=estimand,
                    feature_set=fset_name,
                    model=model_kind,
                    photos=int(valid.sum()),
                    positive=int(y[valid].sum()),
                    blocks=len(splits),
                    brier=brier,
                    brier_skill_pct=100.0 * (1.0 - brier / base_brier),
                    log_loss=ll,
                    cal_intercept=c_int,
                    cal_slope=c_slope,
                )
            )
    return rows


def evaluate_spatial_female_share(df, splits, feature_sets, label):
    """Predict pedestrian female share women / (women + men) via binomial logistic."""
    w = df["women_count"].to_numpy(dtype=float)
    m = df["men_count"].to_numpy(dtype=float)
    n = w + m
    share_obs = w / n

    # Expand each frame into two weighted rows (women successes, men failures).
    base_pred = np.full(len(df), np.nan)
    for train, test in splits:
        base_pred[test] = w[train].sum() / n[train].sum()
    valid_base = np.isfinite(base_pred)
    base_wmse = float(
        np.average(
            np.square(share_obs[valid_base] - base_pred[valid_base]),
            weights=n[valid_base],
        )
    )
    rows = [
        dict(
            dataset=label,
            estimand="C_female_share",
            feature_set="base",
            model="base",
            photos=int(valid_base.sum()),
            positive=int(w[valid_base].sum()),
            blocks=len(splits),
            brier=base_wmse,
            brier_skill_pct=0.0,
            log_loss=np.nan,
            cal_intercept=np.nan,
            cal_slope=np.nan,
        )
    ]

    for fset_name, cols in feature_sets.items():
        x = df[cols].to_numpy(dtype=float)
        pred = np.full(len(df), np.nan)
        for train, test in splits:
            x_exp = np.vstack([x[train], x[train]])
            y_exp = np.concatenate([np.ones(len(train)), np.zeros(len(train))])
            sw = np.concatenate([w[train], m[train]])
            keep = sw > 0
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, max_iter=500)
            )
            model.fit(
                x_exp[keep], y_exp[keep], logisticregression__sample_weight=sw[keep]
            )
            pred[test] = model.predict_proba(x[test])[:, 1]
        valid = np.isfinite(pred)
        wmse = float(
            np.average(
                np.square(share_obs[valid] - pred[valid]),
                weights=n[valid],
            )
        )
        rows.append(
            dict(
                dataset=label,
                estimand="C_female_share",
                feature_set=fset_name,
                model="binomial_l2",
                photos=int(valid.sum()),
                positive=int(w[valid].sum()),
                blocks=len(splits),
                brier=wmse,
                brier_skill_pct=100.0 * (1.0 - wmse / base_wmse),
                log_loss=np.nan,
                cal_intercept=np.nan,
                cal_slope=np.nan,
            )
        )
    return rows


def evaluate_cross_source_transfer(pooled):
    """Leave-one-source-out and pairwise transfer across independent Delhi datasets."""
    rows = []
    sources = ["bikecam_delhi", "survey_delhi", "streetsight_delhi", "streetview_delhi"]
    tasks = []
    for test_src in sources:
        train_df = pooled[pooled["source"] != test_src].reset_index(drop=True)
        test_df = pooled[pooled["source"] == test_src].reset_index(drop=True)
        tasks.append(
            (f"all_other->({test_src})", train_df, test_df, OSM_FEATURES, "osm_only")
        )
        tasks.append(
            (f"all_other->({test_src})", train_df, test_df, ["men"], "men_only")
        )
        tasks.append(
            (
                f"all_other->({test_src})",
                train_df,
                test_df,
                ["men", *OSM_FEATURES],
                "men_plus_osm",
            )
        )

    # Pairwise transfer between the two photo-infra sources (bikecam <-> streetsight)
    for tr_s, te_s in [
        ("bikecam_delhi", "streetsight_delhi"),
        ("streetsight_delhi", "bikecam_delhi"),
    ]:
        tr = pooled[pooled["source"] == tr_s].reset_index(drop=True)
        te = pooled[pooled["source"] == te_s].reset_index(drop=True)
        for fset, cols in [
            ("osm_only", OSM_FEATURES),
            ("photo_infra", PHOTO_INFRA_FEATURES),
            ("osm_plus_infra", [*OSM_FEATURES, *PHOTO_INFRA_FEATURES]),
            ("men_only", ["men"]),
            ("men_plus_osm_infra", ["men", *OSM_FEATURES, *PHOTO_INFRA_FEATURES]),
        ]:
            tasks.append((f"{tr_s}->{te_s}", tr, te, cols, fset))

    for transfer_name, tr, te, cols, fset in tasks:
        y_tr = tr["seen"].to_numpy()
        y_te = te["seen"].to_numpy()
        x_tr = tr[cols].to_numpy(dtype=float)
        x_te = te[cols].to_numpy(dtype=float)
        base_rate_tr = float(y_tr.mean())
        base_rate_te = float(y_te.mean())
        brier_tr_base = brier_score_loss(y_te, np.full(len(y_te), base_rate_tr))
        brier_te_base = brier_score_loss(y_te, np.full(len(y_te), base_rate_te))
        for model_kind in ("logistic_l2", "gbdt"):
            pred = np.clip(
                _fit_predict_binary(x_tr, y_tr, x_te, model_kind), 1e-6, 1 - 1e-6
            )
            brier = brier_score_loss(y_te, pred)
            ll = log_loss(y_te, pred)
            c_int, c_slope = _calibration_stats(y_te, pred)
            # Recalibrated Brier adjusts only intercept (base-rate shift).
            logit_p = np.log(pred / (1.0 - pred))
            recal_brier = brier
            if len(np.unique(y_te)) == 2:
                cal_int = LogisticRegression(C=1e6, max_iter=500).fit(
                    np.zeros((len(y_te), 1)), y_te
                )
                # Shift logit by difference between test and predicted mean log-odds.
                delta = np.log(base_rate_te / (1.0 - base_rate_te)) - np.log(
                    np.clip(pred.mean(), 1e-6, 1 - 1e-6)
                    / (1.0 - np.clip(pred.mean(), 1e-6, 1 - 1e-6))
                )
                p_recal = 1.0 / (1.0 + np.exp(-(logit_p + delta)))
                recal_brier = brier_score_loss(y_te, p_recal)
                _ = cal_int
            rows.append(
                dict(
                    transfer=transfer_name,
                    feature_set=fset,
                    model=model_kind,
                    train_n=len(tr),
                    test_n=len(te),
                    train_pos_pct=100.0 * base_rate_tr,
                    test_pos_pct=100.0 * base_rate_te,
                    brier=brier,
                    brier_skill_vs_train_base_pct=100.0 * (1.0 - brier / brier_tr_base),
                    recal_brier=recal_brier,
                    recal_skill_vs_test_base_pct=100.0
                    * (1.0 - recal_brier / brier_te_base),
                    log_loss=ll,
                    cal_intercept=c_int,
                    cal_slope=c_slope,
                )
            )
    return pd.DataFrame(rows)


def compute_feature_effects(pooled):
    """Standardized logistic coefs and drop-group 2 km OOS Brier impact."""
    source_dummies = [
        "src_bikecam_delhi",
        "src_survey_delhi",
        "src_streetsight_delhi",
    ]
    splits = build_spatial_block_folds(pooled, block_m=2000.0, buffer_m=500.0)
    y = pooled["seen"].to_numpy()
    rows = []

    for estimand, base_cols in [
        ("A_ex_ante_pooled", [*OSM_FEATURES, *source_dummies]),
        ("B_crowd_adjusted_pooled", ["men", *OSM_FEATURES, *source_dummies]),
    ]:
        # Full-sample standardized coefficients
        scaler = StandardScaler()
        x_std = scaler.fit_transform(pooled[base_cols].to_numpy(dtype=float))
        fit = LogisticRegression(C=1.0, max_iter=500).fit(x_std, y)
        coef_map = dict(zip(base_cols, fit.coef_[0]))

        # Baseline 2 km OOS Brier with all features
        x_all = pooled[base_cols].to_numpy(dtype=float)
        p_all = np.full(len(y), np.nan)
        for train, test in splits:
            p_all[test] = _fit_predict_binary(
                x_all[train], y[train], x_all[test], "logistic_l2"
            )
        brier_full = brier_score_loss(y, p_all)

        groups = dict(OSM_GROUPS)
        if "men" in base_cols:
            groups["men"] = ["men"]
        groups["source_fe"] = source_dummies

        for grp_name, grp_cols in groups.items():
            keep = [c for c in base_cols if c not in grp_cols]
            x_sub = pooled[keep].to_numpy(dtype=float)
            p_sub = np.full(len(y), np.nan)
            for train, test in splits:
                p_sub[test] = _fit_predict_binary(
                    x_sub[train], y[train], x_sub[test], "logistic_l2"
                )
            brier_sub = brier_score_loss(y, p_sub)
            rows.append(
                dict(
                    estimand=estimand,
                    kind="drop_group_oos",
                    name=grp_name,
                    std_coef=np.nan,
                    brier_full=brier_full,
                    brier_without=brier_sub,
                    brier_increase_pct=100.0 * (brier_sub / brier_full - 1.0),
                )
            )

        for col in base_cols:
            if col in source_dummies:
                continue
            rows.append(
                dict(
                    estimand=estimand,
                    kind="std_logistic_coef",
                    name=col,
                    std_coef=float(coef_map[col]),
                    brier_full=brier_full,
                    brier_without=np.nan,
                    brier_increase_pct=np.nan,
                )
            )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    pooled = build_pooled_delhi_frame()
    DELHI_POOLED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pooled.to_parquet(DELHI_POOLED_PARQUET, index=False)
    print(
        f"Built pooled Delhi feature table: {len(pooled)} frames "
        f"-> {DELHI_POOLED_PARQUET}",
        file=sys.stderr,
    )

    source_dummies = [
        "src_bikecam_delhi",
        "src_survey_delhi",
        "src_streetsight_delhi",
    ]
    spatial_rows = []

    # 1. Pooled all 5,132 frames (2 km spatial blocks, 500 m buffer)
    splits_all = build_spatial_block_folds(pooled, block_m=2000.0, buffer_m=500.0)
    spatial_rows.extend(
        evaluate_spatial_presence(
            pooled,
            splits_all,
            {
                "source_fe_only": source_dummies,
                "osm_only": OSM_FEATURES,
                "osm_plus_source_fe": [*OSM_FEATURES, *source_dummies],
            },
            label="pooled_all_4sources",
            estimand="A_ex_ante_presence",
        )
    )
    spatial_rows.extend(
        evaluate_spatial_presence(
            pooled,
            splits_all,
            {
                "men_only": ["men"],
                "men_plus_source_fe": ["men", *source_dummies],
                "men_plus_osm_source_fe": ["men", *OSM_FEATURES, *source_dummies],
            },
            label="pooled_all_4sources",
            estimand="B_crowd_adjusted_all",
        )
    )

    # 2. Pooled men_present (collider-free occupied scope, n ~ 2,700+)
    pooled_men = pooled[pooled["men_count"] >= 1].reset_index(drop=True)
    splits_men = build_spatial_block_folds(pooled_men, block_m=2000.0, buffer_m=500.0)
    spatial_rows.extend(
        evaluate_spatial_presence(
            pooled_men,
            splits_men,
            {
                "men_only": ["men"],
                "osm_plus_source_fe": [*OSM_FEATURES, *source_dummies],
                "men_plus_osm_source_fe": ["men", *OSM_FEATURES, *source_dummies],
            },
            label="pooled_men_present",
            estimand="B_crowd_adjusted_men_present",
        )
    )

    # 3. Pooled female share (occupied frames women + men >= 1)
    pooled_occ = pooled[(pooled["women_count"] + pooled["men_count"]) >= 1].reset_index(
        drop=True
    )
    splits_occ = build_spatial_block_folds(pooled_occ, block_m=2000.0, buffer_m=500.0)
    spatial_rows.extend(
        evaluate_spatial_female_share(
            pooled_occ,
            splits_occ,
            {
                "source_fe_only": source_dummies,
                "osm_only": OSM_FEATURES,
                "osm_plus_source_fe": [*OSM_FEATURES, *source_dummies],
            },
            label="pooled_occupied_4sources",
        )
    )

    # 4. Photo-infra subset (bikecam + streetsight, n = 3,043)
    infra_df = pooled[
        pooled["source"].isin(["bikecam_delhi", "streetsight_delhi"])
    ].reset_index(drop=True)
    splits_infra = build_spatial_block_folds(infra_df, block_m=2000.0, buffer_m=500.0)
    spatial_rows.extend(
        evaluate_spatial_presence(
            infra_df,
            splits_infra,
            {
                "osm_only": OSM_FEATURES,
                "photo_infra_only": PHOTO_INFRA_FEATURES,
                "osm_plus_photo_infra": [*OSM_FEATURES, *PHOTO_INFRA_FEATURES],
                "men_plus_osm_infra": ["men", *OSM_FEATURES, *PHOTO_INFRA_FEATURES],
            },
            label="bikecam_plus_streetsight",
            estimand="A_and_B_photo_infra",
        )
    )

    # 5. Time-of-day subset (bikecam + survey, n ~ 4,222 with hour)
    time_df = pooled[pooled["hour"].notna()].reset_index(drop=True)
    splits_time = build_spatial_block_folds(time_df, block_m=2000.0, buffer_m=500.0)
    spatial_rows.extend(
        evaluate_spatial_presence(
            time_df,
            splits_time,
            {
                "time_only": TIME_FEATURES,
                "osm_only": OSM_FEATURES,
                "osm_plus_time": [*OSM_FEATURES, *TIME_FEATURES],
                "men_plus_osm_time": ["men", *OSM_FEATURES, *TIME_FEATURES],
            },
            label="bikecam_plus_survey_timed",
            estimand="A_and_B_with_time",
        )
    )

    spatial_df = pd.DataFrame(spatial_rows)
    cross_df = evaluate_cross_source_transfer(pooled)
    effects_df = compute_feature_effects(pooled)

    for df, path in [
        (spatial_df, OOS_SPATIAL_CSV),
        (cross_df, OOS_CROSS_SOURCE_CSV),
        (effects_df, OOS_FEATURE_EFFECTS_CSV),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.6f")
        print(f"Wrote {len(df)} rows -> {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
