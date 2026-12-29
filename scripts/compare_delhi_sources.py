"""Compare female-presence prediction and crowd decomposition across Delhi sources."""

import argparse
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from scripts.paths import (
    BIKECAM_DELHI_PARQUET,
    EXPANDED_COMPOSITION_CSV,
    EXPANDED_IMPORTANCE_CSV,
    EXPANDED_PREDICTIONS_CSV,
    EXPANDED_SOURCES_CSV,
    STREETSIGHT_CSV,
    STREETVIEW_IMAGES_CSV,
    STREETVIEW_LOCATIONS_CSV,
    SURVEY_DELHI_CSV,
)
from scripts.predict_presence import iter_folds
from scripts.predict_presence import load_data as load_pilot

TO_UTM43N = Transformer.from_crs(4326, 32643, always_xy=True)


def build_generic_spatial_folds(df, cell_m=300.0, buffer_m=100.0, group_cols=None):
    """Hold out 300 m UTM 43N cells, excluding rows within 100 m or on the same road."""
    x, y = TO_UTM43N.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    xy = np.column_stack([x, y])
    cells = np.unique(np.floor(xy / cell_m), axis=0, return_inverse=True)[1].ravel()
    group_cols = group_cols or []
    group_vals = {}
    for col in group_cols:
        if col in df.columns:
            vals = df[col].fillna("").astype(str).str.strip().to_numpy()
            group_vals[col] = vals

    splits = []
    for cell in np.unique(cells):
        test = np.flatnonzero(cells == cell)
        far = cdist(xy, xy[test]).min(axis=1) > buffer_m
        keep = far.copy()
        for vals in group_vals.values():
            held = {v for v in vals[test] if v}
            if held:
                keep &= ~np.isin(vals, list(held))
        train = np.flatnonzero(keep)
        if len(train) and len(test):
            splits.append((train, test))
    return splits


def load_bikecam(path=BIKECAM_DELHI_PARQUET):
    raw = pd.read_parquet(path)
    valid = (
        raw["gps_valid"].fillna(False).astype(bool)
        & ~raw["gps_out_of_bounds"].fillna(False).astype(bool)
        & raw["gps_lat"].notna()
        & raw["gps_lon"].notna()
    )
    df = raw.loc[valid].copy().reset_index(drop=True)
    df["lat"] = df["gps_lat"].astype(float)
    df["lon"] = df["gps_lon"].astype(float)
    df["women_count"] = df["women_count"].fillna(0).astype(float)
    df["men_count"] = df["men_count"].fillna(0).astype(float)
    df["men"] = np.log1p(df["men_count"])
    df["seen"] = (df["women_count"] > 0).astype(int)
    df["footpath"] = df["footpath"].fillna(False).astype(bool).astype(float)
    df["litter"] = df["litter"].fillna(False).astype(bool).astype(float)
    df["potholes"] = df["potholes"].fillna(False).astype(bool).astype(float)
    df["lane_markings"] = df["lane_markings"].fillna(False).astype(bool).astype(float)
    df["street_vendor"] = df["street_vendor"].fillna(False).astype(bool).astype(float)
    df["bus_station"] = df["bus_station"].fillna(False).astype(bool).astype(float)
    df["road_group"] = df["osm_road_name"].fillna("").astype(str)
    return df


def load_survey(path=SURVEY_DELHI_CSV):
    raw = pd.read_csv(path)
    raw["total_people"] = pd.to_numeric(raw["Answer.total_people"], errors="coerce")
    raw["total_men"] = pd.to_numeric(raw["Answer.total_men"], errors="coerce")
    agg = raw.groupby("Input.unique_id", as_index=False).agg(
        lat=("Input.lat", "first"),
        lon=("Input.long", "first"),
        loc_group=("Input.id", "first"),
        people_med=("total_people", "median"),
        men_med=("total_men", "median"),
    )
    agg = agg.dropna(subset=["lat", "lon", "people_med", "men_med"]).reset_index(
        drop=True
    )
    agg["men_count"] = agg["men_med"].clip(lower=0).astype(float)
    agg["women_count"] = (
        (agg["people_med"] - agg["men_med"]).clip(lower=0).astype(float)
    )
    agg["men"] = np.log1p(agg["men_count"])
    agg["seen"] = (agg["women_count"] > 0).astype(int)
    agg["loc_group"] = agg["loc_group"].astype(str)
    return agg


def load_streetsight(path=STREETSIGHT_CSV):
    raw = pd.read_csv(path)
    delhi = raw[raw["city"] == "Delhi"].copy()
    delhi["women_count_num"] = pd.to_numeric(
        delhi["women_count_num"], errors="coerce"
    ).fillna(0)
    delhi["men_count_num"] = pd.to_numeric(
        delhi["men_count_num"], errors="coerce"
    ).fillna(0)
    # Collapse rare duplicate task_id annotations (5 of 769) by median count.
    agg = delhi.groupby("task_id", as_index=False).agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        location_id=("location_id", "first"),
        osm_name=("osm_name", "first"),
        women_count=("women_count_num", "median"),
        men_count=("men_count_num", "median"),
        footpath=("footpath", "first"),
        litter=("litter", "first"),
        potholes=("potholes", "first"),
        street_vendor=("street_vendor", "first"),
    )
    agg = agg.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    agg["men"] = np.log1p(agg["men_count"])
    agg["seen"] = (agg["women_count"] > 0).astype(int)
    agg["footpath"] = agg["footpath"].isin(["Paved", "Paved - Blocked"]).astype(float)
    agg["litter"] = agg["litter"].isin(["Yes", "Construction debris"]).astype(float)
    agg["potholes"] = (agg["potholes"] == "Yes").astype(float)
    agg["street_vendor"] = (agg["street_vendor"] == "Yes").astype(float)
    agg["road_group"] = agg["osm_name"].fillna("").astype(str)
    agg["loc_group"] = agg["location_id"].fillna("").astype(str)
    return agg


def load_streetview(
    images_path=STREETVIEW_IMAGES_CSV, locations_path=STREETVIEW_LOCATIONS_CSV
):
    im = pd.read_csv(images_path)
    loc = pd.read_csv(locations_path)
    df = (
        im[im["city"] == "New Delhi"]
        .merge(
            loc[loc["city"] == "New Delhi"],
            on=["location_id", "sampling_unit", "city"],
            how="left",
        )
        .dropna(subset=["lat", "lon"])
        .reset_index(drop=True)
    )
    df["women_count"] = df["women_count"].fillna(0).astype(float)
    df["men_count"] = df["men_count"].fillna(0).astype(float)
    df["n_person"] = df["n_person"].fillna(0).astype(float)
    df["men"] = np.log1p(df["men_count"])
    df["people"] = np.log1p(df["n_person"])
    df["seen"] = (df["women_count"] > 0).astype(int)
    return df


def evaluate_source_models(df, splits, models):
    y = df["seen"].to_numpy()
    rows = []
    base_brier = np.nan
    for name, fields in models.items():
        pred = np.full(len(y), np.nan)
        if fields:
            x = df[fields].to_numpy(dtype=float)
            for train, test in splits:
                y_tr = y[train]
                if len(np.unique(y_tr)) < 2:
                    pred[test] = y_tr.mean()
                else:
                    fit = LogisticRegression().fit(x[train], y_tr)
                    pred[test] = fit.predict_proba(x[test])[:, 1]
        else:
            for train, test in splits:
                pred[test] = y[train].mean()

        valid = np.isfinite(pred)
        brier = brier_score_loss(y[valid], pred[valid])
        if name == "base":
            base_brier = brier
        auc = (
            roc_auc_score(y[valid], pred[valid])
            if len(np.unique(y[valid])) == 2
            else np.nan
        )
        skill_pct = (
            100.0 * (1.0 - brier / base_brier)
            if np.isfinite(base_brier) and base_brier > 0
            else np.nan
        )
        row = dict(
            model=name,
            predictors=",".join(fields),
            photos=int(valid.sum()),
            positive=int(y[valid].sum()),
            cells=len(splits),
            brier=brier,
            brier_skill_pct=skill_pct,
            auc=auc,
        )
        if fields and len(np.unique(y)) == 2:
            x_full = df[fields].to_numpy(dtype=float)
            fit_full = LogisticRegression().fit(x_full, y)
            row["intercept"] = float(fit_full.intercept_[0])
            if "men" in fields:
                row["coef_men"] = float(fit_full.coef_[0][fields.index("men")])
            if "people" in fields:
                row["coef_people"] = float(fit_full.coef_[0][fields.index("people")])
        rows.append(row)
    return rows


def compute_leave_one_out(df, splits, fields):
    y = df["seen"].to_numpy()
    errors = {}
    for omit in ["none", *fields]:
        keep = [f for f in fields if f != omit]
        pred = np.full(len(y), np.nan)
        x = df[keep].to_numpy(dtype=float) if keep else None
        for train, test in splits:
            y_tr = y[train]
            if not keep or len(np.unique(y_tr)) < 2:
                pred[test] = y_tr.mean()
            else:
                fit = LogisticRegression().fit(x[train], y_tr)
                pred[test] = fit.predict_proba(x[test])[:, 1]
        valid = np.isfinite(pred)
        errors[omit] = float(np.square(y[valid] - pred[valid]).mean())
    base = errors["none"]
    return [
        dict(
            omitted=field,
            brier=err,
            increase_pct=100.0 * (err / base - 1.0) if base > 0 else np.nan,
        )
        for field, err in errors.items()
    ]


def compute_classified_composition(df):
    """Constant-share benchmark on frames with >= 1 classified pedestrian."""
    classified_n = df["women_count"] + df["men_count"]
    occ = df[classified_n >= 1].copy()
    if occ.empty:
        return []
    occ["classified_n"] = occ["women_count"] + occ["men_count"]
    total_women = float(occ["women_count"].sum())
    total_classified = float(occ["classified_n"].sum())
    share = total_women / total_classified if total_classified > 0 else np.nan
    bins = pd.cut(
        occ["classified_n"],
        [0, 3, 7, np.inf],
        labels=["1-3", "4-7", "8+"],
    )
    rows = []
    for group, grp in occ.groupby(bins, observed=True):
        women = float(grp["women_count"].sum())
        classified = float(grp["classified_n"].sum())
        expected = 1.0 - (1.0 - share) ** grp["classified_n"]
        rows.append(
            dict(
                crowd_bin=str(group),
                photos=len(grp),
                positive=int(grp["seen"].sum()),
                presence_pct=100.0 * float(grp["seen"].mean()),
                constant_share_presence_pct=100.0 * float(expected.mean()),
                presence_gap_pp=100.0 * float(grp["seen"].mean() - expected.mean()),
                women=round(women, 2),
                classified=round(classified, 2),
                female_pct=100.0 * women / classified if classified else np.nan,
                pooled_female_pct=100.0 * share,
            )
        )
    return rows


def run_comparison():
    source_rows = []
    pred_rows = []
    imp_rows = []
    comp_rows = []

    datasets = []

    # 1. Pilot (Global Streetscapes + Muse, conditioned on independent detector)
    pilot = load_pilot()
    for scope, sub, split_label in [
        ("detector_occupied", pilot, "all"),
        (
            "detector_occupied_no_2017",
            pilot[pilot["year"] != 2017].reset_index(drop=True),
            "exclude_cluster",
        ),
    ]:
        splits = list(iter_folds(sub, split_label))
        models = {
            "base": [],
            "men": ["men"],
            "people": ["people"],
            "both": ["people", "men"],
            "infra": ["sidewalk", "lamp"],
            "men_infra": ["men", "sidewalk", "lamp"],
            "extended": ["people", "men", "sidewalk", "lamp"],
        }
        datasets.append(
            (
                "pilot_streetscapes",
                scope,
                "2015-2021",
                sub,
                splits,
                models,
                ["people", "men", "sidewalk", "lamp"],
            )
        )

    # 2. BikeCam India (Delhi)
    bikecam = load_bikecam()
    bc_infra = [
        "footpath",
        "litter",
        "potholes",
        "lane_markings",
        "street_vendor",
        "bus_station",
    ]
    bc_models = {
        "base": [],
        "men": ["men"],
        "infra": bc_infra,
        "men_infra": ["men", *bc_infra],
    }
    for scope, sub in [
        ("all", bikecam),
        ("men_present", bikecam[bikecam["men_count"] >= 1].reset_index(drop=True)),
    ]:
        splits = build_generic_spatial_folds(sub, group_cols=["road_group"])
        datasets.append(
            ("bikecam_delhi", scope, "2026", sub, splits, bc_models, ["men", *bc_infra])
        )

    # 3. Delhi Street Survey (MTurk)
    survey = load_survey()
    sv_models = {"base": [], "men": ["men"]}
    for scope, sub in [
        ("all", survey),
        ("men_present", survey[survey["men_count"] >= 1].reset_index(drop=True)),
    ]:
        splits = build_generic_spatial_folds(sub, group_cols=["loc_group"])
        datasets.append(
            ("survey_delhi", scope, "2016-2017", sub, splits, sv_models, None)
        )

    # 4. StreetSight (Delhi)
    streetsight = load_streetsight()
    ss_infra = ["footpath", "litter", "potholes", "street_vendor"]
    ss_models = {
        "base": [],
        "men": ["men"],
        "infra": ss_infra,
        "men_infra": ["men", *ss_infra],
    }
    for scope, sub in [
        ("all", streetsight),
        (
            "men_present",
            streetsight[streetsight["men_count"] >= 1].reset_index(drop=True),
        ),
    ]:
        splits = build_generic_spatial_folds(
            sub, group_cols=["loc_group", "road_group"]
        )
        datasets.append(
            (
                "streetsight_delhi",
                scope,
                "2022-2025",
                sub,
                splits,
                ss_models,
                ["men", *ss_infra],
            )
        )

    # 5. StreetView (New Delhi)
    streetview = load_streetview()
    gsv_models = {
        "base": [],
        "men": ["men"],
        "people": ["people"],
        "both": ["people", "men"],
    }
    for scope, sub in [
        ("all", streetview),
        (
            "detector_occupied",
            streetview[streetview["n_person"] >= 1].reset_index(drop=True),
        ),
    ]:
        splits = build_generic_spatial_folds(sub)
        datasets.append(
            ("streetview_delhi", scope, "2017-2026", sub, splits, gsv_models, None)
        )

    for source, scope, years, df, splits, models, loo_fields in datasets:
        w = float(df["women_count"].sum())
        m = float(df["men_count"].sum())
        source_rows.append(
            dict(
                source=source,
                scope=scope,
                years=years,
                photos=len(df),
                positive=int(df["seen"].sum()),
                presence_pct=100.0 * float(df["seen"].mean()),
                women_total=round(w, 2),
                men_total=round(m, 2),
                pooled_female_pct=100.0 * w / (w + m) if (w + m) > 0 else np.nan,
                spatial_cells=len(splits),
            )
        )
        for r in evaluate_source_models(df, splits, models):
            pred_rows.append(dict(source=source, scope=scope, **r))
        if loo_fields:
            for r in compute_leave_one_out(df, splits, loo_fields):
                imp_rows.append(dict(source=source, scope=scope, **r))
        if scope in ("all", "detector_occupied", "detector_occupied_no_2017"):
            if source != "streetview_delhi" or scope == "all":
                for r in compute_classified_composition(df):
                    comp_rows.append(dict(source=source, scope=scope, **r))

    return (
        pd.DataFrame(source_rows),
        pd.DataFrame(pred_rows),
        pd.DataFrame(imp_rows),
        pd.DataFrame(comp_rows),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    sources, preds, imp, comp = run_comparison()
    for df, path in [
        (sources, EXPANDED_SOURCES_CSV),
        (preds, EXPANDED_PREDICTIONS_CSV),
        (imp, EXPANDED_IMPORTANCE_CSV),
        (comp, EXPANDED_COMPOSITION_CSV),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.6f")
    print(
        f"Wrote {len(sources)} source rows -> {EXPANDED_SOURCES_CSV}", file=sys.stderr
    )
    print(
        f"Wrote {len(preds)} model rows -> {EXPANDED_PREDICTIONS_CSV}",
        file=sys.stderr,
    )
    print(
        f"Wrote {len(imp)} importance rows -> {EXPANDED_IMPORTANCE_CSV}",
        file=sys.stderr,
    )
    print(
        f"Wrote {len(comp)} composition rows -> {EXPANDED_COMPOSITION_CSV}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
