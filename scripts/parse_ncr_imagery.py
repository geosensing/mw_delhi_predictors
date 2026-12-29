"""Parse raw Delhi NCR imagery metadata and compute coverage and revisit tables."""

import argparse
import gzip
import hashlib
import json
import sys
import zlib
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from scipy.spatial import cKDTree

from scripts.fetch_ncr_imagery import NCR_BBOX
from scripts.paths import (
    IMAGERY_RAW_DIR,
    NCR_COVERAGE_CSV,
    NCR_IMAGERY_PARQUET,
    NCR_REVISITS_CSV,
)

AUDIT_START = date(2013, 11, 1)
AUDIT_END = date(2016, 1, 31)
TO_UTM43N = Transformer.from_crs(4326, 32643, always_xy=True)
FROM_WEB_MERC = Transformer.from_crs(3857, 4326, always_xy=True)


def classify_ncr_period(capture_date):
    if capture_date is None or pd.isna(capture_date):
        return "unknown"
    if isinstance(capture_date, str):
        try:
            capture_date = date.fromisoformat(capture_date[:10])
        except ValueError:
            return "unknown"
    if capture_date.year <= 1970:
        return "unknown"
    if capture_date < AUDIT_START:
        return "before_2013_11"
    if capture_date <= AUDIT_END:
        return "audit_2013_2016"
    return "post_2016"


def parse_kartaview_item(item, tile_id):
    raw_shot = item.get("shotDate") or ""
    raw_added = item.get("dateAdded") or ""
    capture_str = (
        raw_shot if raw_shot and not raw_shot.startswith("0000") else raw_added
    )
    capture_date = None
    year = None
    if capture_str and len(capture_str) >= 10:
        try:
            d = date.fromisoformat(capture_str[:10])
            if d.year > 1970:
                capture_date = d.isoformat()
                year = d.year
        except ValueError:
            pass
    return dict(
        source="kartaview",
        image_id=str(item.get("id", "")),
        sequence_id=str(item.get("sequenceId") or ""),
        way_id=str(item.get("wayId") or ""),
        lat=_to_float(item.get("lat")),
        lon=_to_float(item.get("lng")),
        heading=_to_float(item.get("heading")),
        shot_at=raw_shot or None,
        date_added=raw_added or None,
        capture_date=capture_date,
        year=year,
        period=classify_ncr_period(capture_date),
        width=_to_int(item.get("width")),
        height=_to_int(item.get("height")),
        projection=str(item.get("projection") or ""),
        gps_accuracy=_to_float(item.get("gpsAccuracy")),
        tile_id=tile_id,
    )


def parse_mapillary_item(item, tile_id):
    captured_ms = item.get("captured_at")
    capture_date = None
    shot_at = None
    year = None
    if captured_ms is not None:
        try:
            dt = datetime.fromtimestamp(float(captured_ms) / 1000.0, tz=timezone.utc)
            if dt.year > 1970:
                shot_at = dt.strftime("%Y-%m-%d %H:%M:%S")
                capture_date = dt.date().isoformat()
                year = dt.year
        except (ValueError, OSError):
            pass
    geom = item.get("computed_geometry") or item.get("geometry") or {}
    coords = geom.get("coordinates") or [None, None]
    heading = item.get("computed_compass_angle")
    if heading is None:
        heading = item.get("compass_angle")
    return dict(
        source="mapillary",
        image_id=str(item.get("id", "")),
        sequence_id=str(item.get("sequence") or ""),
        way_id="",
        lat=_to_float(coords[1] if len(coords) > 1 else None),
        lon=_to_float(coords[0] if len(coords) > 0 else None),
        heading=_to_float(heading),
        shot_at=shot_at,
        date_added=None,
        capture_date=capture_date,
        year=year,
        period=classify_ncr_period(capture_date),
        width=None,
        height=None,
        projection="EQUIRECTANGULAR" if item.get("is_pano") else "PLANE",
        gps_accuracy=None,
        tile_id=tile_id,
    )


def _to_float(val):
    if val is None or val == "":
        return np.nan
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def _to_int(val):
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def parse_mapillary_vtp_dir(vtp_dir):
    """Parse z/x/y.pbf Mapillary vector tiles offline using GDAL/pyogrio."""
    if not vtp_dir.exists():
        return pd.DataFrame(), 0
    frames = []
    files_read = 0
    for path in sorted(vtp_dir.glob("*/*/*.pbf")):
        files_read += 1
        try:
            layers = pyogrio.list_layers(f"MVT:{path}")
            if "image" not in set(layers[:, 0]):
                continue
            gdf = pyogrio.read_dataframe(f"MVT:{path}", layer="image")
        except Exception:
            continue
        if gdf.empty:
            continue
        xs = gdf.geometry.x.to_numpy(dtype=float)
        ys = gdf.geometry.y.to_numpy(dtype=float)
        lon, lat = FROM_WEB_MERC.transform(xs, ys)
        captured_ms = pd.to_numeric(gdf.get("captured_at"), errors="coerce")
        dt = pd.to_datetime(captured_ms, unit="ms", utc=True, errors="coerce")
        valid_dt = dt.notna() & (dt.dt.year > 1970)
        capture_date = dt.dt.strftime("%Y-%m-%d").where(valid_dt, None)
        shot_at = dt.dt.strftime("%Y-%m-%d %H:%M:%S").where(valid_dt, None)
        year = dt.dt.year.where(valid_dt, pd.NA).astype("Int64")
        period = capture_date.map(classify_ncr_period)
        is_pano = (
            gdf["is_pano"].fillna(False).astype(bool) if "is_pano" in gdf else False
        )
        tile_id = f"mapillary_z{path.parent.parent.name}_{path.parent.name}_{path.stem}"
        frames.append(
            pd.DataFrame(
                {
                    "source": "mapillary",
                    "image_id": gdf["id"].astype(str),
                    "sequence_id": (
                        gdf["sequence_id"].fillna("").astype(str)
                        if "sequence_id" in gdf
                        else ""
                    ),
                    "way_id": "",
                    "lat": lat,
                    "lon": lon,
                    "heading": pd.to_numeric(gdf.get("compass_angle"), errors="coerce"),
                    "shot_at": shot_at,
                    "date_added": None,
                    "capture_date": capture_date,
                    "year": year,
                    "period": period,
                    "width": pd.Series([pd.NA] * len(gdf), dtype="Int64"),
                    "height": pd.Series([pd.NA] * len(gdf), dtype="Int64"),
                    "projection": np.where(is_pano, "EQUIRECTANGULAR", "PLANE"),
                    "gps_accuracy": np.nan,
                    "tile_id": tile_id,
                }
            )
        )
    if not frames:
        return pd.DataFrame(), files_read
    return pd.concat(frames, ignore_index=True), files_read


def parse_raw_directory(raw_dir, bbox=NCR_BBOX):
    min_lon, min_lat, max_lon, max_lat = bbox
    records = []
    files_read = 0
    for source in ("kartaview", "mapillary"):
        src_dir = raw_dir / source
        if not src_dir.exists():
            continue
        for path in sorted(src_dir.glob("*.jsonl.gz")):
            files_read += 1
            try:
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            break
                        if not entry.get("ok"):
                            continue
                        tile_id = entry.get("tile_id", path.stem)
                        resp = entry.get("response") or {}
                        if source == "kartaview":
                            items = (resp.get("result") or {}).get("data") or []
                            for item in items:
                                records.append(parse_kartaview_item(item, tile_id))
                        else:
                            items = resp.get("data") or []
                            for item in items:
                                records.append(parse_mapillary_item(item, tile_id))
            except (EOFError, OSError, zlib.error):
                continue

    vtp_df, vtp_files = parse_mapillary_vtp_dir(raw_dir / "mapillary_vtp")
    files_read += vtp_files

    parts = []
    if records:
        rec_df = pd.DataFrame(records)
        rec_df["year"] = rec_df["year"].astype("Int64")
        rec_df["width"] = rec_df["width"].astype("Int64")
        rec_df["height"] = rec_df["height"].astype("Int64")
        parts.append(rec_df)
    if not vtp_df.empty:
        parts.append(vtp_df)

    if not parts:
        cols = [
            "source",
            "image_id",
            "sequence_id",
            "way_id",
            "lat",
            "lon",
            "heading",
            "shot_at",
            "date_added",
            "capture_date",
            "year",
            "period",
            "width",
            "height",
            "projection",
            "gps_accuracy",
            "tile_id",
        ]
        return pd.DataFrame(columns=cols), files_read

    df = pd.concat(parts, ignore_index=True)
    in_box = df["lon"].between(min_lon, max_lon) & df["lat"].between(min_lat, max_lat)
    df = (
        df[in_box].drop_duplicates(subset=["source", "image_id"]).reset_index(drop=True)
    )
    return df, files_read


def add_utm_grid(df):
    if df.empty:
        return df.assign(x_m=np.nan, y_m=np.nan, grid_cell_300m="")
    x, y = TO_UTM43N.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    gx = np.floor(x / 300).astype(int)
    gy = np.floor(y / 300).astype(int)
    cells = [f"{a}_{b}" for a, b in zip(gx, gy)]
    return df.assign(x_m=x, y_m=y, grid_cell_300m=cells)


def summarize_coverage(df):
    if df.empty:
        return pd.DataFrame(
            columns=[
                "source",
                "period",
                "year",
                "images",
                "known_sequences",
                "unique_osm_ways",
                "grid_cells_300m",
                "earliest_date",
                "latest_date",
            ]
        )
    enriched = add_utm_grid(df)
    rows = []
    for (source, period, year), grp in enriched.groupby(
        ["source", "period", "year"], dropna=False
    ):
        seqs = grp.loc[
            grp["sequence_id"].notna() & (grp["sequence_id"] != ""), "sequence_id"
        ].nunique()
        ways = grp.loc[
            grp["way_id"].notna() & ~grp["way_id"].isin(["", "0"]), "way_id"
        ].nunique()
        cells = grp["grid_cell_300m"].nunique()
        dates = grp["capture_date"].dropna()
        rows.append(
            dict(
                source=source,
                period=period,
                year=int(year) if pd.notna(year) else None,
                images=len(grp),
                known_sequences=int(seqs),
                unique_osm_ways=int(ways),
                grid_cells_300m=int(cells),
                earliest_date=dates.min() if len(dates) else "",
                latest_date=dates.max() if len(dates) else "",
            )
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["source", "period", "year"], na_position="last")
        .reset_index(drop=True)
    )


def angular_diff_deg(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def summarize_revisits(df, radii_m=(10, 25, 50), max_heading_diff=30.0):
    """Compare audit-window vs. post-2016 and cross-year post-2016 revisits."""
    enriched = add_utm_grid(df)
    results = []
    comparisons = [
        (
            "audit_2013_2016_vs_post_2016",
            enriched["period"] == "audit_2013_2016",
            enriched["period"] == "post_2016",
            False,
        ),
        (
            "post_2016_cross_year",
            enriched["period"] == "post_2016",
            enriched["period"] == "post_2016",
            True,
        ),
    ]
    sources = sorted(enriched["source"].unique()) if not enriched.empty else []
    source_groups = [(s, enriched[enriched["source"] == s]) for s in sources]
    if len(sources) > 1:
        source_groups.append(("all_sources", enriched))

    for source, sub in source_groups:
        for label, mask_a, mask_b, require_later_year in comparisons:
            a = sub[mask_a.loc[sub.index]].reset_index(drop=True)
            b = sub[mask_b.loc[sub.index]].reset_index(drop=True)
            if a.empty or b.empty:
                for radius in radii_m:
                    results.append(
                        dict(
                            source=source,
                            comparison=label,
                            radius_m=radius,
                            early_frames=len(a),
                            late_frames=len(b),
                            nearby_early_frames=0,
                            aligned_nearby_frames=0,
                            aligned_nearby_cells=0,
                            aligned_same_way_frames=0,
                            aligned_same_way_ways=0,
                            aligned_same_way_cells=0,
                        )
                    )
                continue

            b_x = b["x_m"].to_numpy()
            b_y = b["y_m"].to_numpy()
            tree_b = cKDTree(np.column_stack([b_x, b_y]))
            a_xy = a[["x_m", "y_m"]].to_numpy()
            a_year = a["year"].fillna(-1).to_numpy()
            b_year = b["year"].fillna(-1).to_numpy()
            a_way = a["way_id"].to_numpy()
            b_way = b["way_id"].to_numpy()
            a_head = a["heading"].to_numpy()
            b_head = b["heading"].to_numpy()
            a_cell = a["grid_cell_300m"].to_numpy()

            max_r = max(radii_m)
            neighbors = tree_b.query_ball_point(a_xy, r=max_r)
            for radius in radii_m:
                nearby_idx = set()
                aligned_idx = set()
                aligned_cells = set()
                same_way_idx = set()
                same_way_ways = set()
                same_way_cells = set()
                r2 = float(radius) ** 2
                for i, cand in enumerate(neighbors):
                    if not cand:
                        continue
                    cand_arr = np.asarray(cand, dtype=int)
                    if require_later_year:
                        cand_arr = cand_arr[b_year[cand_arr] > a_year[i]]
                        if len(cand_arr) == 0:
                            continue
                    dx = b_x[cand_arr] - a_xy[i, 0]
                    dy = b_y[cand_arr] - a_xy[i, 1]
                    cand_arr = cand_arr[(dx * dx + dy * dy) <= r2]
                    if len(cand_arr) == 0:
                        continue
                    nearby_idx.add(i)
                    head_i = a_head[i]
                    if not np.isfinite(head_i) or not (0 <= head_i <= 360):
                        continue
                    hb = b_head[cand_arr]
                    valid_h = np.isfinite(hb) & (hb >= 0) & (hb <= 360)
                    if not np.any(valid_h):
                        continue
                    aligned_mask = np.zeros(len(cand_arr), dtype=bool)
                    aligned_mask[valid_h] = (
                        angular_diff_deg(head_i, hb[valid_h]) <= max_heading_diff
                    )
                    if not np.any(aligned_mask):
                        continue
                    aligned_idx.add(i)
                    aligned_cells.add(a_cell[i])
                    way_i = a_way[i]
                    if way_i and way_i != "0":
                        if np.any(b_way[cand_arr[aligned_mask]] == way_i):
                            same_way_idx.add(i)
                            same_way_ways.add(way_i)
                            same_way_cells.add(a_cell[i])
                results.append(
                    dict(
                        source=source,
                        comparison=label,
                        radius_m=radius,
                        early_frames=len(a),
                        late_frames=len(b),
                        nearby_early_frames=len(nearby_idx),
                        aligned_nearby_frames=len(aligned_idx),
                        aligned_nearby_cells=len(aligned_cells),
                        aligned_same_way_frames=len(same_way_idx),
                        aligned_same_way_ways=len(same_way_ways),
                        aligned_same_way_cells=len(same_way_cells),
                    )
                )
    return pd.DataFrame(results)


def write_schema_and_checksums(parquet_path, df):
    out_dir = parquet_path.parent
    schema = {
        "file": parquet_path.name,
        "rows": int(len(df)),
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "non_null": int(df[col].notna().sum()),
            }
            for col in df.columns
        ],
    }
    (out_dir / "SCHEMA.json").write_text(
        json.dumps(schema, indent=2) + "\n", encoding="utf-8"
    )
    sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    (out_dir / "CHECKSUMS").write_text(
        f"{sha256}  {parquet_path.name}\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=IMAGERY_RAW_DIR)
    parser.add_argument("--out-parquet", type=Path, default=NCR_IMAGERY_PARQUET)
    parser.add_argument("--coverage-csv", type=Path, default=NCR_COVERAGE_CSV)
    parser.add_argument("--revisits-csv", type=Path, default=NCR_REVISITS_CSV)
    args = parser.parse_args(argv)

    df, files_read = parse_raw_directory(args.raw_dir)
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)
    write_schema_and_checksums(args.out_parquet, df)

    coverage = summarize_coverage(df)
    revisits = summarize_revisits(df)
    args.coverage_csv.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.coverage_csv, index=False)
    revisits.to_csv(args.revisits_csv, index=False)

    print(
        f"Parsed {len(df)} unique NCR images from {files_read} tile files -> "
        f"{args.out_parquet}",
        file=sys.stderr,
    )
    if not df.empty:
        fill = {
            col: round(100 * df[col].notna().mean(), 1)
            for col in ["lat", "lon", "heading", "capture_date", "way_id"]
        }
        print("Fill rates (%):", fill, file=sys.stderr)
        print("Period counts:", df["period"].value_counts().to_dict(), file=sys.stderr)
        print(
            "Year counts:",
            df["year"].value_counts(dropna=False).sort_index().to_dict(),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
