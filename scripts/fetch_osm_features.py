"""Fetch and cache Delhi NCR OSM transit and POI layers, and compute point features."""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from scipy.spatial import cKDTree

from scripts.paths import DELHI_ROADS_CSV, OSM_RAW_DIR

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = (
    "mw_delhi_predictors/0.1 "
    "(research; https://github.com/geosensing/mw_delhi_predictors)"
)
NCR_SOUTH, NCR_WEST, NCR_NORTH, NCR_EAST = 28.3, 76.8, 28.9, 77.6
CONNAUGHT_PLACE = (77.2167, 28.6315)
TO_UTM43N = Transformer.from_crs(4326, 32643, always_xy=True)

OVERPASS_QUERIES = {
    "transit": f"""
[out:json][timeout:90];
(
  node["station"="subway"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["railway"="subway_entrance"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["railway"="station"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["highway"="bus_stop"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["amenity"="bus_station"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
);
out body;
""",
    "pois": f"""
[out:json][timeout:120];
(
  node["shop"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["amenity"~"^(marketplace|restaurant|cafe|fast_food|bank|school|college|university|hospital|clinic|place_of_worship)$"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  way["amenity"~"^(marketplace|school|college|university|hospital)$"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  way["leisure"="park"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
  node["leisure"="park"]({NCR_SOUTH},{NCR_WEST},{NCR_NORTH},{NCR_EAST});
);
out center;
""",
}

COMMERCIAL_AMENITIES = {"marketplace", "restaurant", "cafe", "fast_food", "bank"}
EDUCATION_AMENITIES = {"school", "college", "university"}
HEALTH_AMENITIES = {"hospital", "clinic"}
MAJOR_ROAD_TYPES = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}
RESIDENTIAL_ROAD_TYPES = {"residential", "living_street"}


def fetch_osm_layers(osm_dir=OSM_RAW_DIR, force=False):
    osm_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    for name, query in OVERPASS_QUERIES.items():
        out_path = osm_dir / f"{name}.json.gz"
        if out_path.exists() and not force:
            print(f"[osm] cached {out_path}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        resp = requests.post(
            OVERPASS_URL,
            data={"data": query},
            headers=headers,
            timeout=150,
            verify=True,
        )
        resp.raise_for_status()
        payload = resp.json()
        tmp = out_path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        tmp.replace(out_path)
        n_el = len(payload.get("elements", []))
        print(
            f"[osm] fetched {name}: {n_el} elements in "
            f"{time.perf_counter() - t0:.1f}s -> {out_path}",
            file=sys.stderr,
        )


def _extract_xy(elements):
    lons, lats, tags_list = [], [], []
    for el in elements:
        lat = el.get("lat")
        lon = el.get("lon")
        if lat is None or lon is None:
            center = el.get("center") or {}
            lat = center.get("lat")
            lon = center.get("lon")
        if lat is None or lon is None:
            continue
        lons.append(float(lon))
        lats.append(float(lat))
        tags_list.append(el.get("tags") or {})
    if not lons:
        return np.empty((0, 2)), []
    x, y = TO_UTM43N.transform(np.asarray(lons), np.asarray(lats))
    return np.column_stack([x, y]), tags_list


def load_osm_trees(osm_dir=OSM_RAW_DIR):
    """Build UTM Zone 43N cKDTrees for transit and POI categories from cached JSON."""
    with gzip.open(osm_dir / "transit.json.gz", "rt", encoding="utf-8") as fh:
        transit_el = json.load(fh).get("elements", [])
    with gzip.open(osm_dir / "pois.json.gz", "rt", encoding="utf-8") as fh:
        poi_el = json.load(fh).get("elements", [])

    t_xy, t_tags = _extract_xy(transit_el)
    metro_mask = np.array(
        [
            t.get("station") == "subway" or t.get("railway") == "subway_entrance"
            for t in t_tags
        ],
        dtype=bool,
    )
    bus_mask = np.array(
        [
            t.get("highway") == "bus_stop" or t.get("amenity") == "bus_station"
            for t in t_tags
        ],
        dtype=bool,
    )

    p_xy, p_tags = _extract_xy(poi_el)
    commercial_mask = np.array(
        [("shop" in t) or (t.get("amenity") in COMMERCIAL_AMENITIES) for t in p_tags],
        dtype=bool,
    )
    education_mask = np.array(
        [t.get("amenity") in EDUCATION_AMENITIES for t in p_tags], dtype=bool
    )
    health_mask = np.array(
        [t.get("amenity") in HEALTH_AMENITIES for t in p_tags], dtype=bool
    )
    park_mask = np.array([t.get("leisure") == "park" for t in p_tags], dtype=bool)
    worship_mask = np.array(
        [t.get("amenity") == "place_of_worship" for t in p_tags], dtype=bool
    )

    groups = {
        "metro": t_xy[metro_mask],
        "bus": t_xy[bus_mask],
        "commercial": p_xy[commercial_mask],
        "education": p_xy[education_mask],
        "health": p_xy[health_mask],
        "park": p_xy[park_mask],
        "worship": p_xy[worship_mask],
    }
    return {k: (cKDTree(v) if len(v) else None) for k, v in groups.items()}


def load_road_tree(roads_csv=DELHI_ROADS_CSV):
    roads = pd.read_csv(roads_csv, usecols=["lat", "lon", "osm_type"])
    roads = roads.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    x, y = TO_UTM43N.transform(roads["lon"].to_numpy(), roads["lat"].to_numpy())
    xy = np.column_stack([x, y])
    osm_type = roads["osm_type"].fillna("").astype(str).to_numpy()
    return cKDTree(xy), osm_type


def attach_osm_features(df, osm_dir=OSM_RAW_DIR, roads_csv=DELHI_ROADS_CSV):
    """Attach uniform OSM transit, POI, and road features to a lat/lon dataframe."""
    x, y = TO_UTM43N.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    xy = np.column_stack([x, y])
    cx, cy = TO_UTM43N.transform(CONNAUGHT_PLACE[0], CONNAUGHT_PLACE[1])

    trees = load_osm_trees(osm_dir)
    out = pd.DataFrame(index=df.index)
    out["x_m"] = x
    out["y_m"] = y
    out["dist_center_km"] = np.hypot(x - cx, y - cy) / 1000.0

    for name in ("metro", "bus", "commercial"):
        tree = trees[name]
        if tree is not None:
            dist, _ = tree.query(xy, k=1)
            out[f"log_dist_{name}_m"] = np.log1p(dist)
        else:
            out[f"log_dist_{name}_m"] = np.nan

    radius_specs = [
        ("bus", 250.0, "bus_stops_250m"),
        ("commercial", 250.0, "commercial_250m"),
        ("education", 500.0, "education_500m"),
        ("health", 500.0, "health_500m"),
        ("park", 500.0, "parks_500m"),
        ("worship", 500.0, "worship_500m"),
    ]
    for name, radius_m, col in radius_specs:
        tree = trees[name]
        if tree is not None:
            counts = np.fromiter(
                (len(c) for c in tree.query_ball_point(xy, r=radius_m)),
                dtype=float,
                count=len(xy),
            )
            out[col] = np.log1p(counts)
        else:
            out[col] = 0.0

    if roads_csv is not None and Path(roads_csv).exists():
        road_tree, osm_types = load_road_tree(roads_csv)
        _, idx = road_tree.query(xy, k=1)
        nearest_type = osm_types[idx]
        out["is_major_road"] = np.isin(nearest_type, list(MAJOR_ROAD_TYPES)).astype(
            float
        )
        out["is_residential_road"] = np.isin(
            nearest_type, list(RESIDENTIAL_ROAD_TYPES)
        ).astype(float)
        road_counts = np.fromiter(
            (len(c) for c in road_tree.query_ball_point(xy, r=250.0)),
            dtype=float,
            count=len(xy),
        )
        out["road_density_250m"] = np.log1p(road_counts)
    else:
        out["is_major_road"] = 0.0
        out["is_residential_road"] = 0.0
        out["road_density_250m"] = 0.0

    return pd.concat([df.reset_index(drop=True), out.reset_index(drop=True)], axis=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    fetch_osm_layers(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
