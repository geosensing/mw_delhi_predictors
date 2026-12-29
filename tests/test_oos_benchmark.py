"""Unit tests for OSM feature attachment, 2 km spatial blocks, and OOS evaluation."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from scripts.fetch_osm_features import attach_osm_features
from scripts.run_oos_benchmark import (
    build_spatial_block_folds,
    evaluate_spatial_female_share,
)


class OosBenchmarkTest(unittest.TestCase):
    def test_spatial_block_folds_enforce_500m_buffer(self):
        # Place points in 3 well-separated 2 km blocks plus a border point 200 m away.
        df = pd.DataFrame(
            [
                {"x_m": 100.0, "y_m": 100.0},
                {"x_m": 1900.0, "y_m": 100.0},
                {"x_m": 2100.0, "y_m": 100.0},  # 200 m from row 1, different 2 km block
                {"x_m": 6000.0, "y_m": 100.0},
            ]
        )
        splits = build_spatial_block_folds(df, block_m=2000.0, buffer_m=500.0)
        xy = df[["x_m", "y_m"]].to_numpy()
        for train, test in splits:
            min_dist = cdist(xy[train], xy[test]).min()
            self.assertGreater(min_dist, 500.0)
            if 1 in test:
                self.assertNotIn(2, train)
                self.assertIn(3, train)

    def test_attach_osm_features_counts_and_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            osm_dir = Path(tmp)
            transit = {
                "elements": [
                    {
                        "lat": 28.6315,
                        "lon": 77.2167,
                        "tags": {"station": "subway"},
                    },
                    {
                        "lat": 28.6316,
                        "lon": 77.2168,
                        "tags": {"highway": "bus_stop"},
                    },
                ]
            }
            pois = {
                "elements": [
                    {
                        "lat": 28.6315,
                        "lon": 77.2168,
                        "tags": {"shop": "clothes"},
                    },
                    {
                        "lat": 28.6320,
                        "lon": 77.2170,
                        "tags": {"amenity": "school"},
                    },
                ]
            }
            with gzip.open(osm_dir / "transit.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(transit, fh)
            with gzip.open(osm_dir / "pois.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(pois, fh)

            pts = pd.DataFrame(
                [
                    {"lat": 28.6315, "lon": 77.2167},  # at Connaught Place
                    {"lat": 28.5000, "lon": 77.0000},  # far away
                ]
            )
            out = attach_osm_features(pts, osm_dir=osm_dir, roads_csv=None)
            self.assertLess(out["log_dist_metro_m"].iloc[0], 1.0)
            self.assertGreater(out["log_dist_metro_m"].iloc[1], 8.0)
            self.assertAlmostEqual(out["commercial_250m"].iloc[0], np.log1p(1.0))
            self.assertAlmostEqual(out["commercial_250m"].iloc[1], 0.0)
            self.assertAlmostEqual(out["education_500m"].iloc[0], np.log1p(1.0))

    def test_female_share_evaluation_recovers_signal(self):
        rng = np.random.default_rng(7)
        rows = []
        for blk in range(6):
            for j in range(15):
                feat = float(j % 2)
                n = 10
                p = 0.45 if feat > 0.5 else 0.10
                w = float(rng.binomial(n, p))
                rows.append(
                    {
                        "x_m": blk * 4000.0 + j * 10.0,
                        "y_m": 100.0,
                        "feat": feat,
                        "women_count": w,
                        "men_count": float(n - w),
                    }
                )
        df = pd.DataFrame(rows)
        splits = build_spatial_block_folds(df, block_m=2000.0, buffer_m=500.0)
        res = evaluate_spatial_female_share(df, splits, {"feat": ["feat"]}, "synth")
        by_name = {r["feature_set"]: r for r in res}
        self.assertGreater(by_name["feat"]["brier_skill_pct"], 20.0)


if __name__ == "__main__":
    unittest.main()
