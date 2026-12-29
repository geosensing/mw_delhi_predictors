"""Unit tests for cross-source Delhi spatial splits and crowd decomposition."""

import unittest

import pandas as pd

from scripts.compare_delhi_sources import (
    build_generic_spatial_folds,
    compute_classified_composition,
)


class CompareDelhiSourcesTest(unittest.TestCase):
    def test_spatial_folds_exclude_buffer_and_shared_road(self):
        df = pd.DataFrame(
            [
                {"lat": 28.6000, "lon": 77.2000, "road": "MG Road"},
                {"lat": 28.6002, "lon": 77.2000, "road": "Side St"},
                {"lat": 28.6200, "lon": 77.2000, "road": "MG Road"},
                {"lat": 28.6200, "lon": 77.2200, "road": "Ring Road"},
            ]
        )
        splits = build_generic_spatial_folds(df, group_cols=["road"])
        # Cell holding row 0 (and nearby row 1) must exclude row 2 (same road)
        # while retaining row 3 (far away, different road).
        found = False
        for train, test in splits:
            if 0 in test:
                found = True
                self.assertNotIn(1, train)
                self.assertNotIn(2, train)
                self.assertIn(3, train)
        self.assertTrue(found)

    def test_constant_share_composition_matches_binomial_formula(self):
        df = pd.DataFrame(
            [
                {"women_count": 1.0, "men_count": 1.0, "seen": 1},
                {"women_count": 0.0, "men_count": 2.0, "seen": 0},
                {"women_count": 2.0, "men_count": 6.0, "seen": 1},
                {"women_count": 0.0, "men_count": 0.0, "seen": 0},
            ]
        )
        rows = compute_classified_composition(df)
        by_bin = {r["crowd_bin"]: r for r in rows}
        # Pooled share: (1 + 0 + 2) / (2 + 2 + 8) = 3 / 12 = 0.25
        self.assertAlmostEqual(by_bin["1-3"]["pooled_female_pct"], 25.0)
        # For n=2, 1 - 0.75^2 = 0.4375 -> 43.75%
        self.assertAlmostEqual(by_bin["1-3"]["constant_share_presence_pct"], 43.75)
        # For n=8, 1 - 0.75^8
        expected_8 = 100.0 * (1.0 - 0.75**8)
        self.assertAlmostEqual(
            by_bin["8+"]["constant_share_presence_pct"], expected_8, places=5
        )
        # Empty street (0 women, 0 men) is excluded from classified bins.
        self.assertEqual(sum(r["photos"] for r in rows), 3)


if __name__ == "__main__":
    unittest.main()
