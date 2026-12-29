"""Unit tests for Delhi NCR imagery tile framing, checkpoints, parsing, and revisits."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.fetch_ncr_imagery import (
    NCR_BBOX,
    append_jsonl_gz,
    build_tile_frame,
    read_checkpoint,
)
from scripts.parse_ncr_imagery import (
    classify_ncr_period,
    parse_raw_directory,
    summarize_coverage,
    summarize_revisits,
)


class ImageryFetcherAndParserTest(unittest.TestCase):
    def test_tile_frame_covers_ncr_bbox(self):
        frame = build_tile_frame(["kartaview"], bbox=NCR_BBOX, step_deg=0.05)
        self.assertEqual(len(frame), 192)
        self.assertEqual(frame["tile_id"].nunique(), 192)
        self.assertAlmostEqual(frame["nw_lng"].min(), 76.8)
        self.assertAlmostEqual(frame["se_lng"].max(), 77.6)
        self.assertAlmostEqual(frame["se_lat"].min(), 28.3)
        self.assertAlmostEqual(frame["nw_lat"].max(), 28.9)
        self.assertLessEqual(
            frame["center_dist_deg"].iloc[0], frame["center_dist_deg"].iloc[-1]
        )

    def test_checkpoint_tolerates_truncated_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.jsonl.gz"
            append_jsonl_gz(path, {"ok": True, "page": 1, "response": {}})
            append_jsonl_gz(path, {"ok": True, "page": 2, "response": {}})
            # Append trailing garbage bytes to simulate an interrupted write.
            with open(path, "ab") as fh:
                fh.write(b"\x1f\x8btruncated")
            done, last_page, _ = read_checkpoint(path)
            self.assertFalse(done)
            self.assertEqual(last_page, 2)

    def test_classify_ncr_period(self):
        self.assertEqual(classify_ncr_period("2013-10-31"), "before_2013_11")
        self.assertEqual(classify_ncr_period("2013-11-01"), "audit_2013_2016")
        self.assertEqual(classify_ncr_period("2016-01-31"), "audit_2013_2016")
        self.assertEqual(classify_ncr_period("2016-02-01"), "post_2016")
        self.assertEqual(classify_ncr_period("1970-01-01"), "unknown")
        self.assertEqual(classify_ncr_period(None), "unknown")

    def test_parse_deduplicates_filters_bbox_and_finds_revisits(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            kv_dir = raw_dir / "kartaview"
            kv_dir.mkdir(parents=True)
            tile_path = kv_dir / "kartaview_r00_c00.jsonl.gz"
            payload = {
                "tile_id": "kartaview_r00_c00",
                "source": "kartaview",
                "page": 1,
                "ok": True,
                "response": {
                    "result": {
                        "data": [
                            {
                                "id": "1",
                                "sequenceId": "10",
                                "wayId": "999",
                                "lat": "28.6300",
                                "lng": "77.2200",
                                "heading": "90.0",
                                "shotDate": "2015-09-06 10:00:00.000",
                                "dateAdded": "2015-09-07 10:00:00",
                            },
                            {
                                "id": "1",
                                "sequenceId": "10",
                                "wayId": "999",
                                "lat": "28.6300",
                                "lng": "77.2200",
                                "heading": "90.0",
                                "shotDate": "2015-09-06 10:00:00.000",
                            },
                            {
                                "id": "2",
                                "sequenceId": "20",
                                "wayId": "999",
                                "lat": "28.63005",
                                "lng": "77.22005",
                                "heading": "105.0",
                                "shotDate": "2021-12-21 09:00:00.000",
                            },
                            {
                                "id": "3",
                                "sequenceId": "30",
                                "wayId": "999",
                                "lat": "29.5000",
                                "lng": "78.5000",
                                "heading": "90.0",
                                "shotDate": "2021-12-21 09:00:00.000",
                            },
                        ]
                    }
                },
            }
            with gzip.open(tile_path, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\n")

            df, n_files = parse_raw_directory(raw_dir)
            self.assertEqual(n_files, 1)
            self.assertEqual(len(df), 2)
            cov = summarize_coverage(df)
            self.assertEqual(set(cov["period"]), {"audit_2013_2016", "post_2016"})
            rev = summarize_revisits(df, radii_m=(25,))
            audit_row = rev[rev["comparison"] == "audit_2013_2016_vs_post_2016"].iloc[0]
            self.assertEqual(int(audit_row["aligned_same_way_frames"]), 1)
            self.assertEqual(int(audit_row["aligned_same_way_ways"]), 1)


if __name__ == "__main__":
    unittest.main()
