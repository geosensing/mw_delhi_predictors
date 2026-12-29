"""Count archived New Delhi images without selecting for visible people."""

import csv
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from scripts.paths import DEFAULT_ARCHIVE_DIR


def classify_period(row):
    if row["year"] in (None, 1970) or not row["month"] or not row["day"]:
        return "unknown"
    day = date(row["year"], row["month"], row["day"])
    if day < date(2013, 11, 1):
        return "before"
    if day >= date(2016, 2, 1):
        return "after"
    return day.isoformat()


def load_archive_metadata(root):
    ids = pq.read_table(
        root / "simplemaps.parquet",
        columns=["uuid"],
        filters=[("city_ascii", "=", "New Delhi"), ("iso3", "=", "IND")],
    )["uuid"].to_pylist()
    if not ids or len(set(ids)) != len(ids) or None in ids:
        raise ValueError("Expected unique New Delhi image IDs")
    rows = pq.read_table(
        root / "metadata_common_attributes.parquet",
        columns=["uuid", "source", "year", "month", "day", "sequence_id"],
        filters=[("uuid", "in", ids)],
    ).to_pylist()
    if Counter(ids) != Counter(r["uuid"] for r in rows):
        raise ValueError("Missing or duplicated capture records")
    return rows


def summarize_inventory(rows):
    groups = {}
    for row in rows:
        key = row["source"], classify_period(row)
        groups.setdefault(key, []).append(row["sequence_id"])
    for key, sequences in sorted(groups.items()):
        known = [s for s in sequences if s]
        yield (*key, len(sequences), len(set(known)), len(sequences) - len(known))


if __name__ == "__main__":
    rows = load_archive_metadata(
        Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ARCHIVE_DIR
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["source", "period_or_date", "images", "known_sequences", "missing_sequence"]
    )
    writer.writerows(summarize_inventory(rows))
