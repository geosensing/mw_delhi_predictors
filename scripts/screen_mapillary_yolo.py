# /// script
# requires-python = ">=3.11"
# dependencies = ["ultralytics==8.4.215"]
# ///
"""Screen downloaded Mapillary NCR thumbnails with frozen YOLO11s person detector."""

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

from ultralytics import YOLO

WEIGHTS_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent.parent.parent
    / "streetsight/data/cities/google_images/person_detector/yolo11s.pt"
)
DEFAULT_SAMPLE_DIR = (
    Path(__file__).resolve().parent.parent / "data/raw/mapillary_sample"
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if sha != WEIGHTS_SHA:
        raise ValueError(f"Unexpected YOLO11s weights SHA: {sha}")
    model = YOLO(str(args.weights))
    if model.names[0] != "person":
        raise ValueError("Expected COCO class 0 to be person")

    images_dir = args.sample_dir / "images"
    out_csv = args.sample_dir / "yolo_detections.csv"
    existing = {}
    if out_csv.exists():
        with out_csv.open() as fh:
            for row in csv.DictReader(fh):
                existing[row["image_id"]] = row

    img_paths = sorted(images_dir.glob("*.jpg"))
    todo = [p for p in img_paths if p.stem not in existing]
    print(
        f"YOLO11s screening: {len(img_paths)} images total, "
        f"{len(existing)} cached, {len(todo)} to run",
        file=sys.stderr,
    )

    t0 = time.perf_counter()
    for start in range(0, len(todo), args.batch_size):
        end = start + args.batch_size
        batch = todo[start:end]
        results = model.predict(
            [str(p) for p in batch],
            classes=[0],
            conf=0.15,
            iou=0.7,
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        for p, res in zip(batch, results):
            confs = res.boxes.conf.tolist() if res.boxes is not None else []
            existing[p.stem] = {
                "image_id": p.stem,
                "n_person": len(confs),
                "max_conf": round(max(confs), 4) if confs else 0.0,
            }
        done = min(start + len(batch), len(todo))
        if done % 160 == 0 or done == len(todo):
            pos = sum(int(r["n_person"]) >= 1 for r in existing.values())
            print(
                f"[{done}/{len(todo)}] total_pos={pos}/{len(existing)} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                file=sys.stderr,
            )

    tmp = out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "n_person", "max_conf"])
        writer.writeheader()
        for image_id in sorted(existing):
            writer.writerow(existing[image_id])
    tmp.replace(out_csv)
    pos = sum(int(r["n_person"]) >= 1 for r in existing.values())
    print(
        f"Wrote {len(existing)} YOLO detections "
        f"({pos} with n_person >= 1) -> {out_csv}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
