"""Sample 2024-2026 Mapillary NCR frames by 1 km cell and fetch 1024px thumbnails."""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer

from scripts.fetch_ncr_imagery import load_mapillary_token, request_with_retry
from scripts.paths import DELHI_POOLED_PARQUET, NCR_IMAGERY_PARQUET, RAW_DIR

SAMPLE_DIR = RAW_DIR / "mapillary_sample"
TO_UTM43N = Transformer.from_crs(4326, 32643, always_xy=True)
GRAPH_URL = "https://graph.mapillary.com/{image_id}"


def build_stratified_sample(
    ncr_parquet=NCR_IMAGERY_PARQUET,
    labeled_parquet=DELHI_POOLED_PARQUET,
    min_year=2024,
    per_cell=2,
    seed=42,
):
    ncr = pd.read_parquet(ncr_parquet)
    mly = ncr[
        (ncr["source"] == "mapillary")
        & (ncr["year"] >= min_year)
        & (ncr["projection"] == "PLANE")
    ].copy()
    mx, my = TO_UTM43N.transform(mly["lon"].to_numpy(), mly["lat"].to_numpy())
    mly["x_m"] = mx
    mly["y_m"] = my
    mly["cell_1km"] = [
        f"{int(a)}_{int(b)}" for a, b in zip(np.floor(mx / 1000), np.floor(my / 1000))
    ]

    labeled = pd.read_parquet(labeled_parquet)
    lx, ly = TO_UTM43N.transform(labeled["lon"].to_numpy(), labeled["lat"].to_numpy())
    labeled_cells = {
        f"{int(a)}_{int(b)}" for a, b in zip(np.floor(lx / 1000), np.floor(ly / 1000))
    }
    mly["is_unseen_1km_cell"] = ~mly["cell_1km"].isin(labeled_cells)

    rng = np.random.default_rng(seed)
    chosen = []
    for _, grp in mly.groupby("cell_1km", sort=True):
        # Shuffle deterministically, preferring distinct sequences first.
        order = rng.permutation(len(grp))
        g = grp.iloc[order]
        picked_idx = []
        seen_seqs = set()
        for idx, seq in zip(g.index, g["sequence_id"]):
            if seq not in seen_seqs:
                picked_idx.append(idx)
                seen_seqs.add(seq)
                if len(picked_idx) == per_cell:
                    break
        if len(picked_idx) < per_cell:
            for idx in g.index:
                if idx not in picked_idx:
                    picked_idx.append(idx)
                    if len(picked_idx) == per_cell:
                        break
        chosen.append(mly.loc[picked_idx])

    sample = (
        pd.concat(chosen, ignore_index=True)
        .sort_values(
            ["is_unseen_1km_cell", "cell_1km", "image_id"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
    return sample


def download_one_thumbnail(row, images_dir, token):
    image_id = str(row["image_id"])
    out_path = images_dir / f"{image_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4096:
        with open(out_path, "rb") as fh:
            if fh.read(3) == b"\xff\xd8\xff":
                return dict(
                    image_id=image_id, status="cached", bytes=out_path.stat().st_size
                )

    session = requests.Session()
    try:
        meta = request_with_retry(
            session,
            GRAPH_URL.format(image_id=image_id),
            params={"access_token": token, "fields": "id,thumb_1024_url"},
        )
        if meta.status_code != 200:
            return dict(
                image_id=image_id, status=f"meta_http_{meta.status_code}", bytes=0
            )
        url = (meta.json() or {}).get("thumb_1024_url")
        if not url:
            return dict(image_id=image_id, status="no_thumb_url", bytes=0)
        img_resp = request_with_retry(session, url)
        if img_resp.status_code != 200 or not img_resp.content.startswith(
            b"\xff\xd8\xff"
        ):
            return dict(
                image_id=image_id, status=f"img_http_{img_resp.status_code}", bytes=0
            )
        if len(img_resp.content) <= 4096:
            return dict(
                image_id=image_id, status="too_small", bytes=len(img_resp.content)
            )
        images_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".jpg.tmp")
        tmp.write_bytes(img_resp.content)
        tmp.replace(out_path)
        return dict(image_id=image_id, status="done", bytes=len(img_resp.content))
    except Exception as exc:
        return dict(image_id=image_id, status=f"err:{type(exc).__name__}", bytes=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=SAMPLE_DIR)
    args = parser.parse_args(argv)

    token = load_mapillary_token()
    if not token:
        print("Mapillary token not found.", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.csv"
    if manifest_path.exists():
        sample = pd.read_csv(manifest_path, dtype={"image_id": str})
    else:
        sample = build_stratified_sample(per_cell=args.per_cell)
        sample.to_csv(manifest_path, index=False)

    n_cells = sample["cell_1km"].nunique()
    n_unseen = sample.loc[sample["is_unseen_1km_cell"], "cell_1km"].nunique()
    print(
        f"Manifest: {len(sample)} frames across {n_cells} 1 km cells "
        f"({n_unseen} unseen cells)",
        file=sys.stderr,
    )

    rows = sample.to_dict("records")
    if args.limit is not None:
        rows = rows[: args.limit]

    images_dir = args.out_dir / "images"
    t0 = time.perf_counter()
    ok = 0
    failed = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_one_thumbnail, r, images_dir, token) for r in rows]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res["status"] in ("done", "cached"):
                ok += 1
                total_bytes += res["bytes"]
            else:
                failed += 1
            if idx % 100 == 0 or idx == len(rows):
                print(
                    f"[{idx}/{len(rows)}] ok={ok} failed={failed} "
                    f"mb={total_bytes / 1e6:.1f} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    file=sys.stderr,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
