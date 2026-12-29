"""Resumable tiled fetcher for Delhi NCR KartaView and Mapillary v4 metadata."""

import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from scripts.paths import IMAGERY_FRAME_PARQUET, IMAGERY_RAW_DIR

NCR_BBOX = (76.8, 28.3, 77.6, 28.9)  # (min_lon, min_lat, max_lon, max_lat)
CENTRAL_DELHI = (77.22, 28.63)
TILE_STEP_DEG = 0.05
KARTAVIEW_URL = "https://api.kartaview.org/2.0/photo/"
KARTAVIEW_PAGE_SIZE = 150
MAPILLARY_VTP_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}"
MAPILLARY_VTP_ZOOM = 14
MAPILLARY_CONFIG_PATH = Path.home() / ".config/mapillary/auth.json"
REQUEST_TIMEOUT_S = 30
MAX_RETRIES = 6


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_mapillary_token(config_path=MAPILLARY_CONFIG_PATH):
    """Read MAPILLARY_TOKEN from env, falling back to ~/.config/mapillary/auth.json."""
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if token:
        return token
    if config_path.exists():
        txt = config_path.read_text(encoding="utf-8", errors="ignore").strip()
        match = re.search(r"MLY\|[^\s\"']+", txt)
        if match:
            return match.group(0)
    return ""


def lonlat_to_xyz(lon, lat, zoom):
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def xyz_center_lonlat(x, y, zoom):
    n = 2**zoom
    lon = (x + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / n))))
    return lon, lat


def build_tile_frame(
    sources, bbox=NCR_BBOX, step_deg=TILE_STEP_DEG, center=CENTRAL_DELHI
):
    min_lon, min_lat, max_lon, max_lat = bbox
    rows = []
    for source in sources:
        if source == "kartaview":
            n_cols = round((max_lon - min_lon) / step_deg)
            n_rows = round((max_lat - min_lat) / step_deg)
            for row in range(n_rows):
                se_lat = round(min_lat + row * step_deg, 6)
                nw_lat = round(min(se_lat + step_deg, max_lat), 6)
                mid_lat = (se_lat + nw_lat) / 2
                for col in range(n_cols):
                    nw_lng = round(min_lon + col * step_deg, 6)
                    se_lng = round(min(nw_lng + step_deg, max_lon), 6)
                    mid_lon = (nw_lng + se_lng) / 2
                    dist = math.hypot(mid_lon - center[0], mid_lat - center[1])
                    rows.append(
                        dict(
                            tile_id=f"kartaview_r{row:02d}_c{col:02d}",
                            source="kartaview",
                            row=row,
                            col=col,
                            z=0,
                            x=0,
                            y=0,
                            nw_lat=nw_lat,
                            nw_lng=nw_lng,
                            se_lat=se_lat,
                            se_lng=se_lng,
                            center_dist_deg=round(dist, 6),
                        )
                    )
        elif source == "mapillary":
            x0, y1 = lonlat_to_xyz(min_lon, min_lat, MAPILLARY_VTP_ZOOM)
            x1, y0 = lonlat_to_xyz(max_lon, max_lat, MAPILLARY_VTP_ZOOM)
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    mid_lon, mid_lat = xyz_center_lonlat(x, y, MAPILLARY_VTP_ZOOM)
                    dist = math.hypot(mid_lon - center[0], mid_lat - center[1])
                    rows.append(
                        dict(
                            tile_id=f"mapillary_z{MAPILLARY_VTP_ZOOM}_{x}_{y}",
                            source="mapillary",
                            row=y - y0,
                            col=x - x0,
                            z=MAPILLARY_VTP_ZOOM,
                            x=x,
                            y=y,
                            nw_lat=math.nan,
                            nw_lng=math.nan,
                            se_lat=math.nan,
                            se_lng=math.nan,
                            center_dist_deg=round(dist, 6),
                        )
                    )
    frame = pd.DataFrame(rows).sort_values(
        ["source", "center_dist_deg", "row", "col"], ignore_index=True
    )
    return frame


def read_checkpoint(path):
    """Return (is_done, last_ok_page, last_next_url) tolerating truncated gzip."""
    if not path.exists():
        return False, 0, None
    done = False
    last_ok_page = 0
    last_next_url = None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if record.get("done") is True:
                    done = True
                elif record.get("ok") is True:
                    page = int(record.get("page", 0))
                    if page > last_ok_page:
                        last_ok_page = page
                        last_next_url = record.get("next_url")
    except (EOFError, OSError, zlib.error):
        pass
    return done, last_ok_page, last_next_url


def append_jsonl_gz(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        fh.flush()


def request_with_retry(session, url, params=None, headers=None):
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(
                url,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_S,
                verify=True,
            )
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else min(60.0, 2.0**attempt)
                )
                time.sleep(wait + random.uniform(0.1, 1.0))
                continue
            if 500 <= resp.status_code < 600:
                if "MLYApiException" in resp.text and '"code":190' in resp.text:
                    return resp
                if attempt < MAX_RETRIES:
                    time.sleep(min(60.0, 2.0**attempt) + random.uniform(0.1, 1.0))
                    continue
            return resp
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt >= 3:
                print(
                    f"[retry {attempt}/{MAX_RETRIES}] {url} error={exc}",
                    file=sys.stderr,
                )
            time.sleep(min(120.0, 2.0**attempt) + random.uniform(0.1, 1.0))
    raise RuntimeError(f"Request failed after {MAX_RETRIES} attempts: {last_exc}")


def fetch_kartaview_tile(tile, raw_dir):
    path = raw_dir / "kartaview" / f"{tile['tile_id']}.jsonl.gz"
    done, last_ok_page, _ = read_checkpoint(path)
    if done:
        return dict(tile_id=tile["tile_id"], status="cached", pages=0, items=0)

    session = requests.Session()
    page = last_ok_page + 1
    pages_fetched = 0
    total_items = 0
    while True:
        params = {
            "nwLat": tile["nw_lat"],
            "nwLng": tile["nw_lng"],
            "seLat": tile["se_lat"],
            "seLng": tile["se_lng"],
            "itemsPerPage": KARTAVIEW_PAGE_SIZE,
            "page": page,
        }
        try:
            resp = request_with_retry(session, KARTAVIEW_URL, params=params)
            body = resp.json()
        except Exception as exc:
            append_jsonl_gz(
                path,
                dict(
                    tile_id=tile["tile_id"],
                    source="kartaview",
                    page=page,
                    ok=False,
                    reason=f"exception:{type(exc).__name__}:{exc}",
                    fetched_at=utc_now(),
                ),
            )
            return dict(
                tile_id=tile["tile_id"],
                status="failed",
                pages=pages_fetched,
                items=total_items,
            )

        api_status = body.get("status") or {}
        api_code = api_status.get("apiCode")
        if resp.status_code != 200 or api_code != 600:
            append_jsonl_gz(
                path,
                dict(
                    tile_id=tile["tile_id"],
                    source="kartaview",
                    page=page,
                    ok=False,
                    reason=f"http_{resp.status_code}_api_{api_code}",
                    fetched_at=utc_now(),
                    response=body,
                ),
            )
            return dict(
                tile_id=tile["tile_id"],
                status="failed",
                pages=pages_fetched,
                items=total_items,
            )

        result = body.get("result") or {}
        items = result.get("data") or []
        has_more = bool(result.get("hasMoreData"))
        append_jsonl_gz(
            path,
            dict(
                tile_id=tile["tile_id"],
                source="kartaview",
                page=page,
                ok=True,
                reason="ok" if items else "empty",
                fetched_at=utc_now(),
                item_count=len(items),
                has_more=has_more,
                response=body,
            ),
        )
        pages_fetched += 1
        total_items += len(items)
        if not has_more or not items:
            break
        page += 1

    append_jsonl_gz(
        path,
        dict(
            tile_id=tile["tile_id"],
            source="kartaview",
            done=True,
            pages=page,
            fetched_at=utc_now(),
        ),
    )
    return dict(
        tile_id=tile["tile_id"], status="done", pages=pages_fetched, items=total_items
    )


def check_mapillary_token(token):
    if not token:
        return False, "MAPILLARY_TOKEN not set and ~/.config/mapillary/auth.json absent"
    x, y = lonlat_to_xyz(CENTRAL_DELHI[0], CENTRAL_DELHI[1], MAPILLARY_VTP_ZOOM)
    url = MAPILLARY_VTP_URL.format(z=MAPILLARY_VTP_ZOOM, x=x, y=y)
    try:
        resp = requests.get(
            url, params={"access_token": token}, timeout=15, verify=True
        )
        if resp.status_code in (200, 204):
            return True, "ok"
        return False, f"http_{resp.status_code}"
    except requests.RequestException as exc:
        return False, f"request_error:{exc}"


def fetch_mapillary_tile(tile, raw_dir, token):
    z, x, y = int(tile["z"]), int(tile["x"]), int(tile["y"])
    tile_dir = raw_dir / "mapillary_vtp" / str(z) / str(x)
    pbf_path = tile_dir / f"{y}.pbf"
    empty_marker = tile_dir / f"{y}.empty"
    if pbf_path.exists() or empty_marker.exists():
        return dict(tile_id=tile["tile_id"], status="cached", pages=0, items=0)

    session = requests.Session()
    url = MAPILLARY_VTP_URL.format(z=z, x=x, y=y)
    try:
        resp = request_with_retry(session, url, params={"access_token": token})
    except Exception:
        return dict(tile_id=tile["tile_id"], status="failed", pages=0, items=0)

    if resp.status_code == 204 or (resp.status_code == 200 and len(resp.content) == 0):
        tile_dir.mkdir(parents=True, exist_ok=True)
        empty_marker.write_text(utc_now() + "\n", encoding="utf-8")
        return dict(tile_id=tile["tile_id"], status="done", pages=1, items=0)

    if resp.status_code != 200:
        return dict(tile_id=tile["tile_id"], status="failed", pages=0, items=0)

    tile_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tile_dir / f"{y}.pbf.tmp"
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(pbf_path)
    return dict(
        tile_id=tile["tile_id"], status="done", pages=1, items=len(resp.content)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["kartaview", "mapillary", "all"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--raw-dir", type=Path, default=IMAGERY_RAW_DIR)
    args = parser.parse_args(argv)

    requested = ["kartaview", "mapillary"] if args.source == "all" else [args.source]
    token = load_mapillary_token()
    active_sources = []
    for src in requested:
        if src == "mapillary":
            ok, msg = check_mapillary_token(token)
            if not ok:
                print(
                    f"[mapillary] skipping live fetch ({msg})",
                    file=sys.stderr,
                )
                continue
        active_sources.append(src)

    if not active_sources:
        print("No active sources to fetch.", file=sys.stderr)
        return 1

    frame = build_tile_frame(active_sources)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    frame_path = args.raw_dir / IMAGERY_FRAME_PARQUET.name
    frame.to_parquet(frame_path, index=False)
    print(
        f"Enumerated {len(frame)} tiles for {active_sources} -> {frame_path}",
        file=sys.stderr,
    )

    tiles = frame.to_dict("records")
    if args.max_tiles is not None:
        tiles = tiles[: args.max_tiles]

    t0 = time.perf_counter()
    completed = 0
    failed = 0
    total_items = 0
    total_pages = 0

    def run_tile(tile):
        if tile["source"] == "kartaview":
            return fetch_kartaview_tile(tile, args.raw_dir)
        return fetch_mapillary_tile(tile, args.raw_dir, token)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_tile, t): t for t in tiles}
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            total_items += res["items"]
            total_pages += res["pages"]
            if res["status"] == "failed":
                failed += 1
            if (
                res["status"] != "cached"
                or completed % 32 == 0
                or completed == len(tiles)
            ):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{completed}/{len(tiles)}] tile={res['tile_id']} "
                    f"status={res['status']} pages={res['pages']} "
                    f"items={res['items']} workers={args.workers} "
                    f"elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                )

    elapsed = time.perf_counter() - t0
    print(
        f"Finished {completed} tiles (failed={failed}, pages={total_pages}, "
        f"items={total_items}) in {elapsed:.1f}s",
        file=sys.stderr,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
