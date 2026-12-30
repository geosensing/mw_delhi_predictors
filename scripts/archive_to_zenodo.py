"""Package sampled NCR street photos and publish a restricted Zenodo archive."""

import argparse
import configparser
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import requests

from scripts.paths import OUTPUTS_DIR, RAW_DIR

SAMPLE_DIR = RAW_DIR / "mapillary_sample"
ZENODO_INI = Path.home() / ".config/zenodo.ini"
ZENODO_API = "https://zenodo.org/api/deposit/depositions"
RECEIPT_JSON = OUTPUTS_DIR / "zenodo_archive.json"


def load_zenodo_token(config_path=ZENODO_INI):
    cfg = configparser.ConfigParser()
    cfg.read(config_path, encoding="utf-8")
    token = cfg.get("zenodo", "api_token", fallback="").strip()
    if not token:
        raise RuntimeError(f"No [zenodo] api_token found in {config_path}")
    return token


def file_md5_and_sha256(path):
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def build_photo_tarball(sample_dir=SAMPLE_DIR):
    tar_path = sample_dir / "ncr_mapillary_sample_2024_2026.tar.gz"
    images_dir = sample_dir / "images"
    jpgs = sorted(images_dir.glob("*.jpg"))
    if not jpgs:
        raise ValueError(f"No JPEGs found in {images_dir}")

    checksum_lines = []
    for p in jpgs:
        _, sha = file_md5_and_sha256(p)
        checksum_lines.append(f"{sha}  images/{p.name}")
    checksums_path = sample_dir / "SHA256SUMS.txt"
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    tmp = tar_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for name in (
            "manifest.csv",
            "yolo_detections.csv",
            "muse_counts.csv",
            "SHA256SUMS.txt",
        ):
            fp = sample_dir / name
            if fp.exists():
                tf.add(fp, arcname=name)
        for p in jpgs:
            tf.add(p, arcname=f"images/{p.name}")
    tmp.replace(tar_path)
    return tar_path, checksums_path, len(jpgs)


def publish_restricted_zenodo(tar_path, n_images, publish=True):
    token = load_zenodo_token()
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Create deposition with restricted access metadata.
    metadata = {
        "metadata": {
            "title": (
                "Delhi NCR Mapillary Street Imagery Sample (2024-2026) for "
                "geosensing/mw_delhi_predictors"
            ),
            "upload_type": "dataset",
            "description": (
                f"Spatially stratified sample of {n_images} Mapillary street-level "
                "photographs (2024-2026) across 521 1 km UTM Zone 43N grid cells "
                "in Delhi NCR, paired with manifest metadata, YOLO11s person "
                "detections, and Muse pedestrian counts for external out-of-sample "
                "evaluation in geosensing/mw_delhi_predictors."
            ),
            "creators": [{"name": "Sood, Gaurav"}],
            "access_right": "restricted",
            "access_conditions": (
                "Restricted to researchers for academic replication of "
                "geosensing/mw_delhi_predictors. Street photographs contain "
                "visible pedestrians and are not redistributed publicly."
            ),
            "keywords": [
                "Delhi NCR",
                "street-level imagery",
                "Mapillary",
                "pedestrian counts",
                "gender",
            ],
            "related_identifiers": [
                {
                    "identifier": "https://github.com/geosensing/mw_delhi_predictors",
                    "relation": "isSupplementTo",
                    "scheme": "url",
                }
            ],
        }
    }
    resp = requests.post(ZENODO_API, headers=headers, json=metadata, timeout=60)
    resp.raise_for_status()
    dep = resp.json()
    dep_id = dep["id"]
    bucket_url = dep["links"]["bucket"]

    # 2. Upload tarball via bucket PUT API.
    local_md5, local_sha256 = file_md5_and_sha256(tar_path)
    local_size = tar_path.stat().st_size
    with open(tar_path, "rb") as fh:
        up = requests.put(
            f"{bucket_url}/{tar_path.name}",
            data=fh,
            headers=headers,
            timeout=600,
        )
    up.raise_for_status()
    up_info = up.json()
    remote_md5 = up_info.get("checksum", "").removeprefix("md5:")
    if remote_md5 != local_md5 or int(up_info.get("size", -1)) != local_size:
        raise RuntimeError(
            f"Upload mismatch: local=({local_size}, {local_md5}) "
            f"remote=({up_info.get('size')}, {remote_md5})"
        )

    # 3. Publish deposition if requested, then verify via separate GET.
    if publish:
        pub = requests.post(
            f"{ZENODO_API}/{dep_id}/actions/publish", headers=headers, timeout=60
        )
        pub.raise_for_status()

    check = requests.get(f"{ZENODO_API}/{dep_id}", headers=headers, timeout=60)
    check.raise_for_status()
    rec = check.json()
    access = rec.get("metadata", {}).get("access_right")
    if access != "restricted":
        raise RuntimeError(f"Expected access_right=restricted, got {access}")

    doi = rec.get("doi") or rec.get("metadata", {}).get("prereserve_doi", {}).get("doi")
    receipt = {
        "deposition_id": dep_id,
        "state": rec.get("state"),
        "submitted": rec.get("submitted"),
        "access_right": rec["metadata"]["access_right"],
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}" if doi else "",
        "record_url": rec.get("links", {}).get("record_html", ""),
        "filename": tar_path.name,
        "n_images": n_images,
        "size_bytes": local_size,
        "md5": local_md5,
        "sha256": local_sha256,
    }
    RECEIPT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--draft-only", action="store_true")
    args = parser.parse_args(argv)

    tar_path, _, n_images = build_photo_tarball(args.sample_dir)
    print(
        f"Built {tar_path.name} ({n_images} images, "
        f"{tar_path.stat().st_size / 1e6:.1f} MB)",
        file=sys.stderr,
    )
    receipt = publish_restricted_zenodo(
        tar_path, n_images=n_images, publish=not args.draft_only
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
