"""Count pedestrians in Mapillary NCR frames via museclient (frozen prompt/schema)."""

import argparse
import base64
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MUSECLIENT_SRC = Path("/Users/soodoku/Documents/GitHub/gojiplus/museclient/src")
if MUSECLIENT_SRC.exists() and str(MUSECLIENT_SRC) not in sys.path:
    sys.path.insert(0, str(MUSECLIENT_SRC))

from museclient import Client  # noqa: E402

DEFAULT_MODEL = "muse-spark-1.3"

PROMPT = (
    "You are coding street-level photographs for a demographic study of public space.\n"
    "The attached image is a 1x1 contact sheet containing 1 numbered panel "
    "([1]..[1] in reading order, left-to-right, top-to-bottom).\n"
    "For EACH numbered panel, count visible people in public space (exclude people "
    "inside enclosed cars/buses/trucks, and exclude posters, billboards, mannequins, "
    "or statues):\n"
    "- women_count: adult or adolescent women/girls walking or standing "
    "(pedestrians, not on vehicles)\n"
    "- men_count: adult or adolescent men/boys walking or standing "
    "(pedestrians, not on vehicles)\n"
    "- women_twowheeler: women/girls riding bicycles, motorcycles, or scooters\n"
    "- men_twowheeler: men/boys riding bicycles, motorcycles, or scooters\n"
    "- unclear_count: pedestrians or riders too small, blurred, or occluded to "
    "classify by sex\n"
    "Return JSON with one entry per panel slot 1..1. Do not skip any panel."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slot": {"type": "integer", "minimum": 1},
                    "women_count": {"type": "integer", "minimum": 0},
                    "men_count": {"type": "integer", "minimum": 0},
                    "women_twowheeler": {"type": "integer", "minimum": 0},
                    "men_twowheeler": {"type": "integer", "minimum": 0},
                    "unclear_count": {"type": "integer", "minimum": 0},
                },
                "required": [
                    "slot",
                    "women_count",
                    "men_count",
                    "women_twowheeler",
                    "men_twowheeler",
                    "unclear_count",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

FIELDNAMES = [
    "image",
    "path",
    "grid",
    "slot",
    "women_count",
    "men_count",
    "women_twowheeler",
    "men_twowheeler",
    "unclear_count",
    "pedestrian_female_share",
]


def count_one_image(client, path, max_tokens=4000, reasoning_effort="low"):
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    answer = client.complete(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
        schema=RESPONSE_SCHEMA,
        max_completion_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    items = answer.get("items") or []
    if len(items) != 1 or items[0].get("slot") != 1:
        raise ValueError(f"Unexpected response items: {items}")
    item = items[0]
    wc = int(item["women_count"])
    mc = int(item["men_count"])
    ped = wc + mc
    return {
        "image": path.name,
        "path": str(path),
        "grid": "1x1",
        "slot": 1,
        "women_count": wc,
        "men_count": mc,
        "women_twowheeler": int(item["women_twowheeler"]),
        "men_twowheeler": int(item["men_twowheeler"]),
        "unclear_count": int(item["unclear_count"]),
        "pedestrian_female_share": f"{(wc / ped):.4f}" if ped > 0 else "",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    paths = sorted(p for p in args.images_dir.iterdir() if p.suffix.lower() == ".jpg")
    if args.limit > 0:
        paths = paths[: args.limit]

    done = set()
    if args.out.exists():
        with args.out.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                done.add(row["image"])
    todo = [p for p in paths if p.name not in done]
    print(
        f"Total: {len(paths)}, cached: {len(done)}, todo: {len(todo)} "
        f"(model={args.model}, cap=${args.cap_usd:.2f})",
        file=sys.stderr,
    )
    if not todo:
        return 0

    client = Client(cap_usd=args.cap_usd, workdir=str(args.workdir), model=args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.out.exists()
    saved = 0
    failed = 0

    with args.out.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            fh.flush()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(count_one_image, client, p): p for p in todo}
            for idx, fut in enumerate(as_completed(futs), 1):
                p = futs[fut]
                try:
                    row = fut.result()
                    writer.writerow(row)
                    fh.flush()
                    saved += 1
                except Exception as exc:
                    failed += 1
                    print(
                        f"[fail] {p.name}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                if idx % 25 == 0 or idx == len(todo):
                    sp = client.spend()
                    print(
                        f"[{idx}/{len(todo)}] saved={saved} failed={failed} "
                        f"reported=${sp['reported_usd']:.4f} "
                        f"exposure=${sp['exposure_usd']:.4f}",
                        file=sys.stderr,
                    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
