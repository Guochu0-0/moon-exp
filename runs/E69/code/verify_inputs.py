"""Verify the official PSC6K splits and inputs from a GPFS compute node."""

import argparse
import csv
import hashlib
import json
import math
import socket
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath

import torch
from PIL import Image


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def read_rows(path, split, columns):
    rows = Counter()
    tail = ("flip",) if split == "train" else ("XA", "YA", "XB", "YB")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != [*columns, "class", *tail]:
            raise ValueError(f"{path}: unexpected fields {reader.fieldnames}")
        for row in reader:
            images = tuple(PurePosixPath(row[column]) for column in columns)
            if any(image.is_absolute() or not image.parts or ".." in image.parts for image in images):
                raise ValueError(f"{path}:{reader.line_num}: invalid image path")
            if split == "train":
                flip = int(row["flip"])
                if flip not in (0, 1):
                    raise ValueError(f"{path}:{reader.line_num}: invalid flip {flip}")
                measurement = (flip,)
            else:
                measurement = tuple(tuple(map(float, row[name].split(";"))) for name in tail)
                if any(len(axis) != 8 or not all(map(math.isfinite, axis)) for axis in measurement):
                    raise ValueError(f"{path}:{reader.line_num}: expected eight finite points on each image")
            rows[(*images, int(row["class"]), *measurement)] += 1
    return rows


def check_split(annotations, split):
    ps = annotations / f"{split}_pairs_ps.csv"
    st = annotations / f"{split}_pairs_st.csv"
    standard = read_rows(ps, split, ("photo", "sketch"))
    directions = read_rows(st, split, ("source_image", "target_image"))
    if not standard or any(count != 1 for count in standard.values()):
        raise ValueError(f"{ps}: expected distinct nonempty rows")

    both_directions = Counter(standard)
    pairs = Counter()
    for photo, sketch, category, *measurement in standard:
        pairs[photo, sketch, category] += 1
        reverse = measurement if split == "train" else measurement[2:] + measurement[:2]
        both_directions[(sketch, photo, category, *reverse)] += 1
    if both_directions != directions:
        raise ValueError(f"{st}: source/target rows differ from the photo/sketch rows")

    if split == "train" and any(count != 2 for count in pairs.values()):
        raise ValueError(f"{ps}: each training pair must have one row per flip setting")
    if split == "test" and (len(pairs) != 6250 or len(standard) != 6250):
        raise ValueError(f"{ps}: expected 6,250 unique test pairs")

    photos = {photo for photo, _, _ in pairs}
    sketches = {sketch for _, sketch, _ in pairs}
    stats = {
        "photo_sketch_rows": len(standard),
        "source_target_rows": sum(directions.values()),
        "pairs": len(pairs),
        "photos": len(photos),
        "sketches": len(sketches),
        "categories": len({category for _, _, category in pairs}),
        "csv": {"photo_sketch": fingerprint(ps), "source_target": fingerprint(st)},
    }
    if split == "test":
        coords = [value for row in standard for axis in row[3:] for value in axis]
        stats.update(points_per_pair=8, correspondences=len(standard) * 8,
                     coordinate_min=min(coords), coordinate_max=max(coords))
    return stats, photos, sketches


def decode_image(root, path):
    with Image.open(root / path) as image:
        image.load()
        if image.size != (256, 256):
            raise ValueError(f"{path}: expected 256 × 256, got {image.size}")
        return image.mode


def decode_images(root, images):
    modes = Counter()
    paths = sorted(images)
    batch_size = 2000
    decode = partial(decode_image, root)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            end = start + batch_size
            modes.update(pool.map(decode, paths[start:end]))
            if end % 10000 == 0:
                print(f"Decoded {min(end, len(paths)):,}/{len(paths):,} images", flush=True)
    return dict(sorted(modes.items()))


def check_weights(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    expected_shapes = {"patch_embed.proj.weight": (384, 3, 14, 14), "cls_token": (1, 1, 384)}
    for name, expected in expected_shapes.items():
        if tuple(weights[name].shape) != expected:
            raise ValueError(f"{path}: {name} does not match ViT-S/14")
    blocks = {name.split(".")[1] for name in weights if name.startswith("blocks.")}
    if len(blocks) != 12 or "register_tokens" in weights:
        raise ValueError(f"{path}: expected 12 transformer blocks and no registers")
    return {**fingerprint(path), "model": "dinov2_vits14", "tensors": len(weights),
            "blocks": len(blocks), "patch_size": 14, "embedding_dim": 384}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    train, train_photos, train_sketches = check_split(args.data / "annotations", "train")
    test, test_photos, test_sketches = check_split(args.data / "annotations", "test")
    print(f"Official splits: {train['pairs']:,} training and {test['pairs']:,} test pairs", flush=True)
    images = train_photos | train_sketches | test_photos | test_sketches
    report = {
        "host": socket.gethostname(),
        "dataset": "PSC6K official release with Sketchy rendered_256x256",
        "release_docs_commit": "afc48da1ace25d39ab0bfa7899fdb35f0ed1f478",
        "train": train,
        "test": test,
        "split_overlap": {"photos": len(train_photos & test_photos), "sketches": len(train_sketches & test_sketches)},
        "decoded_images": {"root": str(args.images), "count": len(images), "pixel_size": [256, 256],
                           "modes": decode_images(args.images, images)},
        "weights": check_weights(args.weights),
        "archives": [fingerprint(args.data / name) for name in ("PSC6K.zip", "rendered_256x256.7z")],
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Verified all {len(images):,} referenced images and wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
