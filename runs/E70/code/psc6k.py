"""Official PSC6K splits, crop geometry and two-direction PCK."""

import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset


IMAGE_SIZE = 256
INPUT_SIZE = 224
GRID_SIZE = 16
THRESHOLDS = (12.8, 25.6)


def grid_xy(size):
    axis = torch.arange(size, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x, y), dim=-1)


def random_crop(rng):
    for _ in range(10):
        area = rng.uniform(0.08, 1.0) * IMAGE_SIZE**2
        ratio = math.exp(rng.uniform(math.log(0.7), math.log(1.3)))
        width, height = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
        if 0 < width <= IMAGE_SIZE and 0 < height <= IMAGE_SIZE:
            return (rng.randrange(IMAGE_SIZE - width + 1), rng.randrange(IMAGE_SIZE - height + 1),
                    width, height)
    return 0, 0, IMAGE_SIZE, IMAGE_SIZE


def warped_labels(start, end):
    """Return flat nearest-token labels and a mask for points inside the end crop."""
    xy = (grid_xy(GRID_SIZE) + 0.5) / GRID_SIZE
    start = torch.as_tensor(start, dtype=torch.float32)
    end = torch.as_tensor(end, dtype=torch.float32)
    normalized = (start[:2] + xy * start[2:] - end[:2]) / end[2:]
    valid = ((normalized >= 0) & (normalized < 1)).all(dim=-1)
    index = (normalized * GRID_SIZE - 0.5).round().long().clamp(0, GRID_SIZE - 1)
    return (index[..., 1] * GRID_SIZE + index[..., 0]).flatten(), valid.flatten()


def read_image(path, flip):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected a 256x256 PSC6K image: {path}")
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else image


def view(image, crop):
    x, y, width, height = crop
    pixels = image.crop((x, y, x + width, y + height)).resize(
        (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(pixels)).permute(2, 0, 1)


class TrainingPairs(Dataset):
    def __init__(self, root, seed, start_sample, end_sample):
        self.images = Path(root) / "sketchy"
        with (Path(root) / "annotations/train_pairs_ps.csv").open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            self.pairs = [(row["photo"], row["sketch"], int(row["flip"])) for row in rows]
        if len(self.pairs) != 130128 or {flip for _, _, flip in self.pairs} != {0, 1}:
            raise ValueError("Unexpected official PSC6K train split")
        self.seed, self.start_sample, self.end_sample = seed, start_sample, end_sample

    def __len__(self):
        return self.end_sample - self.start_sample

    def __getitem__(self, index):
        # Sampling and augmentations depend on the global sample index, independent of worker count.
        rng = random.Random(self.seed + self.start_sample + index)
        photo_path, sketch_path, flip = self.pairs[rng.randrange(len(self.pairs))]
        photo = read_image(self.images / photo_path, flip)
        sketch = read_image(self.images / sketch_path, flip)
        for _ in range(20):
            forward, backward = random_crop(rng), random_crop(rng)
            intra_photo, intra_sketch = random_crop(rng), random_crop(rng)
            labels, valid = warped_labels(forward, backward)
            if valid.any():
                break
        else:
            raise ValueError("No overlapping forward and backward crops in 20 draws")
        images = torch.stack((view(photo, forward), view(sketch, forward), view(photo, backward),
                              view(sketch, backward), view(photo, intra_photo), view(sketch, intra_sketch)))
        return images, labels, valid


def keypoints(row, suffix):
    points = [[float(x) for x in row[f"{axis}{suffix}"].split(";")] for axis in ("X", "Y")]
    result = torch.tensor(points, dtype=torch.float32).T.contiguous()
    if result.shape != (8, 2) or not ((result >= 0) & (result <= IMAGE_SIZE - 1)).all():
        raise ValueError(f"Invalid PSC6K test keypoints for {row['photo']} and {row['sketch']}")
    return result


class TestPairs(Dataset):
    def __init__(self, root, limit=None):
        self.images = Path(root) / "sketchy"
        with (Path(root) / "annotations/test_pairs_ps.csv").open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        if len(self.rows) != 6250:
            raise ValueError("Unexpected official PSC6K test split")
        if limit is not None:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        full = 0, 0, IMAGE_SIZE, IMAGE_SIZE
        photo, sketch = [view(read_image(self.images / row[key], False), full) for key in ("photo", "sketch")]
        return torch.stack((photo, sketch)), keypoints(row, "A"), keypoints(row, "B")


def distances(normalized_xy, source, target):
    """PSC6K eval.compute_distances semantics for a normalized absolute xy grid."""
    dense = F.interpolate(normalized_xy.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=True)
    dense = (dense + 1) * (IMAGE_SIZE - 1) / 2
    x, y = source.round().long().unbind(-1)
    prediction = dense.permute(0, 2, 3, 1)[torch.arange(len(dense), device=dense.device)[:, None], y, x]
    return (prediction - target).norm(dim=-1)
