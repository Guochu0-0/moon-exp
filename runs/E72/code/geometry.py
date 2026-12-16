"""Image transforms and normalized pixel-center coordinates for E72."""

import math

import torch
from torch.nn import functional as F


def grid(height, width, reference):
    y = (torch.arange(height, device=reference.device) + 0.5) * (2 / height) - 1
    x = (torch.arange(width, device=reference.device) + 0.5) * (2 / width) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def project(matrix, points):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def inside(points):
    return (points.abs() < 1).all(dim=-1)


def sample(image, coordinates, *, padding="zeros"):
    return F.grid_sample(image.float(), coordinates.float(), mode="bilinear",
                         padding_mode=padding, align_corners=False)


def warp(image, view_to_image):
    xy = grid(*image.shape[-2:], image)
    return sample(image, project(view_to_image, xy)[None])


def resized_crop(rng, image):
    height, width = image.shape[-2:]
    for _ in range(10):
        area = rng.uniform(0.08, 1.0)
        aspect = math.exp(rng.uniform(math.log(0.7), math.log(1.3)))
        crop_h, crop_w = round(height * math.sqrt(area / aspect)), round(width * math.sqrt(area * aspect))
        if 0 < crop_h <= height and 0 < crop_w <= width:
            top = rng.integers(height - crop_h + 1)
            left = rng.integers(width - crop_w + 1)
            return torch.tensor([[crop_w / width, 0, (2 * left + crop_w) / width - 1],
                                 [0, crop_h / height, (2 * top + crop_h) / height - 1],
                                 [0, 0, 1]], device=image.device, dtype=torch.float32)
    return torch.eye(3, device=image.device)


def synthetic_affine(rng, image, settings):
    angle = math.radians(rng.uniform(-settings["rotation_deg"], settings["rotation_deg"]))
    scale = 1 + rng.uniform(-settings["scale"], settings["scale"])
    x, y = rng.uniform(-settings["shift_px"], settings["shift_px"], size=2) / 256
    a, b = scale * math.cos(angle), scale * math.sin(angle)
    return torch.tensor([[a, -b, x], [b, a, y], [0, 0, 1]], device=image.device, dtype=torch.float32)
