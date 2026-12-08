"""Moon-v2 native pairs and the same-modality SSHNet training views."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import random

import albumentations as A
import cv2
import numpy as np
from torch.utils.data import Dataset

from baselines.data import Data
from moonlib.data_version import manifest_sha256
from moonlib.inputs import get


def same_modality(image, cfg, augment):
    """Official generate_homo geometry, with input already in float [0, 1]."""
    margin, size, perturb = (cfg[k] for k in ("margin", "image_size", "perturb"))
    image = np.repeat(image[..., None], 3, axis=-1)
    first = augment(image=image)["image"]
    second = augment(image=image)["image"]
    edge = margin + size - 1
    source = np.float32([[margin, margin], [edge, margin], [margin, edge], [edge, edge]])
    offset = np.float32([[random.randint(-perturb, perturb) for _ in range(2)] for _ in range(4)])
    matrix = cv2.getPerspectiveTransform(source, source + offset)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        # The official generator has this fixed fallback for a singular draw.
        offset = np.float32([[perturb // i, -perturb // i] for i in range(1, 5)])
        inverse = np.linalg.inv(cv2.getPerspectiveTransform(source, source + offset))
    warped = cv2.warpPerspective(first, inverse, (image.shape[1], image.shape[0]))
    crop = slice(margin, margin + size)
    # All three channels are identical. Collate one channel and expand on device.
    return warped[crop, crop, 0].copy(), second[crop, crop, 0].copy(), offset


def read_pair(data, split, config, optical_map, sar_map, pair):
    optical, sar = data.optical(split, pair), data.sar(split, pair)
    size, original = config["image_size"], config["original_size"]
    if optical.shape != (original, original) or sar.shape[:2] != optical.shape:
        raise ValueError(f"{split}/{pair}: unexpected shape {optical.shape}, {sar.shape}")
    images = optical_map(optical), sar_map(sar)
    native = [cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) for image in images]
    if split == "test":
        return native, None
    size += 2 * config["margin"]
    synthetic = [cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR) for image in images]
    return native, synthetic


class MoonPairs(Dataset):
    def __init__(self, root, split, config):
        if A.__version__ != "1.3.1":
            raise RuntimeError(f"SSHNet augmentation requires Albumentations 1.3.1, got {A.__version__}")
        data = Data(root)
        self.pairs = data.pairs(split, labelled_only=split == "test")
        self.config = config
        self.split = split
        count = {"train": 6909, "val": 980, "test": 1605}[split]
        digest = manifest_sha256(self.pairs)
        if len(self.pairs) != count or digest != config[f"{split}_manifest"]:
            raise ValueError(f"{split}: expected {count} pairs, got {len(self.pairs)}, manifest {digest}")
        if split != "test" and any(data.path(split, pair, "Label").exists() for pair in self.pairs):
            raise ValueError(f"{split}: expected unlabelled native pairs")

        size = config["image_size"]
        self.native = np.empty((count, 2, size, size), np.float32)
        large = size + 2 * config["margin"]
        self.synthetic = (np.empty((count, 2, large, large), np.float32) if split != "test" else None)
        load = partial(read_pair, data, split, config, get("optical", config["optical"]),
                       get("sar", config["sar"]))
        with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
            for i, (native, synthetic) in enumerate(pool.map(load, self.pairs)):
                self.native[i] = native
                if synthetic is not None:
                    self.synthetic[i] = synthetic
                if (i + 1) % 1000 == 0 or i + 1 == count:
                    print(f"{split}: prepared {i + 1}/{count} pairs", flush=True)
        self.augment = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=config["brightness"], contrast_limit=0,
                                       brightness_by_max=False, always_apply=True),
            A.Sharpen(alpha=tuple(config["sharpen_alpha"]), lightness=tuple(config["sharpen_lightness"]),
                      always_apply=True),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, item):
        epoch, index = item
        pair, native = self.pairs[index], self.native[index]
        if self.synthetic is None:
            return pair, native

        # A fixed sample seed prevents worker prefetch from changing resumed batches.
        state = random.getstate()
        random.seed((self.config["seed"] * (1 << 32)) + (epoch + 1) * len(self) + index)
        try:
            optical, sar = self.synthetic[index]
            return (pair, native, same_modality(optical, self.config, self.augment),
                    same_modality(sar, self.config, self.augment))
        finally:
            random.setstate(state)


def batches(dataset, config, epoch, skip=0):
    """Epoch order and augmentations are independent of loader start and prefetch."""
    import torch

    seed = config["seed"]
    generator = torch.Generator().manual_seed(seed + epoch + 1)
    indices = (torch.randperm(len(dataset), generator=generator).tolist()
               if dataset.split == "train" else range(len(dataset)))
    size = config["batch_size"]
    samples = [(epoch, index) for index in indices]
    groups = [samples[i:i + size] for i in range(skip * size, len(samples), size)]
    return torch.utils.data.DataLoader(dataset, batch_sampler=groups, generator=generator,
                                       pin_memory=True, num_workers=config["workers"])
