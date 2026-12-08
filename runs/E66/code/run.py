"""在 Moon-v2 上调用官方 AltO 交替优化，并记录末步权重的原生单应。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
UPSTREAM = REPO / "third_party" / "AltO"
CONFIG = RUN / "configs" / "main.toml"
CKPT = RUN / "ckpt" / "main"
METHOD = "main"

sys.path[:0] = [str(REPO), str(UPSTREAM)]

import cv2
import kornia
import numpy as np
import torch
import torchvision

from baselines.data import Data
from geometry import ORIGINAL_SIZE, corner_displacement, invalid_matrix, original_homography, verify_coordinates
from moonlib.data_version import CURRENT, manifest_sha256, root_for, sha256
from moonlib.inputs import get
from precision import install_warp_retry, verify_warp_retry
from workbench import launch, protocol
from workbench.dataset import Dataset
from workbench.records import PredWriter, tomllib
from workbench.tbwriter import ScalarWriter


class MoonPairs(torch.utils.data.Dataset):
    def __init__(self, root, split, cfg):
        data = Data(root)
        self.pairs = data.pairs(split, labelled_only=split == "test")
        count = {"train": 6909, "val": 980, "test": 1605}[split]
        digest = manifest_sha256(self.pairs)
        if len(self.pairs) != count or digest != cfg[f"{split}_manifest"]:
            raise ValueError(f"{split}: expected {count} pairs, got {len(self.pairs)}, manifest {digest}")
        if split != "test" and any(data.path(split, pair, "Label").exists() for pair in self.pairs):
            raise ValueError(f"{split}: expected unlabelled native pairs")

        # Decode each original patch once per process, keeping only the mapped 128 px images.
        shape = len(self.pairs), 2, cfg["image_size"], cfg["image_size"]
        self.images = np.empty(shape, dtype=np.float32)
        load = partial(load_pair, data, split, cfg["image_size"], get("optical", cfg["optical"]),
                       get("sar", cfg["sar"]))
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            for i, images in enumerate(pool.map(load, self.pairs)):
                self.images[i] = images
                if (i + 1) % 1000 == 0 or i + 1 == len(self.pairs):
                    print(f"{split}: prepared {i + 1}/{len(self.pairs)} pairs", flush=True)

    def get_data_shape(self):
        return 3, *self.images.shape[-2:]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i], torch.from_numpy(self.images[i])


def load_pair(data, split, size, optical_map, sar_map, pair):
    optical, sar = data.optical(split, pair), data.sar(split, pair)
    if optical.shape != (ORIGINAL_SIZE, ORIGINAL_SIZE) or sar.shape[:2] != optical.shape:
        raise ValueError(f"{split}/{pair}: unexpected shape {optical.shape}, {sar.shape}")
    return tuple(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                 for image in (optical_map(optical), sar_map(sar)))


def as_batch(images, keys):
    # The official inverse warp expects optical as fixed and SAR as moving.
    inputs = images.to("cuda", non_blocking=True)
    optical = inputs[:, :1].expand(-1, 3, -1, -1).contiguous()
    sar = inputs[:, 1:].expand(-1, 3, -1, -1).contiguous()
    return {keys.IMAGE_PATCH_FIXED: optical, keys.IMAGE_PATCH_MOVING: sar, keys.H_PATCH: None}


def loader(dataset, cfg, *, shuffle=False):
    return torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=shuffle, pin_memory=True)


def save_checkpoint(path, trainer, epoch, cfg):
    state = {"epoch": epoch, "config": cfg, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
    state.update({name: getattr(trainer, name).state_dict()
                  for name in ("_net_r", "_net_f", "_opt_r", "_opt_f", "_lr_r", "_lr_f")})
    staged = path.with_suffix(".tmp")
    torch.save(state, staged)
    staged.replace(path)


def train(trainer, keys, cfg, root, deadline, checkpoint, state):
    data = MoonPairs(root, "train", cfg)
    trainer._dataset_train = data
    trainer._epoch_cnt = cfg["epochs"]
    trainer._train_data_feeder = loader(data, cfg, shuffle=True)
    trainer._set_models({})
    trainer._set_opts_lrs({
        "optimizer": cfg["optimizer"],
        "l2_regular": cfg["weight_decay"],
        "lr": {"init_lr": cfg["max_lr"], "lr_policy": "one_cycle"},
    })
    first_epoch = 0
    if state is not None:
        first_epoch = state["epoch"]
        for name in ("_net_r", "_net_f", "_opt_r", "_opt_f", "_lr_r", "_lr_f"):
            getattr(trainer, name).load_state_dict(state[name])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    steps = len(trainer._train_data_feeder)
    print(f"training: starting at epoch {first_epoch}, {steps} batches/epoch", flush=True)
    with ScalarWriter(RUN / "tb" / METHOD / "scalars") as writer:
        for epoch in range(first_epoch, cfg["epochs"]):
            started = time.monotonic()
            for i, (pairs, images) in enumerate(trainer._train_data_feeder, 1):
                step = epoch * steps + i
                try:
                    losses, _ = trainer._train_batch(as_batch(images, keys))
                except torch.linalg.LinAlgError:
                    print(f"AltO solve failed at step {step}: {list(pairs)}", flush=True)
                    raise
                if not all(math.isfinite(float(loss)) for loss in losses):
                    raise FloatingPointError(f"Nonfinite official AltO loss at step {step}: {losses}")
                if i == 1 or i % 50 == 0 or i == steps:
                    writer.add("loss/geometry", losses[0], step)
                    writer.add("loss/modality", losses[1], step)
                    writer.add("lr/geometry", trainer._opt_r.param_groups[0]["lr"], step)
                    print(f"epoch {epoch+1}/{cfg['epochs']} batch {i}/{steps} "
                          f"geometry={losses[0]:.5g} modality={losses[1]:.5g}", flush=True)
            save_checkpoint(checkpoint, trainer, epoch + 1, cfg)
            elapsed = time.monotonic() - started
            print(f"checkpoint epoch={epoch+1} step={step} epoch_seconds={elapsed:.1f}", flush=True)
            if time.monotonic() + elapsed >= deadline:
                return epoch + 1, steps
    return cfg["epochs"], steps


@torch.inference_mode()
def predictions(model, dataset, cfg, keys):
    model.eval()
    for pairs, images in loader(dataset, cfg):
        batch = as_batch(images, keys)
        moving, fixed = batch[keys.IMAGE_PATCH_MOVING], batch[keys.IMAGE_PATCH_FIXED]
        try:
            _, matrices = model(moving, fixed)
            matrices = matrices.cpu().numpy()
        except torch.linalg.LinAlgError:
            # A singular solve in one IHN item raises for the whole batch. Isolate the item.
            matrices = []
            for sar, optical in zip(moving, fixed):
                try:
                    _, matrix = model(sar[None], optical[None])
                    matrices.append(matrix[0].cpu().numpy())
                except torch.linalg.LinAlgError:
                    matrices.append(None)
        for pair, matrix in zip(pairs, matrices):
            if matrix is None:
                yield pair, None, "singular_ihn_solve"
            else:
                matrix = original_homography(matrix, cfg["image_size"])
                fail = invalid_matrix(matrix)
                yield pair, None if fail == "non_finite" else matrix, fail


def evaluate(trainer, keys, cfg, root, checkpoint, update):
    terminal_weights = CKPT / "terminal_ihn.pt"
    staged = terminal_weights.with_suffix(".tmp")
    torch.save(trainer._net_r.state_dict(), staged)
    staged.replace(terminal_weights)
    digest = sha256(terminal_weights)

    val = MoonPairs(root, "val", cfg)
    diagnostics = []
    for pair, matrix, fail in predictions(trainer._net_r, val, cfg, keys):
        displacement = None if fail else corner_displacement(matrix)
        diagnostics.append({"pair": pair, "corner_displacement_px": displacement,
                            "fail": fail or ("invalid_corner_projection" if displacement is None else None)})
    out = RUN / "extra" / "val.json"
    out.parent.mkdir(exist_ok=True)
    payload = {"pairs": diagnostics, "manifest_sha256": cfg["val_manifest"], "step": update,
               "weights_sha256": digest}
    out.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    del val

    test = MoonPairs(root, "test", cfg)
    labels = Dataset(root)
    if test.pairs != labels.labelled("test"):
        raise ValueError("Test manifest does not match workbench checkpoints")
    provenance = {"data_version": CURRENT, "step": update, "weights_sha256": digest,
                  "config_sha256": sha256(CONFIG), "manifest_sha256": cfg["test_manifest"],
                  "geometry_model": "homography", "training_checkpoint_sha256": sha256(checkpoint)}
    rows = []
    for pair, matrix, fail in predictions(trainer._net_r, test, cfg, keys):
        error = protocol.pair_error(None if fail else matrix, *labels.checkpoints("test", pair))
        if not math.isfinite(error):
            fail = fail or "invalid_checkpoint_projection"
        rows.append((pair, matrix, fail, error if math.isfinite(error) else None))
    with PredWriter(RUN, METHOD, "test", provenance=provenance) as writer:
        for pair, matrix, fail, error in rows:
            writer.write(pair, None, H=matrix, fail=fail, checkpoint_error_px=error)
    print(f"recorded {len(diagnostics)} Val diagnoses and {len(rows)} Test predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-hours", type=float, default=3.7)
    parser.add_argument("--verify", action="store_true", help="run only the coordinate checks on CPU")
    args = parser.parse_args()
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "--show-toplevel", "HEAD"],
                                     text=True).splitlines()
    if len(commit) != 2 or Path(commit[0]).resolve() != UPSTREAM or commit[1] != cfg["upstream_commit"]:
        raise RuntimeError(f"Initialize AltO submodule at {cfg['upstream_commit']}")
    from common.utils import GeneralUtils, GeometryUtils
    from image_matching.controller.alto import AltoIhn
    from image_matching.definitions import DataKey

    verify_coordinates(GeometryUtils, torch)
    print("Verified official warp direction, resize coordinates and affine scoring", flush=True)
    if args.verify:
        verify_warp_retry(GeometryUtils)
        return

    install_warp_retry(GeometryUtils)
    root = root_for(CURRENT, default=REPO.parent.parent / "dataset" / "Moon-v2")
    deadline = time.monotonic() + args.segment_hours * 3600
    CKPT.mkdir(parents=True, exist_ok=True)
    checkpoint = CKPT / "training.pt"
    launch.begin(RUN, METHOD, [sys.executable, *sys.argv], entry=str(Path(__file__).relative_to(REPO)),
                 config_file=str(CONFIG.relative_to(REPO)), args={**cfg, **vars(args), "data_root": str(root)},
                 config={"data_version": CURRENT, "geometry_model": "homography",
                         "image_size": cfg["image_size"], "optical": cfg["optical"], "sar": cfg["sar"]},
                 warp_retry="float64 on a float32 inversion error, with the same four-corner geometry",
                 versions={"torch": torch.__version__, "torchvision": torchvision.__version__,
                           "kornia": kornia.__version__, "opencv": cv2.__version__})
    result = "fail"
    details = {}
    try:
        torch.set_num_threads(cfg["workers"])
        cv2.setNumThreads(1)
        GeneralUtils.set_seed(cfg["seed"])
        trainer = AltoIhn()
        trainer._device_setup(0)
        if not torch.cuda.is_available():
            raise RuntimeError("AltO training requires CUDA")
        details["gpu_model"] = torch.cuda.get_device_name()
        state = torch.load(checkpoint, map_location="cpu") if checkpoint.is_file() else None
        start_epoch = state["epoch"] if state is not None else 0
        if state is not None and (state["config"] != cfg or not 1 <= start_epoch <= cfg["epochs"]):
            raise ValueError("Checkpoint and run configuration differ")
        if start_epoch < cfg["epochs"]:
            epoch, steps = train(trainer, DataKey, cfg, root, deadline, checkpoint, state)
        else:
            trainer._net_r = trainer._set_model_r(3, cfg["image_size"], cfg["image_size"])
            trainer._net_r.load_state_dict(state["_net_r"])
            epoch, steps = start_epoch, math.ceil(6909 / cfg["batch_size"])
        details.update(epoch=epoch, step=epoch * steps)
        if epoch == cfg["epochs"]:
            evaluate(trainer, DataKey, cfg, root, checkpoint, epoch * steps)
        details["terminal"] = epoch == cfg["epochs"]
        result = "ok"
    finally:
        launch.end(RUN, METHOD, result, **details)


if __name__ == "__main__":
    main()
