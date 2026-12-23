"""Synthetic validation and shared real-pair Moon-v2 inference."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

import cmrw
import dcflow
from baselines.data import Data
from baselines.match import seed_all
from finetune.models.roma import training_mode
from moonlib import inputs
from moonlib.ransac import fit_affine
from workbench.records import PredWriter


class GPUContended(RuntimeError):
    pass


def coverage(points):
    if len(points) < 3:
        return 0.0
    return min(1.0, cv2.contourArea(cv2.convexHull(np.ascontiguousarray(points, np.float32))) / 512 ** 2)


def affine_result(matches, ransac_px):
    if matches.ndim != 2 or matches.shape[1] != 5 or not np.isfinite(matches).all():
        raise ValueError("RoMa returned invalid matches")
    affine, inliers, fail = fit_affine(matches, ransac_px)
    count = 0 if inliers is None else int(inliers.sum())
    spatial = 0.0 if inliers is None else (
        coverage(matches[inliers, :2]) + coverage(matches[inliers, 2:4])) / 2
    metrics = {"inlier_rate": count / max(len(matches), 1), "inlier_coverage": spatial,
               "affine_success": float(affine is not None)}
    return affine, fail, count, metrics


def image_tensor(image, model):
    return torch.from_numpy(np.ascontiguousarray(model.resize(image), np.float32))[None, None].cuda()


@contextmanager
def predictions(run, method, provenance, *, split="val"):
    if provenance is None:
        yield None
        return
    with TemporaryDirectory(dir=run / "ckpt") as temporary:
        with PredWriter(temporary, method, split, provenance=provenance) as writer:
            yield writer
        source = Path(temporary) / "preds" / method
        destination = run / "preds" / method
        destination.mkdir(parents=True, exist_ok=True)
        for name in (f"{split}.jsonl", f"{split}_matches.npz", f"{split}.meta.json"):
            (source / name).replace(destination / name)


def real_affine(adapter, translate, optical, sar, cfg):
    seed_all(cfg["run"]["match_seed"])
    if translate is not None:
        # Translate at the original image size before native RoMa preprocessing.
        source = torch.from_numpy(np.ascontiguousarray(optical))[None, None].cuda()
        optical = translate(source)[0, 0].cpu().numpy()
    left, right, confidence = adapter.match(optical, sar)
    matches = np.column_stack((left, right, confidence))
    affine, fail, count, errors = affine_result(matches, cfg["run"]["ransac_px"])
    return affine, fail, count, matches, errors


@torch.no_grad()
def evaluate(method, run, model, translate, perceptual, root, pairs, cfg, stage, provenance, exclusive_gpu, *,
             objective=None):
    real = stage >= 2
    data = Data(root)
    optical_map = inputs.get("optical", model.input["optical"])
    sar_map = inputs.get("sar", model.input["sar"])
    sums = {}
    if translate is not None:
        translate.eval()
    try:
        with predictions(run, method, provenance) as output, torch.random.fork_rng(devices=[0]):
            for index, pair in enumerate(pairs):
                if index % 25 == 0 and not exclusive_gpu():
                    raise GPUContended("GPU gained another compute process during validation")
                rng = np.random.default_rng([cfg["run"]["val_seed"], index])
                opt = optical_map(data.optical("val", pair)).astype(np.float32)
                sar = sar_map(data.sar("val", pair)).astype(np.float32)
                a, b = image_tensor(opt, model), image_tensor(sar, model)
                if (objective or method) == "cmrw":
                    errors = cmrw.validation(model.forward, a, b, rng, cfg["method"])
                else:
                    errors = dcflow.validation(model.forward, translate, perceptual, a, b, rng, cfg["method"])
                if real:
                    model.model.eval()
                    affine, fail, count, matches, real_errors = real_affine(model.adapter, translate, opt, sar, cfg)
                    training_mode(model.model, cfg["model"]["bn_mode"])
                    errors.update(real_errors)
                    if output is not None:
                        output.write(pair, affine, fail=fail, matches=matches, n_inliers=count,
                                     n_matches=len(matches), inlier_coverage=errors["inlier_coverage"])
                if not all(np.isfinite(value) for value in errors.values()):
                    raise FloatingPointError(f"Non-finite Val metric for {pair}")
                for key, value in errors.items():
                    sums[key] = sums.get(key, 0.0) + value
                if (index + 1) % 100 == 0:
                    print(f"Val {index + 1}/{len(pairs)}", flush=True)
    finally:
        training_mode(model.model, cfg["model"]["bn_mode"])
        if translate is not None:
            translate.train()
    return {key: value / len(pairs) for key, value in sums.items()}
