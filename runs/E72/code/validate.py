"""Evaluate fixed unlabelled Moon-v2 pairs without accessing Test or labels."""

from contextlib import nullcontext

import cv2
import numpy as np
import torch

import cmrw
import dcflow
from baselines.data import Data
from finetune.models.roma import training_mode
from moonlib import inputs
from moonlib.ransac import fit_affine
from workbench.records import PredWriter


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


@torch.no_grad()
def evaluate(method, run, model, translate, perceptual, root, pairs, cfg, stage, provenance):
    real = stage >= 2
    data = Data(root)
    optical_map = inputs.get("optical", model.input["optical"])
    sar_map = inputs.get("sar", model.input["sar"])
    writer = PredWriter(run, method, "val", provenance=provenance) if provenance else nullcontext()
    sums = {}
    if translate is not None:
        translate.eval()
    try:
        with writer as output, torch.random.fork_rng(devices=[0]):
            for index, pair in enumerate(pairs):
                rng = np.random.default_rng([cfg["run"]["val_seed"], index])
                opt = optical_map(data.optical("val", pair)).astype(np.float32)
                sar = sar_map(data.sar("val", pair)).astype(np.float32)
                a, b = image_tensor(opt, model), image_tensor(sar, model)
                if method == "cmrw":
                    errors = cmrw.validation(model.forward, a, b, rng, cfg["method"])
                else:
                    errors = dcflow.validation(model.forward, translate, perceptual, a, b, rng, cfg["method"])
                if real:
                    torch.manual_seed(cfg["run"]["val_seed"] + index)
                    if translate is not None:
                        # Translate at the original image size, then use the native adapter's preprocessing.
                        source = torch.from_numpy(np.ascontiguousarray(opt))[None, None].cuda()
                        opt = translate(source)[0, 0].cpu().numpy()
                    model.model.eval()
                    left, right, confidence = model.adapter.match(opt, sar)
                    training_mode(model.model, cfg["model"]["bn_mode"])
                    matches = np.column_stack((left, right, confidence))
                    affine, fail, count, real_errors = affine_result(matches, cfg["run"]["ransac_px"])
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
