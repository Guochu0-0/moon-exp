"""Unlabelled Val diagnostics and terminal homography predictions."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import batches, MoonPairs
from geometry import corner_displacement, corners_to_homography, matrix_failure, original_homography
from model import native_images, same_prediction
from moonlib.data_version import CURRENT, sha256
from workbench import protocol
from workbench.dataset import Dataset
from workbench.records import PredWriter


def native_matrices(model, native, cfg):
    optical, sar = native_images(native)
    translated = model.modal_trans(optical)
    shifts = model.homo_estimator(translated, sar, iters=cfg["iters"])[-1]
    return corners_to_homography(shifts, cfg["image_size"]).cpu().numpy()


def predictions(model, native, cfg):
    try:
        matrices = native_matrices(model, native, cfg)
    except torch.linalg.LinAlgError:
        matrices = []
        for item in native:
            try:
                matrices.append(native_matrices(model, item[None], cfg)[0])
            except torch.linalg.LinAlgError:
                matrices.append(None)
    for matrix in matrices:
        if matrix is None:
            yield None, "singular_ihn_solve"
        else:
            matrix = original_homography(matrix, cfg["image_size"], cfg["original_size"])
            fail = matrix_failure(matrix)
            yield None if fail == "non_finite_homography" else matrix, fail


def atomic_save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def same_errors(model, batch, cfg, *, optical):
    try:
        predicted, truth = same_prediction(model, batch, cfg["iters"], optical=optical)
        return (predicted[-1] - truth).norm(dim=-1).mean(dim=-1).tolist()
    except torch.linalg.LinAlgError:
        errors = []
        for index in range(len(batch[0])):
            try:
                sample = [value[index:index + 1] for value in batch]
                predicted, truth = same_prediction(model, sample, cfg["iters"], optical=optical)
                errors.append(float((predicted[-1] - truth).norm(dim=-1).mean()))
            except torch.linalg.LinAlgError:
                errors.append(math.inf)
        return errors


@torch.inference_mode()
def validate(model, dataset, cfg, step, run, scalar_writer):
    model.eval()
    rows = []
    try:
        for pairs, native, optical, sar in batches(dataset, cfg, epoch=-1):
            opt_errors = same_errors(model, optical, cfg, optical=True)
            sar_errors = same_errors(model, sar, cfg, optical=False)
            for pair, (matrix, fail), opt_error, sar_error in zip(
                pairs, predictions(model, native, cfg), opt_errors, sar_errors
            ):
                displacement = None if fail else corner_displacement(matrix, cfg["original_size"])
                rows.append({
                    "pair": pair,
                    "optical_ace_px": opt_error if math.isfinite(opt_error) else None,
                    "sar_ace_px": sar_error if math.isfinite(sar_error) else None,
                    "native_corner_displacement_px": displacement,
                    "native_fail": fail or ("invalid_corner_projection" if displacement is None else None),
                })
    finally:
        model.train()
    valid = sum(row["native_fail"] is None for row in rows)
    scalars = {"val/native_valid_fraction": valid / len(rows)}
    for key in ("optical_ace_px", "sar_ace_px", "native_corner_displacement_px"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            scalars[f"val/{key}"] = float(np.mean(values))
        scalars[f"val/{key}_count"] = len(values)
    for key, value in scalars.items():
        scalar_writer.add(key, value, step)
    atomic_save_json(run / "extra" / f"val_{step:06}.json", {
        "step": step, "updates": step + 1, "pairs": rows, "summary": scalars,
        "manifest_sha256": cfg["val_manifest"],
    })
    print(f"Val index={step} geometry={valid}/{len(rows)} {scalars}", flush=True)


@torch.inference_mode()
def evaluate_test(model, cfg, root, run, configuration, terminal_weights, checkpoint):
    model.eval()
    data = MoonPairs(root, "test", cfg)
    labels = Dataset(root)
    if data.pairs != labels.labelled("test"):
        raise ValueError("Test manifest does not match workbench checkpoints")
    provenance = {
        "data_version": CURRENT,
        "step": cfg["num_steps"],
        "updates": cfg["num_steps"] + 1,
        "weights_sha256": sha256(terminal_weights),
        "training_checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(configuration),
        "manifest_sha256": cfg["test_manifest"],
        "geometry_model": "homography",
    }
    rows = []
    for pairs, native in batches(data, cfg, epoch=-1):
        for pair, (matrix, fail) in zip(pairs, predictions(model, native, cfg)):
            error = protocol.pair_error(None if fail else matrix, *labels.checkpoints("test", pair))
            if not math.isfinite(error):
                fail = fail or "invalid_checkpoint_projection"
            rows.append((pair, matrix, fail, error if math.isfinite(error) else None))
    if [row[0] for row in rows] != data.pairs:
        raise ValueError("Test predictions do not cover the exact labelled manifest")
    with PredWriter(run, "main", "test", provenance=provenance) as writer:
        for pair, matrix, fail, error in rows:
            writer.write(pair, None, H=matrix, fail=fail, checkpoint_error_px=error)
    print(f"Recorded {len(data)} Test predictions in {Path(run).name}", flush=True)
