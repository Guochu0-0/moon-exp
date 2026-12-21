"""Measure #335 Test checkpoints and fixed single-pass RoMa examples."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from train import REPO, RUN, exclusive_gpu
from baselines.adapters.romatch import RomatchAdapter
from baselines.data import Data
from moonlib import inputs
from moonlib.data_version import manifest_sha256, required_root, sha256
from validate import GPUContended, real_affine
from workbench import launch, protocol
from workbench.dataset import Dataset
from workbench.evaluate import jsonable

STEPS = (0, 8000, 8001, 11000, 11001, 14000)
ORIGINAL = Path(os.environ.get("E72_ORIGINAL", "/remote-home/xufang/YGC/moon-exp/runs/E72"))
SCRATCH = RUN / "ckpt" / "cmrw-335"
DIRECTIONS = ("opt-opt", "sar-sar", "opt-sar", "sar-opt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(jsonable(value), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def require_gpu():
    if not exclusive_gpu():
        raise GPUContended("Selected GPU gained another compute process")


def images(data, pair, inference):
    return tuple(
        inputs.get(modality, inference["input"][modality])(loader("test", pair)).astype(np.float32)
        for modality, loader in (("optical", data.optical), ("sar", data.sar"))
    )


def spread(left, right, count=4):
    """Starting at the first checkpoint, pick points far apart in the source."""
    valid = ((left >= 0) & (left < 512) & (right >= 0) & (right < 512)).all(axis=1)
    left, right = left[valid], right[valid]
    if len(left) < count:
        return None
    chosen = [0]
    while len(chosen) < count:
        distance = np.linalg.norm(left[:, None] - left[chosen][None], axis=-1).min(axis=1)
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return left[chosen], right[chosen]


def examples(ds, pairs):
    selected = []
    for index, pair in enumerate(pairs):
        roi = pair.split("/")[0]
        if any(item[1].split("/")[0] == roi for item in selected):
            continue
        checkpoints = spread(*ds.checkpoints("test", pair))
        if checkpoints is not None:
            selected.append((index, pair, checkpoints))
        if len(selected) == 2:
            return selected
    raise ValueError("Expected two Test ROIs with at least four in-frame checkpoints")


def prediction(adapter, left, right, source):
    from torch.nn import functional as F

    pil_left, _ = adapter._pil(left)
    pil_right, _ = adapter._pil(right)
    warp, _ = adapter.model.match(pil_left, pil_right, batched=False, device=adapter.device)
    # Symmetric RoMa places A->B in the first half; the last two channels
    # are the normalized target coordinates on that source grid.
    h, w = adapter.model.get_output_resolution()
    expected = (h, 2 * w if adapter.model.symmetric else w, 4)
    if tuple(warp.shape) != expected:
        raise ValueError(f"Expected RoMa warp {expected}, got {warp.shape}")
    mapping = warp[:, :w, 2:].permute(2, 0, 1)[None].float()
    normalized = torch.as_tensor(source / np.array(left.shape[::-1]) * 2 - 1,
                                 device=warp.device, dtype=torch.float32).reshape(1, 1, -1, 2)
    target = F.grid_sample(mapping, normalized, align_corners=False, padding_mode="border")
    target = (target[0, :, 0].T.cpu().numpy() + 1) * np.array(right.shape[::-1]) / 2
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite direct RoMa prediction")
    return pil_left, pil_right, target


def example_readings(adapter, pair, optical, sar, cp, directory):
    if optical.shape != (512, 512) or sar.shape != optical.shape:
        raise ValueError(f"Expected original size for {pair}")
    offsets = np.array([[24, 32], [88, 76]])
    base_points = np.array([[140, 140], [340, 150], [154, 332], [332, 344]])
    rows = []
    for direction, first, second in zip(DIRECTIONS, (optical, sar, optical, sar), (optical, sar, sar, optical)):
        if direction in DIRECTIONS[:2]:
            (x0, y0), (x1, y1) = offsets
            left, right = first[y0:y0 + 400, x0:x0 + 400], second[y1:y1 + 400, x1:x1 + 400]
            source, truth = base_points - offsets[0], base_points - offsets[1]
            if not ((source >= 0) & (source < 400) & (truth >= 0) & (truth < 400)).all():
                raise ValueError("A same-modality query is outside the crop overlap")
        else:
            left, right = first, second
            source, truth = cp if direction == "opt-sar" else cp[::-1]
        require_gpu()
        pil_left, pil_right, target = prediction(adapter, left, right, source)
        stem = f"{pair.replace('/', '-')}-{direction}"
        for side, image in (("source", pil_left), ("target", pil_right)):
            image.save(directory / f"{stem}-{side}.png")
        errors = np.linalg.norm(target - truth, axis=1)
        rows.append(dict(pair=pair, direction=direction, image=stem, width=left.shape[1], height=left.shape[0],
                         source=source.tolist(), truth=truth.tolist(), prediction=target.tolist(),
                         error_px=errors.tolist(), mean_error_px=float(errors.mean())))
    return rows


def measure(checkpoint, cfg, data, ds, pairs, inference, directory):
    torch.empty(1, device="cuda")
    require_gpu()
    torch.set_num_threads(2)
    adapter = RomatchAdapter(REPO / inference["repo"], str(checkpoint), device="cuda", **inference["params"])
    adapter.model.eval()
    example_rows = []
    for _, pair, cp in examples(ds, pairs):
        example_rows.extend(example_readings(adapter, pair, *images(data, pair, inference), cp, directory))
    readings = []
    for index, pair in enumerate(pairs):
        if index % 25 == 0:
            require_gpu()
        optical, sar = images(data, pair, inference)
        affine, fail, count, matches, metrics = real_affine(adapter, None, optical, sar, cfg)
        error = protocol.pair_error(affine, *ds.checkpoints("test", pair))
        readings.append(dict(pair=pair, n_inliers=count, n_matches=len(matches), fail=fail,
                             error_px=error, **metrics))
        if (index + 1) % 100 == 0 or index + 1 == len(pairs):
            print(f"{directory.name} Test {index + 1}/{len(pairs)}", flush=True)

    summary = protocol.summarize(np.array([row["error_px"] for row in readings]))
    for key in ("inlier_rate", "inlier_coverage"):
        summary[key] = float(np.mean([row[key] for row in readings]))
    return dict(pairs=readings, summary=summary, examples=example_rows, adapter=adapter.resolved_params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=STEPS)
    step = parser.parse_args().step
    record = f"cmrw_335_s{step}"
    directory = SCRATCH / str(step)
    directory.mkdir(parents=True, exist_ok=True)
    old = read(RUN / "launch" / "cmrw_test.json")[-1]
    cfg, inference = old["args"], old["config"]
    original = ORIGINAL / "ckpt" / "cmrw"
    checkpoint = original / f"ckpt_{step}.pt"
    if step == 0 and not checkpoint.is_file():
        checkpoint = ORIGINAL.parents[2] / "weights" / inference["weights"]
    root = required_root("v2")
    data, ds = Data(root), Dataset(root)
    pairs = data.pairs("test")
    manifest = manifest_sha256(pairs)
    if len(pairs) != 1605 or pairs != ds.labelled("test") or manifest != old["manifest_sha256"]:
        raise ValueError("Test manifest disagrees with original E72")
    if cfg["run"]["ransac_px"] != protocol.RANSAC_PX:
        raise ValueError("Wrong RANSAC setting")
    digest = sha256(checkpoint)
    if step == 14000 and digest != old["weights_sha256"]:
        raise ValueError("Terminal weights disagree with original E72")
    provenance = dict(step=step, checkpoint=str(checkpoint), weights_sha256=digest, data_version="v2",
                      data=str(root), split="test", manifest_sha256=manifest, ransac_px=protocol.RANSAC_PX)
    launch.begin(RUN, record, [sys.executable, *sys.argv],
                 entry=Path(__file__).resolve().relative_to(REPO).as_posix(),
                 config_file="runs/E72/configs/cmrw.toml", args=cfg, config=inference, **provenance)
    try:
        result = measure(checkpoint, cfg, data, ds, pairs, inference, directory)
        save(directory / "readings.json", dict(**provenance, **result))
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", pairs=len(pairs), complete=True)


if __name__ == "__main__":
    main()
