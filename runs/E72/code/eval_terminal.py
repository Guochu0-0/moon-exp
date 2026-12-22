"""Score the selected E72 checkpoints on the labelled Moon-v2 Test split."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from train import JOINT_METHOD, METHODS, REPO, RUN, cfg_hash, exclusive_gpu, report
from baselines.adapters.romatch import RomatchAdapter
from baselines.data import Data
from moonlib import inputs
from moonlib.data_version import INLIER_SELECTION, manifest_sha256, required_root, sha256
from workbench import launch, validation
from workbench.dataset import Dataset
from workbench.evaluate import evaluate_preds, jsonable, read_predictions
from workbench.protocol import RANSAC_PX
from workbench.records import Run

from dcflow import Translator
from validate import GPUContended, predictions, real_affine


def completed_training(method):
    run = json.loads((RUN / "launch" / f"{method}.json").read_text(encoding="utf-8"))[-1]
    cfg = run["args"]
    if (run["status"] != "ok" or not run.get("end") or not run.get("complete")
            or run["step"] != cfg["run"]["steps"] or cfg["run"]["ransac_px"] != RANSAC_PX):
        raise ValueError(f"{method}: training has not finished with the expected evaluation settings")
    return cfg


def joint_selection(history, steps, val_count):
    trained = [row for row in history if row["step"] > 0]
    if ([(row["step"], row["pairs"]) for row in trained] != [(step, val_count) for step in steps]
            or any(not 0 <= row["inlier_rate"] <= 1 for row in trained)):
        raise ValueError("Expected valid fixed Val readings for all trained checkpoints")
    candidates = [
        {"step": row["step"], "summary": {"n": row["pairs"], "inlier_mean": row["inlier_rate"]},
         "coverage": {"n_pairs": row["pairs"], "n_labelled": 0, "n_pred": row["pairs"], "missing": 0, "unknown": []}}
        for row in trained
    ]
    # Candidates are in ascending step order, so ties choose the earlier weight.
    chosen = max(candidates, key=lambda row: row["summary"]["inlier_mean"])
    return {"data_version": "v2", "metric": INLIER_SELECTION, "step": chosen["step"],
            "val": chosen["summary"], "candidates": candidates}


def matches_val_metadata(method, provenance):
    path = RUN / "preds" / method / "val.meta.json"
    if not path.is_file():
        return False
    val = json.loads(path.read_text(encoding="utf-8"))
    return all(val.get(key) == value for key, value in provenance.items())


@torch.no_grad()
def infer(method, checkpoint, cfg, data, pairs, inference, provenance, *, split="test"):
    torch.empty(1, device="cuda")
    if not exclusive_gpu():
        raise GPUContended("Selected GPU gained another compute process")
    torch.set_num_threads(2)
    adapter = RomatchAdapter(REPO / inference["repo"], str(checkpoint), device="cuda", **inference["params"])
    adapter.model.eval()
    translate = None
    if method == "dcflow":
        translate = Translator(cfg["method"]["width"]).cuda().eval()
        state = torch.load(str(checkpoint), map_location="cpu", mmap=True)
        translate.load_state_dict(state["translator"])
        del state

    optical_map = inputs.get("optical", inference["input"]["optical"])
    sar_map = inputs.get("sar", inference["input"]["sar"])
    with predictions(RUN, method, provenance, split=split) as output:
        for index, pair in enumerate(pairs):
            if index % 25 == 0 and not exclusive_gpu():
                raise GPUContended(f"Selected GPU gained another compute process during {split.title()}")
            opt = optical_map(data.optical(split, pair)).astype(np.float32)
            sar = sar_map(data.sar(split, pair)).astype(np.float32)
            affine, fail, count, matches, metrics = real_affine(adapter, translate, opt, sar, cfg)
            output.write(pair, affine, fail=fail, matches=matches, n_inliers=count, n_matches=len(matches),
                         inlier_coverage=metrics["inlier_coverage"])
            if (index + 1) % 100 == 0 or index + 1 == len(pairs):
                print(f"{method} {split.title()} {index + 1}/{len(pairs)}", flush=True)


def selected_val(method, checkpoint, cfg, data, ds, run, inference, provenance, expected_manifest, expected_rate):
    pairs = data.pairs("val", labelled_only=False)
    manifest = manifest_sha256(pairs)
    if len(pairs) != cfg["run"]["val_count"] or manifest != expected_manifest:
        raise ValueError("Current Val differs from the training Val manifest")
    val_provenance = {**provenance, "split": "val", "manifest_sha256": manifest}
    if not matches_val_metadata(method, val_provenance):
        infer(method, checkpoint, cfg, data, pairs, inference, val_provenance, split="val")
    pred = read_predictions(ds, run, method, "val")
    summary = validation.evaluate_val(pairs, pred)["summary"]
    observed_rate = summary["inlier_mean"]
    if observed_rate is None or not math.isclose(observed_rate, expected_rate):
        raise ValueError(f"Selected checkpoint's Val inlier rate differs: {observed_rate} vs {expected_rate}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    method = args.method
    record = f"{method}_test"
    cfg = completed_training(method)
    control = cfg["run"]
    step, peak = control["steps"], None
    if method == JOINT_METHOD:
        validation_path = RUN / "extra" / "data" / f"{method}-validation.json"
        history = json.loads(validation_path.read_text(encoding="utf-8"))
        interval = control["save_every"]
        steps = range(interval, control["steps"] + 1, interval)
        peak = joint_selection(history["history"], steps, control["val_count"])
        step = peak["step"]
    checkpoint = RUN / "ckpt" / method / f"ckpt_{step}.pt"
    provenance = {"data_version": "v2", "step": step, "config_sha256": cfg_hash(cfg),
                  "weights_sha256": sha256(checkpoint), "ransac_px": RANSAC_PX}
    if peak is None and not matches_val_metadata(method, provenance):
        raise ValueError(f"{method}: terminal checkpoint differs from the saved Val")
    root = required_root("v2")
    data = Data(root)
    pairs = data.pairs("test")
    if len(pairs) != 1605:
        raise ValueError(f"Expected 1,605 labelled Moon-v2 Test pairs, found {len(pairs)}")
    test_provenance = {**provenance, "split": "test", "manifest_sha256": manifest_sha256(pairs)}
    inference = json.loads((REPO / cfg["model"]["config"]).read_text(encoding="utf-8"))
    selection = {"selection_metric": INLIER_SELECTION} if peak is not None else {}
    launch.begin(RUN, record, [sys.executable, *sys.argv], entry=Path(__file__).relative_to(REPO).as_posix(),
                 config_file=f"runs/E72/configs/{method}.toml", args=cfg,
                 config={**inference, "translation": "optical_to_sar_unet" if method == "dcflow" else None},
                 data=str(root), checkpoint=checkpoint.relative_to(REPO).as_posix(), **test_provenance, **selection)
    try:
        if peak is not None:
            ds = Dataset(root)
            run = Run(RUN.name, RUN, {"data_version": "v2"}, [method])
            val_manifest = history["val_manifest_sha256"]
            peak["val"] = selected_val(method, checkpoint, cfg, data, ds, run, inference, provenance,
                                       val_manifest, peak["val"]["inlier_mean"])
        infer(method, checkpoint, cfg, data, pairs, inference, test_provenance)
        if peak is not None:
            pred = read_predictions(ds, run, method, "test")
            peak.update(test=evaluate_preds(ds, "test", pred)["summary"],
                        weights_sha256=provenance["weights_sha256"], val_manifest_sha256=val_manifest)
            report(RUN / "sweep" / method / "peak.json", jsonable(peak))
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", pairs=len(pairs), complete=True)


if __name__ == "__main__":
    main()
