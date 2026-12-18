"""Score the two preselected terminal E72 checkpoints on the labelled Moon-v2 Test split."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from train import REPO, RUN, cfg_hash, exclusive_gpu
from baselines.adapters.romatch import RomatchAdapter
from baselines.data import Data
from moonlib import inputs
from moonlib.data_version import manifest_sha256, required_root, sha256
from workbench import launch
from workbench.protocol import RANSAC_PX

from dcflow import Translator
from validate import GPUContended, predictions, real_affine


def terminal_config(method, checkpoint):
    run = json.loads((RUN / "launch" / f"{method}.json").read_text(encoding="utf-8"))[-1]
    val = json.loads((RUN / "preds" / method / "val.meta.json").read_text(encoding="utf-8"))
    cfg = run["args"]
    expected = {"data_version": "v2", "step": 14000, "config_sha256": cfg_hash(cfg),
                "weights_sha256": sha256(checkpoint), "ransac_px": RANSAC_PX}
    if (run["status"] != "ok" or not run.get("complete") or run["step"] != 14000 or cfg["run"]["ransac_px"] != RANSAC_PX
            or any(val.get(key) != value for key, value in expected.items())):
        raise ValueError(f"{method}: terminal checkpoint or evaluation settings differ from the saved Val")
    return cfg, expected


@torch.no_grad()
def infer(method, checkpoint, cfg, data, pairs, inference, provenance):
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
    with predictions(RUN, method, provenance, split="test") as output:
        for index, pair in enumerate(pairs):
            if index % 25 == 0 and not exclusive_gpu():
                raise GPUContended("Selected GPU gained another compute process during Test")
            opt = optical_map(data.optical("test", pair)).astype(np.float32)
            sar = sar_map(data.sar("test", pair)).astype(np.float32)
            affine, fail, count, matches, metrics = real_affine(adapter, translate, opt, sar, cfg)
            output.write(pair, affine, fail=fail, matches=matches, n_inliers=count, n_matches=len(matches),
                         inlier_coverage=metrics["inlier_coverage"])
            if (index + 1) % 100 == 0 or index + 1 == len(pairs):
                print(f"{method} Test {index + 1}/{len(pairs)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cmrw", "dcflow"))
    args = parser.parse_args()
    method = args.method
    record = f"{method}_test"
    checkpoint = RUN / "ckpt" / method / "ckpt_14000.pt"
    cfg, provenance = terminal_config(method, checkpoint)
    root = required_root("v2")
    data = Data(root)
    pairs = data.pairs("test")
    if len(pairs) != 1605:
        raise ValueError(f"Expected 1,605 labelled Moon-v2 Test pairs, found {len(pairs)}")
    provenance.update(split="test", manifest_sha256=manifest_sha256(pairs))
    inference = json.loads((REPO / cfg["model"]["config"]).read_text(encoding="utf-8"))
    launch.begin(RUN, record, [sys.executable, *sys.argv], entry=Path(__file__).relative_to(REPO).as_posix(),
                 config_file=f"runs/E72/configs/{method}.toml", args=cfg,
                 config={**inference, "translation": "optical_to_sar_unet" if method == "dcflow" else None},
                 data=str(root), checkpoint=checkpoint.relative_to(REPO).as_posix(), **provenance)
    try:
        infer(method, checkpoint, cfg, data, pairs, inference, provenance)
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", pairs=len(pairs), complete=True)


if __name__ == "__main__":
    main()
