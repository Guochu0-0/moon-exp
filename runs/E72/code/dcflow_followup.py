"""Measure the original seed-0 DCFlow checkpoints on the E72 Test manifest."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cmrw_followup import ORIGINAL, read, require_gpu, save
from baselines.adapters.romatch import RomatchAdapter
from baselines.data import Data
from dcflow import Translator
from moonlib.data_version import manifest_sha256, required_root, sha256
from train import REPO, RUN
from validate import real_affine
from workbench import launch, protocol
from workbench.dataset import Dataset

STEPS = (0, 8000, 10000, 10001, 14000)
STATES = ("anymatch", *map(str, STEPS))
NAME = "dcflow-followup"
SCRATCH = RUN / "ckpt" / NAME
DEST = RUN / "extra" / NAME
WEIGHTS = ORIGINAL.parents[2] / "weights"
BASELINE = REPO / "runs" / "E58" / "preds" / "anymatch_roma__minmax"
TERMINAL = RUN / "preds" / "dcflow"


def context():
    old = read(RUN / "launch" / "dcflow_test.json")[-1]
    cfg, inference = old["args"], old["config"]
    root = required_root("v2")
    data, ds = Data(root), Dataset(root)
    pairs = [json.loads(line)["pair"] for line in (TERMINAL / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = manifest_sha256(pairs)
    if len(pairs) != 1605 or len(set(pairs)) != len(pairs) or manifest != old["manifest_sha256"]:
        raise ValueError("Test manifest disagrees with original E72")
    if cfg["run"]["seed"] != 0 or cfg["run"]["ransac_px"] != protocol.RANSAC_PX:
        raise ValueError("Wrong seed or RANSAC setting")
    return old, cfg, inference, root, data, ds, pairs, manifest


def weights_path(state, inference):
    if state == "anymatch":
        return WEIGHTS / inference["weights"]
    return ORIGINAL / "ckpt" / "dcflow" / f"ckpt_{state}.pt"


def translator(checkpoint, cfg, *, training=False):
    translate = Translator(cfg["method"]["width"]).cuda().train(training)
    saved = torch.load(str(checkpoint), map_location="cpu", mmap=True)
    translate.load_state_dict(saved["translator"], strict=True)
    return translate


def begin(record, cfg, inference, **fields):
    launch.begin(RUN, record, [sys.executable, *sys.argv],
                 entry=Path(sys.argv[0]).resolve().relative_to(REPO).as_posix(),
                 config_file="runs/E72/configs/dcflow.toml", args=cfg, config=inference, **fields)


def score(pair, affine, fail, count, number, spatial, checkpoints):
    return dict(pair=pair, affine=affine, fail=fail, n_inliers=count, n_matches=number,
                inlier_rate=count / max(number, 1), inlier_coverage=spatial,
                error_px=protocol.pair_error(affine, *checkpoints))


def summarize(rows):
    result = protocol.summarize(np.array([np.inf if row["error_px"] is None else row["error_px"] for row in rows]))
    result["inlier_rate"] = float(np.mean([row["inlier_rate"] for row in rows]))
    coverages = [row["inlier_coverage"] for row in rows]
    result["inlier_coverage"] = None if any(x is None for x in coverages) else float(np.mean(coverages))
    return result


@torch.no_grad()
def measure(state, checkpoint, cfg, inference, data, ds, pairs):
    from cmrw_followup import images

    torch.empty(1, device="cuda")
    require_gpu()
    torch.set_num_threads(2)
    adapter = RomatchAdapter(REPO / inference["repo"], str(checkpoint), device="cuda", **inference["params"])
    translate = translator(checkpoint, cfg)
    rows = []
    for i, pair in enumerate(pairs, 1):
        if i % 25 == 1:
            require_gpu()
        optical, sar = images(data, pair, inference)
        affine, fail, count, matches, metrics = real_affine(adapter, translate, optical, sar, cfg)
        # Predictions on disk in E72 use this precision before scoring.
        affine = None if affine is None else [[round(float(v), 6) for v in line] for line in affine]
        rows.append(score(pair, affine, fail, count, len(matches), metrics["inlier_coverage"],
                          ds.checkpoints("test", pair)))
        if i % 100 == 0 or i == len(pairs):
            print(f"{state} Test {i}/{len(pairs)}", flush=True)
    return dict(summary=summarize(rows), pairs=rows, adapter=adapter.resolved_params)


def archived(directory, pairs, ds, manifest):
    from workbench.records import prediction_sha256

    meta = read(directory / "test.meta.json")
    source = directory / "test.jsonl"
    digest = prediction_sha256(source)
    if digest != meta["prediction_sha256"] or manifest != meta["manifest_sha256"]:
        raise ValueError(f"Invalid archived predictions: {source}")
    entries = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if [p["pair"] for p in entries] != pairs:
        raise ValueError(f"Wrong archived pair order: {source}")
    rows = [score(p["pair"], p.get("A"), p.get("fail"), p["n_inliers"], p["n_matches"],
                  p.get("inlier_coverage"), ds.checkpoints("test", p["pair"])) for p in entries]
    return dict(source=source.relative_to(REPO).as_posix(), prediction_sha256=digest,
                summary=summarize(rows), pairs=rows)


def baseline(pairs, ds, manifest, inference, digest):
    compare = RUN / "extra" / "cmrw-335" / "test-readings.csv"
    prior = read(RUN / "launch" / "cmrw_335_s0.json")[-1]
    if (prior["status"] != "ok" or prior["manifest_sha256"] != manifest or prior["step"] != 0 or
            prior["ransac_px"] != protocol.RANSAC_PX or prior["args"]["run"]["match_seed"] != 0 or
            any(prior["config"][key] != inference[key] for key in ("repo", "weights", "params", "input"))):
        raise ValueError("CMRW step-0 coverage was not measured under the E72 baseline protocol")
    archive = archived(BASELINE, pairs, ds, manifest)
    with compare.open(encoding="utf-8", newline="") as stream:
        direct = [row for row in csv.DictReader(stream) if row["step"] == "0"]
    if [row["pair"] for row in direct] != pairs:
        raise ValueError("CMRW step-0 coverage uses a different Test manifest")
    max_delta = 0.0
    for row, check in zip(archive["pairs"], direct):
        delta = abs(row["error_px"] - float(check["error_px"]))
        if (any(row[key] != int(check[key]) for key in ("n_inliers", "n_matches")) or
                row["fail"] != (check["fail"] or None) or delta > 0.001):
            raise ValueError(f"Archived baseline and CMRW step 0 differ at {row['pair']}")
        max_delta = max(max_delta, delta)
        row["inlier_coverage"] = float(check["inlier_coverage"])
    return {**archive, "summary": summarize(archive["pairs"]),
            "coverage_source": compare.relative_to(REPO).as_posix(), "coverage_source_step": 0,
            "coverage_source_weights_sha256": prior["weights_sha256"], "published_weights_sha256": digest,
            "coverage_max_abs_error_delta_px": max_delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=STATES)
    state = parser.parse_args().state
    old, cfg, inference, root, data, ds, pairs, manifest = context()
    checkpoint = weights_path(state, inference)
    digest = sha256(checkpoint)
    original_val = read(RUN / "extra" / "data" / "dcflow-validation.json")
    expected = {"anymatch": original_val["initial_weights_sha256"], "14000": old["weights_sha256"]}
    if state in expected and digest != expected[state]:
        raise ValueError(f"{checkpoint} disagrees with the original E72 weight hash")
    fields = dict(state=state, data=str(root), data_version="v2", split="test", manifest_sha256=manifest,
                  ransac_px=protocol.RANSAC_PX, checkpoint=str(checkpoint), weights_sha256=digest)
    record = f"dcflow_341_test_{state}"
    inference = {**inference, "translation": None if state == "anymatch" else inference["translation"]}
    if state != "anymatch":
        fields["gpu_model"] = torch.cuda.get_device_name(0)
    begin(record, cfg, inference, **fields)
    try:
        if state == "anymatch":
            result = baseline(pairs, ds, manifest, inference, digest)
        else:
            result = measure(state, checkpoint, cfg, inference, data, ds, pairs)
            if state == "14000":
                result["original"] = archived(TERMINAL, pairs, ds, manifest)
        save(SCRATCH / state / "test.json", dict(**fields, **result))
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", complete=True, pairs=len(pairs))


if __name__ == "__main__":
    main()
