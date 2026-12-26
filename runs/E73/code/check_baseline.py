"""Require full baseline coverage and successful matcher execution."""

import os
import sys
from pathlib import Path

from workbench.dataset import Dataset
from workbench.records import Run
from workbench.validation import evaluate_val


run_dir = Path(__file__).resolve().parents[1]
split = sys.argv[1]
dataset = Dataset(Path(os.environ["MOON_DATA_V2"]))
pairs = dataset.pairs(split) if split == "val" else dataset.labelled(split)
expected_size = 980 if split == "val" else 1605
run = Run("E73", run_dir, {"data_version": "v2"}, ["anymatch"])
predictions = run.preds("anymatch", split)
summary = evaluate_val(pairs, predictions)["summary"]
if len(pairs) != expected_size or summary["inlier_mean"] is None:
    raise SystemExit(f"AnyMatch-RoMa {split} coverage failed: {summary}, expected {expected_size} pairs")
