"""Verify the joint CMRW run and archive its readings in the loftr environment."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
sys.path.insert(0, str(REPO))

from moonlib.data_version import INLIER_SELECTION, sha256
from workbench import launch
from workbench.records import Run
from cmrw_followup_figures import scalars

METHOD = "cmrw_joint"
DEST = RUN / "extra" / "cmrw-338"
LOSS_TITLES = {
    "intra_opt": "Optical intra-modal cycle",
    "intra_sar": "SAR intra-modal cycle",
    "cross_opt": "Optical → SAR → optical cycle",
    "cross_sar": "SAR → optical → SAR cycle",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify():
    val_file = RUN / "extra" / "data" / f"{METHOD}-validation.json"
    record = read(val_file)
    launches = read(RUN / "launch" / f"{METHOD}.json")
    final = launches[-1]
    if (not final.get("complete") or final["status"] != "ok" or not final.get("end")
            or final["step"] != 14000 or any(row["ranks"] != 4 for row in launches)):
        raise ValueError("Expected a completed 14,000-update, four-rank training run")
    history = record["history"]
    expected = list(range(0, 14001, 1000))
    if (record["switches"] or record["step"] != 14000
            or [(row["step"], row["pairs"], row["stage"]) for row in history]
            != [(step, 980, 2) for step in expected]):
        raise ValueError("Expected uninterrupted joint objective and full fixed Val at each checkpoint")
    original = read(RUN / "extra" / "data" / "cmrw-validation.json")
    for field in ("initial_weights_sha256", "train_manifest_sha256", "val_manifest_sha256"):
        if original[field] != record[field]:
            raise ValueError(f"The joint run differs from the original E72 inputs: {field}")

    directory = RUN / "ckpt" / METHOD
    expected_paths = [directory / f"ckpt_{step}.pt" for step in expected[1:]]
    if set(directory.glob("ckpt_*.pt")) != set(expected_paths):
        raise ValueError("Expected the fourteen weights at steps 1,000 through 14,000")
    archive = [
        {"step": step, "path": path.relative_to(RUN).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for step, path in zip(expected[1:], expected_paths)
    ]
    if len({item["sha256"] for item in archive}) != len(archive):
        raise ValueError("Some training checkpoints have identical contents")
    run = Run(RUN.name, RUN, {"data_version": "v2"}, [METHOD])
    peak = run.checkpoint_selection(METHOD)
    step = max(history[1:], key=lambda row: row["inlier_rate"])["step"]
    weight = next(item for item in archive if item["step"] == step)
    if (peak is None or peak["metric"] != INLIER_SELECTION or peak["step"] != step
            or peak["weights_sha256"] != weight["sha256"]
            or peak["val_manifest_sha256"] != record["val_manifest_sha256"]):
        raise ValueError("Val and Test predictions do not match the trained checkpoint selected by Val")
    return history, archive, step


def training_curves():
    directory = RUN / "tb" / METHOD / "scalars"
    steps = list(range(1, 14001))
    keys = (*LOSS_TITLES, "loss", "smooth", "smooth_weight", "overflow_retries", "update_seconds")
    series, _ = scalars(directory, keys)
    columns = {}
    for key in keys:
        readings = series[key]
        if sorted(readings) != steps or not all(math.isfinite(x) for x in readings.values()):
            raise ValueError(f"Invalid or incomplete TensorBoard readings for {key}")
        columns[key] = [readings[step] for step in steps]
    if any(columns["smooth"]) or any(columns["smooth_weight"]):
        raise ValueError("Smoothing was enabled")
    for a, b, c, d, total in zip(*(columns[key] for key in (*LOSS_TITLES, "loss"))):
        expected = a + b + 0.5 * (c + d)
        # Each of the four losses and their total is rounded independently to
        # five decimals before the TensorBoard writer stores it as float32.
        rounding_bound = 2e-5 + 2**-23 * max(abs(expected), abs(total))
        if abs(expected - total) > rounding_bound:
            raise ValueError("Logged total loss differs from the four weighted cycle losses")

    with (DEST / "training-losses.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", *keys))
        writer.writerows(zip(steps, *columns.values()))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle("CMRW joint training · four cycle losses")
    for axis, (key, title) in zip(axes.flat, LOSS_TITLES.items()):
        values = columns[key]
        axis.scatter(steps, values, s=2, alpha=0.18, linewidths=0, color="#147d88")
        axis.plot(range(50, 14001, 100), [median(values[i:i + 100]) for i in range(0, 14000, 100)],
                  linewidth=1.4, color="#104857")
        axis.set(title=title, xlabel="Optimizer updates", ylabel="Cycle NLL")
        axis.grid(axis="y", alpha=0.24)
    fig.savefig(DEST / "losses.png", dpi=150)
    plt.close(fig)


def validation_curves(history, selected_step):
    steps = [row["step"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    fig.suptitle("CMRW joint training · fixed Moon-v2 Val (980 pairs)")
    for key, label, color in (("epe_opt", "Optical", "#147d88"), ("epe_sar", "SAR", "#ac583c")):
        axes[0].plot(steps, [row[key] for row in history], marker=".", label=label, color=color)
    axes[0].legend(frameon=False)
    axes[0].set(title="Same-modality crops", ylabel="Endpoint error (px)")
    for axis, key, title in zip(axes[1:], ("inlier_rate", "inlier_coverage"),
                                ("Mean RANSAC inlier rate", "Mean inlier spatial coverage")):
        axis.plot(steps, [row[key] for row in history], marker=".", color="#147d88")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(title)
    selected = next(row for row in history if row["step"] == selected_step)
    axes[1].scatter([selected_step], [selected["inlier_rate"]], zorder=3, color="#ac583c",
                    label=f"Selected checkpoint ({selected_step:,})")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set_xlabel("Optimizer updates")
        axis.grid(axis="y", alpha=0.24)
    fig.savefig(DEST / "val.png", dpi=150)
    plt.close(fig)


def main():
    entry = Path(__file__).relative_to(REPO).as_posix()
    record = f"{METHOD}_report"
    launch.begin(RUN, record, [sys.executable, entry], entry=entry)
    try:
        history, archive, selected_step = verify()
        DEST.mkdir(parents=True, exist_ok=True)
        training_curves()
        validation_curves(history, selected_step)
        dump(DEST / "checkpoints.json", archive)
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", checkpoints=len(archive))


if __name__ == "__main__":
    main()
