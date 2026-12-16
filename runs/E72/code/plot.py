"""Check E72's terminal artifacts and plot its fixed Val histories."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RUN = Path(__file__).resolve().parents[1]
METHODS = {"cmrw": ("CMRW", "#125574", 3), "dcflow": ("DCFlow", "#b85b2c", 2)}


def verified_record(method, stages):
    record = json.loads((RUN / "extra" / "data" / f"{method}-validation.json").read_text(encoding="utf-8"))
    schedule = record["config"]["run"]
    total, cadence = schedule["steps"], schedule["validate_every"]
    if [row["step"] for row in record["history"]] != list(range(0, total + 1, cadence)):
        raise ValueError(f"Incomplete Val history: {method}")
    if any(row["pairs"] != schedule["val_count"] for row in record["history"]):
        raise ValueError(f"Val coverage differs between checkpoints: {method}")
    if record["stage"] != stages or record["step"] != total or len(record["switches"]) != stages - 1:
        raise ValueError(f"Incomplete stages: {method}")
    launches = json.loads((RUN / "launch" / f"{method}.json").read_text(encoding="utf-8"))
    last = launches[-1]
    if not last.get("complete") or last.get("status") != "ok" or not last.get("end"):
        raise ValueError(f"Final launch has not finished: {method}")
    retained = {*schedule["retain_steps"], total}
    for switch in record["switches"]:
        retained.update((switch["after_step"], switch["after_step"] + 1))
    for step in sorted(retained):
        checkpoint = RUN / "ckpt" / method / f"ckpt_{step}.pt"
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise ValueError(f"Missing retained checkpoint: {checkpoint}")
    return record


def line(axis, history, key, label, color, style="-"):
    points = [(row["step"], row[key]) for row in history if key in row]
    if points:
        x, y = zip(*points)
        axis.plot(x, y, style, color=color, marker=".", markersize=4, label=label)


def main():
    records = {method: verified_record(method, spec[2]) for method, spec in METHODS.items()}
    for key in ("initial_weights_sha256", "train_manifest_sha256", "val_manifest_sha256"):
        if records["cmrw"][key] != records["dcflow"][key]:
            raise ValueError(f"The methods used different {key}")

    figure = plt.figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplot_mosaic([["cmrw", "dcflow", "perceptual"], ["inlier_rate", "inlier_coverage", "inlier_coverage"]])
    for method, (label, color, _) in METHODS.items():
        history = records[method]["history"]
        same = axes[method]
        line(same, history, "epe_opt", "Optical", color)
        line(same, history, "epe_sar", "SAR", color, "--")
        same.set(title=f"{label} synthetic matching", ylabel="Endpoint error (px)")
        if method == "dcflow":
            same.set_yscale("log")
            line(axes["perceptual"], history, "perceptual", label, color)
        for key in ("inlier_rate", "inlier_coverage"):
            line(axes[key], history, key, label, color)
        affected_axes = [method, "inlier_rate", "inlier_coverage"]
        if method == "dcflow":
            affected_axes.append("perceptual")
        for switch in records[method]["switches"]:
            for key in affected_axes:
                axes[key].axvline(switch["after_step"], color=color, linestyle=":", alpha=0.6)
    axes["perceptual"].set(title="DCFlow aligned translation", ylabel="VGG feature error")
    axes["inlier_rate"].set(title="Real pairs: RANSAC inlier rate")
    axes["inlier_coverage"].set(title="Real pairs: inlier spatial coverage")
    for key in ("inlier_rate", "inlier_coverage"):
        axes[key].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for key, axis in axes.items():
        axis.set_xlabel("Matcher updates")
        axis.grid(alpha=0.16)
        if key != "perceptual":
            axis.legend(frameon=False)
    figure.savefig(RUN / "extra" / "validation.png", dpi=150)


if __name__ == "__main__":
    main()
