"""Generate the E72 CMRW follow-up figures and archived readings."""

import ast
import csv
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image

from cmrw_followup import ORIGINAL, REPO, RUN, SCRATCH, STEPS, read
from workbench import launch

DEST = RUN / "extra" / "cmrw-335"
STYLE = {"opt": "#01658a", "sar": "#aa4a2b", "accent": "#704ab3"}
SWITCHES = (8000, 11000)
LOSS_TAGS = ("intra_opt", "intra_sar", "cross_opt", "cross_sar", "smooth")
POINT_COLORS = ("#ffcc5c", "#72d7fb", "#f89bcc", "#a9e68e")


def dump(name, value):
    (DEST / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def curve_axis(axis, title, *, percentage=False):
    axis.set(title=title, xlabel="Optimizer updates", xlim=(-350, 14350),
             xticks=[0, 2000, 4000, 6000, 8000, 11000, 14000])
    axis.grid(axis="y", color="#d8dfe3", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    for step in SWITCHES:
        axis.axvline(step, color="#6e7681", linestyle=":", linewidth=1)
    if percentage:
        axis.yaxis.set_major_formatter(PercentFormatter(1))


def figure_save(fig, name, *, dpi=150):
    fig.savefig(DEST / name, dpi=dpi, facecolor="white")
    plt.close(fig)


def plot_test(results):
    steps = [row["step"] for row in results]
    with (DEST / "test-readings.csv").open("w", encoding="utf-8", newline="") as stream:
        keys = ("step", "pair", "n_inliers", "n_matches", "inlier_rate", "inlier_coverage",
                "affine_success", "error_px", "fail")
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerows(dict(step=result["step"], **p) for p in result["pairs"])
    dump("test-summary.json", [{key: val for key, val in row.items() if key not in ("pairs", "examples")}
                               for row in results])
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle("CMRW on Moon-v2 Test · 1,605 labelled pairs", fontsize=17)
    plots = (("Mean RANSAC inlier rate", ("inlier_rate",)), ("Mean inlier spatial coverage", ("inlier_coverage",)),
             ("Area under the success curve", ("auc@3", "auc@5", "auc@10")),
             ("Success rate", ("sr@3", "sr@5", "sr@10")), ("Median pair error (px, log scale)", ("median",)))
    for axis, (title, keys) in zip(axes.flat, plots):
        curve_axis(axis, title, percentage=keys != ("median",))
        if keys == ("median",):
            axis.set_yscale("log")
        for key, color in zip(keys, STYLE.values()):
            values = [row["summary"][key] if row["summary"][key] is not None else np.nan for row in results]
            label = f"{key.split('@')[1]} px" if "@" in key else None
            axis.plot(steps, values, color=color, marker="o", markersize=4, label=label)
        if len(keys) > 1:
            axis.legend(frameon=False, ncol=3)
    # Show the original updates on the main axes and the adjacent checkpoints
    # separately so the 1-update differences can be read without axis distortion.
    boundary = axes.flat[-1]
    boundary.axis("off")
    table_rows = []
    table_keys = ("inlier_rate", "inlier_coverage", "auc@5", "sr@5", "median")
    by_step = {row["step"]: row["summary"] for row in results}
    for step in (8000, 8001, 11000, 11001):
        if step in by_step:
            row = by_step[step]
            table_rows.append([f"{step:,}", *[
                ("∞" if row[k] is None else f"{row[k]:.2f}") if k == "median" else f"{row[k]:.2%}"
                for k in table_keys]])
    if table_rows:
        boundary.set_title("Readings at the adjacent checkpoints", pad=6)
        cell = boundary.table(cellText=table_rows,
                              colLabels=("Update", "Inliers", "Coverage", "AUC@5", "SR@5", "Median px"),
                              cellLoc="center", loc="center")
        cell.scale(1.0, 1.55)
        cell.auto_set_font_size(False)
        cell.set_fontsize(9)
        for (r, _), box in cell.get_celld().items():
            box.set_edgecolor("#d5dfe5")
            if r == 0:
                box.set_facecolor("#e6eef4")
    figure_save(fig, "test.png")


def plot_val():
    record = read(RUN / "extra" / "data" / "cmrw-validation.json")
    history = record["history"]
    if [item["after_step"] for item in record["switches"]] != list(SWITCHES):
        raise ValueError("Original Val stage switches disagree with plot")
    if [(r["step"], r["pairs"]) for r in history] != [(s, 980) for s in range(0, 14001, 1000)]:
        raise ValueError("Original fixed Val history is incomplete")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4), layout="constrained")
    fig.suptitle("CMRW · fixed Moon-v2 Val (980 pairs)", fontsize=16)
    plots = (("Same-modality crop error (px)", (("epe_opt", "Optical"), ("epe_sar", "SAR"))),
             ("RANSAC inlier rate", (("inlier_rate", None),)),
             ("Inlier spatial coverage", (("inlier_coverage", None),)))
    for axis, (title, series) in zip(axes, plots):
        curve_axis(axis, title, percentage=len(series) == 1)
        for (key, label), color in zip(series, STYLE.values()):
            points = [(r["step"], r[key]) for r in history if key in r]
            axis.plot(*zip(*points), color=color, marker=".", label=label)
        if len(series) > 1:
            axis.legend(frameon=False)
    figure_save(fig, "val.png")


def varint(buf, offset):
    value, shift = 0, 0
    while True:
        byte = buf[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
        shift += 7


def message(buf, offset, field):
    if buf[offset] != field:
        raise ValueError("Unexpected scalar protobuf field")
    length, start = varint(buf, offset + 1)
    return buf[start:start + length]


def scalar_events(path, tags):
    """Read the simple_value event layout emitted by workbench.tbwriter."""
    with path.open("rb") as stream:
        while header := stream.read(12):
            length = struct.unpack_from("<Q", header)[0]
            record = stream.read(length + 4)
            if len(record) != length + 4:
                raise ValueError(f"Truncated scalar record in {path.name}")
            body = record[:-4]
            if body[0] != 9 or body[9] != 16:
                raise ValueError("Unexpected scalar event layout")
            step, offset = varint(body, 10)
            if body[offset] == 26:
                continue  # file_version
            summary = message(body, offset, 42)
            value = message(summary, 0, 10)
            tag = message(value, 0, 10).decode()
            if value[-5] != 21:
                raise ValueError("Expected simple_value")
            if tag.startswith("train/") and tag[6:] in tags:
                yield tag[6:], step, struct.unpack_from("<f", value, len(value) - 4)[0]


def scalars(directory=None, tags=LOSS_TAGS):
    if directory is None:
        directory = ORIGINAL / "tb" / "cmrw" / "scalars"
    files = sorted(directory.glob("events.out.tfevents.*"),
                   key=lambda path: (int(path.name.split(".")[3]), path.name))
    series = defaultdict(dict)
    for path in files:
        segment = defaultdict(dict)
        for tag, step, value in scalar_events(path, tags):
            segment[tag][step] = value
        # Match workbench.tb.read_dir: a resumed segment replaces the
        # overlapping tail for each of its scalar tags.
        for tag, values in segment.items():
            first = min(values)
            series[tag] = {s: v for s, v in series[tag].items() if s < first} | values
    return series, [path.name for path in files]


def loss_rows():
    source = ORIGINAL / "ckpt" / "cmrw"
    pattern = re.compile(r"train (\d+)/\d+ stage=(\d+) (\{.*\})")
    rows, logs = {}, []
    for path in sorted(source.glob("*.log")):
        first = last = None
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = pattern.fullmatch(line.strip())
                if not match:
                    continue
                step, stage = int(match[1]), int(match[2])
                values = ast.literal_eval(match[3])
                row = dict(step=step, stage=stage, **{k: values[k] for k in LOSS_TAGS if k in values})
                if step in rows and rows[step] != row:
                    raise ValueError(f"Conflicting logged losses at step {step}: {path.name}")
                rows[step] = row
                first = step if first is None else min(first, step)
                last = step if last is None else max(last, step)
        if first is not None:
            logs.append(dict(file=path.name, first=first, last=last))
    series, tb_files = scalars()
    if not tb_files:
        return [rows[s] for s in sorted(rows)], logs, tb_files, sorted(rows)
    for step, row in rows.items():
        for tag in LOSS_TAGS:
            if tag in row and (step not in series[tag]
                               or not math.isclose(row[tag], series[tag][step], rel_tol=1e-6, abs_tol=1e-10)):
                raise ValueError(f"TensorBoard and stdout disagree at {step} for {tag}")
    steps = sorted({step for values in series.values() for step in values})
    result = []
    for step in steps:
        stage = 1 + sum(step > boundary for boundary in SWITCHES)
        result.append(dict(step=step, stage=stage, **{tag: values[step] for tag, values in series.items()
                                                     if step in values}))
    return result, logs, tb_files, sorted(rows)


def plot_losses():
    rows, logs, tb_files, stdout_steps = loss_rows()
    with (DEST / "training-losses.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("step", "stage", *LOSS_TAGS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    active = {key: [row["step"] for row in rows if key in row and (key != "smooth" or row["stage"] == 3)]
              for key in LOSS_TAGS}
    dump("training-log-coverage.json", dict(stdout_files=logs, tensorboard_files=tb_files,
         missing_stdout_steps=sorted(set(range(10, 14001, 10)) - set(stdout_steps)),
         fields={key: dict(n=len(steps), start=min(steps, default=None), end=max(steps, default=None))
                 for key, steps in active.items()}))
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("CMRW · losses from the original training logs", fontsize=16)
    cadence = 1 if tb_files else 10
    titles = ("Optical intra-modal cycle", "SAR intra-modal cycle",
              "Optical → SAR → Optical cycle", "SAR → Optical → SAR cycle", "Optical flow smoothness (unweighted)")
    for axis, title, key in zip(axes.flat, titles, LOSS_TAGS):
        curve_axis(axis, title)
        steps = set(active[key])
        if not steps:
            axis.text(0.5, 0.5, "No readings available", transform=axis.transAxes, ha="center")
        for stage in (1, 2, 3):
            data = [(row["step"], row[key]) for row in rows if row["stage"] == stage and row["step"] in steps]
            if not data:
                continue
            x, y = map(np.array, zip(*data))
            axis.scatter(x, y, s=3, color=STYLE["opt"], alpha=0.24, linewidths=0)
            for window in np.split(np.arange(len(x)), np.where(np.diff(x) != cadence)[0] + 1):
                chunks = np.array_split(window, math.ceil(len(window) * cadence / 100))
                axis.plot([np.median(x[chunk]) for chunk in chunks], [np.median(y[chunk]) for chunk in chunks],
                          color=STYLE["opt"], linewidth=1.4, marker=".", markersize=2)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=[
        Line2D([], [], color=STYLE["opt"], marker=".", lw=0, alpha=0.35, label="Every update (TensorBoard)" if tb_files else "Logged every 10 updates"),
        Line2D([], [], color=STYLE["opt"], lw=1.4, label="Median in windows of up to 100 updates"),
        Line2D([], [], color="#6e7681", linestyle=":", label="Stage switch")
    ], loc="center", frameon=False)
    figure_save(fig, "losses.png")


def image_panel(axis, image, size, title):
    w, h = size
    axis.imshow(image, extent=(0, w, h, 0), interpolation="nearest")
    axis.set(xlim=(0, w), ylim=(h, 0), title=title)
    axis.set_axis_off()


def label_errors(axis, predictions, errors, size):
    """Keep labels apart when distinct queries predict nearly the same point."""
    anchors = np.asarray(predictions) / np.asarray(size)
    anchors[:, 1] = 1 - anchors[:, 1]
    half_box = np.array([0.13, 0.037])
    placed = []
    for index, (point, anchor, error, color) in enumerate(zip(predictions, anchors, errors, POINT_COLORS), 1):
        options = [
            np.clip(anchor + (dx, dy), half_box, 1 - half_box)
            for dx in (-0.18, 0.18, -0.28, 0.28)
            for dy in (-0.07, 0.07, -0.15, 0.15, -0.23, 0.23)
        ]

        def rank(center):
            overlaps = sum((np.abs(other - center) < 2 * half_box).all() for other in placed)
            hides = int((np.abs(anchors - center) < half_box).all(axis=1).sum())
            return overlaps, hides, np.linalg.norm(center - anchor)

        center = min(options, key=rank)
        placed.append(center)
        axis.annotate(f"{index} · {error:.1f} px", point, xytext=center, textcoords="axes fraction",
                      ha="center", va="center", fontsize=7.5, color=color, annotation_clip=False,
                      arrowprops=dict(arrowstyle="-", color=color, alpha=0.72, lw=0.65, shrinkB=2),
                      bbox=dict(facecolor="#14232e", edgecolor="none", alpha=0.88, pad=1))


def plot_example(stem, results):
    figure, axes = plt.subplots(len(results), 2, figsize=(7.6, 3.10 * len(results) + 0.5),
                                layout="constrained", squeeze=False)
    first = results[0][1]
    direction = first["direction"].replace("opt", "Optical").replace("sar", "SAR").replace("-", " → ")
    figure.suptitle(f'{first["pair"]} · {direction}\n○ Query   → Direct prediction   × Ground truth',
                    fontsize=13)
    for (step, row), (axis_a, axis_b) in zip(results, axes):
        directory = SCRATCH / str(step)
        size = row["width"], row["height"]
        left = np.asarray(Image.open(directory / f"{stem}-source.png"))
        right = np.asarray(Image.open(directory / f"{stem}-target.png"))
        original = SCRATCH / str(results[0][0])
        for side, displayed in (("source", left), ("target", right)):
            if not np.array_equal(displayed, np.asarray(Image.open(original / f"{stem}-{side}.png"))):
                raise ValueError(f"Changed input across weights for {stem}/{side}")
        if any(row[key] != first[key] for key in ("source", "truth", "width", "height")):
            raise ValueError(f"Changed query or ground truth across weights for {stem}")
        image_panel(axis_a, left, size, f"{step:,} updates · Source")
        image_panel(axis_b, right, size, f'Target · Mean {row["mean_error_px"]:.1f} px (n={len(row["source"])})')
        for index, (src, truth, pred, color) in enumerate(zip(
                row["source"], row["truth"], row["prediction"], POINT_COLORS), 1):
            axis_a.plot(*src, marker="o", markeredgecolor=color, markerfacecolor="none", markersize=6, mew=1.3)
            axis_a.annotate(str(index), src, xytext=(5, 5), textcoords="offset points", color=color, fontsize=8,
                            bbox=dict(facecolor="#14232e", edgecolor="none", alpha=0.85, pad=1))
            axis_b.annotate("", xy=pred, xytext=src,
                            arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.25, shrinkA=0, shrinkB=0))
            axis_b.plot(*pred, marker=".", color=color, markersize=3)
            axis_b.plot(*truth, marker="x", color=color, markersize=7, mew=1.2)
        label_errors(axis_b, row["prediction"], row["error_px"], size)
    figure_save(figure, stem + ".jpg", dpi=140)


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    plot_val()
    plot_losses()
    results = []
    for step in STEPS:
        path = SCRATCH / str(step) / "readings.json"
        if not path.is_file():
            raise ValueError(f"No measurement artifact for original checkpoint {step}")
        row = read(path)
        last = read(RUN / "launch" / f"cmrw_335_s{step}.json")[-1]
        if (not last["end"] or last["status"] != "ok" or last["dirty"]
                or row["weights_sha256"] != last["weights_sha256"] or len(row["pairs"]) != 1605):
            raise ValueError(f"Incomplete measurement provenance for {step}")
        results.append(row)
    if len({r["manifest_sha256"] for r in results}) != 1:
        raise ValueError("Different Test manifests")
    if any([e["image"] for e in r["examples"]] != [e["image"] for e in results[0]["examples"]] for r in results):
        raise ValueError("Different examples across checkpoints")
    plot_test(results)
    dump("example-readings.json", [{"step": r["step"], "examples": r["examples"]} for r in results])
    for index, sample in enumerate(results[0]["examples"]):
        plot_example(sample["image"], [(r["step"], r["examples"][index]) for r in results])


if __name__ == "__main__":
    record = "cmrw_335_figures"
    launch.begin(RUN, record, [sys.executable, *sys.argv],
                 entry=Path(__file__).resolve().relative_to(REPO).as_posix(), steps=list(STEPS))
    try:
        build()
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", complete=True)
