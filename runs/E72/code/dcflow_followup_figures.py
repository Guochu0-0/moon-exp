"""Archive primary sources and generate the E72 DCFlow follow-up curves."""

import argparse
import ast
import csv
import math
import re
import struct
from collections import defaultdict

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from cmrw_followup import ORIGINAL, read, save
from cmrw_followup_figures import message, varint
from dcflow_followup import DEST, SCRATCH, STATES, STEPS, begin, weights_path
from moonlib.data_version import sha256
from train import RUN
from workbench import launch, tb

BOUNDARY = 10000
END = 14000
LOSSES = ("synthetic_opt", "synthetic_sar", "perceptual", "consistency", "loss")
VAL_KEYS = ("epe_opt", "epe_sar", "perceptual", "inlier_rate", "inlier_coverage")
VAL = RUN / "extra" / "data" / "dcflow-validation.json"
COLOR = ("#005f83", "#a44821", "#7245a0")


def write_csv(name, fields, rows):
    with (DEST / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bounds(steps):
    steps = sorted(steps)
    return dict(n=len(steps), first=min(steps, default=None), last=max(steps, default=None))


def inventory(inference, validation):
    torch.set_num_threads(2)
    start_path = weights_path("anymatch", inference)
    start_digest = sha256(start_path)
    if start_digest != validation["initial_weights_sha256"]:
        raise ValueError("Published initialization hash changed")
    published = torch.load(str(start_path), map_location="cpu", mmap=True)["model"]
    resume_path = ORIGINAL / "ckpt" / "dcflow" / "resume.pt"
    resume = torch.load(str(resume_path), map_location="cpu", mmap=True)
    if resume["signature"]["initial_weights_sha256"] != start_digest:
        raise ValueError("Resume archive has a different initialization")
    rows = []
    for step in STEPS:
        path = weights_path(str(step), inference)
        row = dict(step=step, file=str(path), present=path.is_file())
        if row["present"]:
            state = torch.load(str(path), map_location="cpu", mmap=True)
            for key, reference in (("model", published), ("translator", resume["weights"]["translator"])):
                tensors = state[key]
                if tensors.keys() != reference.keys() or any(
                        tensor.shape != reference[name].shape or not torch.isfinite(tensor).all()
                        for name, tensor in tensors.items()):
                    raise ValueError(f"Invalid {key} in checkpoint {step}")
                row[f"{key}_tensors"] = len(tensors)
            row.update(bytes=path.stat().st_size, sha256=sha256(path), all_finite=True,
                       provenance="Original train.py retained filename keyed to the completed optimizer update")
            if step == 0:
                row["same_roma_as_public"] = all(torch.equal(t, published[k]) for k, t in state["model"].items())
                row["translator_bn_updates"] = sorted({int(v) for k, v in state["translator"].items()
                                                         if k.endswith("num_batches_tracked")})
                if not row["same_roma_as_public"] or row["translator_bn_updates"] != [0]:
                    raise ValueError("Step 0 is inconsistent with untrained initialization")
            if step == END:
                row["same_weights_as_resume"] = all(torch.equal(tensor, resume["weights"][kind][name])
                    for kind in ("model", "translator") for name, tensor in state[kind].items())
                if (resume["state"]["step"] != END or not row["same_weights_as_resume"] or
                        row["sha256"] != read(RUN / "launch/dcflow_test.json")[-1]["weights_sha256"]):
                    raise ValueError("Terminal checkpoint differs from resume or published Test provenance")
            del state
        rows.append(row)
    rolling = resume_path.with_name("rolling.pt")
    save(DEST / "checkpoint-inventory.json", dict(nominal_steps=STEPS, checkpoints=rows,
         missing=[row["step"] for row in rows if not row["present"]], original_switches=validation["switches"],
         release=dict(file=str(start_path), sha256=start_digest),
         resume=dict(file=str(resume_path), actual_step=resume["state"]["step"], stage=resume["state"]["stage"],
                     bytes=resume_path.stat().st_size),
         rolling=dict(file=str(rolling), present=rolling.is_file(), actual_step=None,
                      reason="Rolling weight payload does not store its optimizer update")))


def same(left, right):
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)


def train_scalars(path):
    """Read the scalar-only TFRecord layout emitted by workbench.tbwriter."""
    with path.open("rb") as stream:
        while header := stream.read(12):
            if len(header) != 12:
                raise ValueError(f"Truncated event header in {path.name}")
            length = struct.unpack_from("<Q", header)[0]
            record = stream.read(length + 4)
            if len(record) != length + 4:
                raise ValueError(f"Truncated event payload in {path.name}")
            body = record[:-4]
            if body[0] != 9 or body[9] != 16:
                raise ValueError(f"Unexpected event layout in {path.name}")
            step, offset = varint(body, 10)
            if body[offset] == 26:
                continue
            value = message(message(body, offset, 42), 0, 10)
            tag = message(value, 0, 10).decode()
            if value[-5] != 21:
                raise ValueError(f"Expected scalar simple_value for {tag}")
            if tag.startswith("train/") and tag[6:] in LOSSES:
                yield tag[6:], step, struct.unpack_from("<f", value, len(value) - 4)[0]


def training_rows(settings):
    log_root = ORIGINAL / "ckpt" / "dcflow"
    tb_root = ORIGINAL / "tb" / "dcflow" / "scalars"
    expected = {tag: range(BOUNDARY + 1 if tag == "consistency" else 1, END + 1) for tag in LOSSES}
    tb_values, tb_segments = defaultdict(dict), []
    for path in tb.event_files(tb_root):
        local = defaultdict(set)
        for key, step, value in train_scalars(path):
            if step in tb_values[key] and not same(tb_values[key][step], value):
                raise ValueError(f"Conflicting original TensorBoard values for {key} at {step}")
            tb_values[key][step] = value
            local[key].add(step)
        tb_segments.append(dict(file=path.name, **{key: bounds(steps) for key, steps in local.items()}))

    pattern = re.compile(r"train (\d+)/(\d+) stage=(\d+) (\{.*\})")
    stdout, stdout_segments = {}, []
    for path in sorted(log_root.glob("*.log")):
        steps, budgets = [], set()
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = pattern.fullmatch(line.strip())
                if not match:
                    continue
                step, budget, stage = map(int, match.groups()[:3])
                parsed = ast.literal_eval(match[4])
                actual = {key: parsed[key] for key in LOSSES if key in parsed}
                if stage != 1 + (step > BOUNDARY) or actual.keys() != {k for k in LOSSES if step in expected[k]}:
                    raise ValueError(f"Unexpected original stdout fields or phase at {step}")
                if step in stdout and stdout[step] != actual:
                    raise ValueError(f"Conflicting original stdout values at {step}")
                for key, value in actual.items():
                    if step in tb_values[key] and not same(tb_values[key][step], value):
                        raise ValueError(f"TensorBoard and stdout disagree on {key} at {step}")
                stdout[step] = actual
                steps.append(step)
                budgets.add(budget)
        if steps:
            stdout_segments.append(dict(file=path.name, budgets=sorted(budgets), **bounds(set(steps))))

    weights = {"perceptual": settings["perceptual_weight"], "consistency": settings["consistency_weight"]}
    coverage = {}
    rows = {step: dict(step=step, stage=1 + (step > BOUNDARY)) for step in range(1, END + 1)}
    for key in LOSSES:
        values = {step: values[key] for step, values in stdout.items() if key in values} | tb_values[key]
        unexpected = set(values) - set(expected[key])
        if unexpected:
            raise ValueError(f"Unexpected logged updates for {key}: {sorted(unexpected)}")
        field = f"{key}_raw" if key != "loss" else "total_logged"
        for step, value in values.items():
            rows[step][field] = value
            if key in weights:
                rows[step][f"{key}_weighted"] = value * weights[key]
        coverage[key] = dict(**bounds(values), tensorboard=bounds(tb_values[key]),
                             missing_steps=sorted(set(expected[key]) - set(values)))
    columns = ("synthetic_opt_raw", "synthetic_sar_raw", "perceptual_weighted", "consistency_weighted")
    max_delta = 0.0
    for step, row in rows.items():
        active = columns if step > BOUNDARY else columns[:-1]
        if all(key in row for key in (*active, "total_logged")):
            total = sum(row[key] for key in active)
            difference = abs(total - row["total_logged"])
            if not math.isclose(total, row["total_logged"], rel_tol=1e-6, abs_tol=2e-7):
                raise ValueError(f"Total loss differs from the weighted components at {step}")
            max_delta = max(max_delta, difference)
    save(DEST / "training-log-coverage.json", dict(tensorboard_segments=tb_segments, stdout_segments=stdout_segments,
         missing_stdout_steps=sorted(set(range(10, END + 1, 10)) - set(stdout)), fields=coverage,
         weights={"synthetic_opt": 1, "synthetic_sar": 1, **weights}, max_abs_total_reconstruction_delta=max_delta,
         merge="Join the original segments by optimizer update and tag; accept equal duplicates; use stdout for gaps"))
    fields = ("step", "stage", "synthetic_opt_raw", "synthetic_sar_raw", "perceptual_raw", "perceptual_weighted",
              "consistency_raw", "consistency_weighted", "total_logged")
    write_csv("training-losses.csv", fields, rows.values())
    return list(rows.values())


def style(axis, title, percentage=False):
    axis.set(title=title, xlabel="Optimizer updates", xlim=(-350, 14400), xticks=[0, 4000, 8000, 10000, 14000])
    axis.axvline(BOUNDARY, color="#78828b", linewidth=1, linestyle=":")
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(axis="y", color="#e1e7ea", linewidth=0.7)
    if percentage:
        axis.yaxis.set_major_formatter(PercentFormatter(1))


def figure(fig, file):
    fig.savefig(DEST / file, dpi=155, facecolor="white")
    plt.close(fig)


def plot_losses(rows):
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle("DCFlow · original seed-0 training losses", fontsize=17)
    series = (("Optical synthetic match", ("synthetic_opt_raw",)), ("SAR synthetic match", ("synthetic_sar_raw",)),
              ("Appearance (VGG feature MSE)", ("perceptual_raw", "perceptual_weighted")),
              ("Real-pair affine consistency", ("consistency_raw", "consistency_weighted")),
              ("Total loss (logged after weighting)", ("total_logged",)))
    for axis, (title, columns) in zip(axes.flat, series):
        style(axis, title)
        for key, color in zip(columns, COLOR):
            valid = [r for r in rows if key in r]
            axis.scatter([r["step"] for r in valid], [r[key] for r in valid], s=1, color=color, alpha=0.12)
            for stage in (1, 2):
                buckets = defaultdict(list)
                for row in valid:
                    if row["stage"] == stage:
                        buckets[(row["step"] - 1) // 100].append(row)
                if not buckets:
                    continue
                axis.plot([np.mean([r["step"] for r in chunk]) for chunk in buckets.values()],
                          [np.median([r[key] for r in chunk]) for chunk in buckets.values()], color=color, lw=1.6,
                          label=key.rsplit("_", 1)[-1].capitalize() if stage == valid[0]["stage"] else None)
        if len(columns) > 1:
            axis.legend(frameon=False)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.06, 0.67, "Dots: individual logged updates\nLines: medians per 100 updates within each phase\n"
                    "The vertical marker is the last decoupled update", transform=axes.flat[-1].transAxes,
                    va="top", fontsize=11, linespacing=1.6)
    figure(fig, "losses.png")


def plot_val(validation):
    history = validation["history"]
    if [(row["step"], row["pairs"]) for row in history] != [(s, 980) for s in range(0, END + 1, 1000)]:
        raise ValueError("The original fixed Val history is incomplete")
    write_csv("val-readings.csv", ("step", "stage", "pairs", *VAL_KEYS),
              [{k: v for k, v in row.items() if k in ("step", "stage", "pairs", *VAL_KEYS)} for row in history])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("DCFlow · fixed Moon-v2 Val (980 pairs)", fontsize=17)
    plots = (("Synthetic displacement error (px)", (("epe_opt", "Optical"), ("epe_sar", "SAR"))),
             ("Aligned perceptual error", (("perceptual", None),)),
             ("Real pairs · mean RANSAC inlier rate", (("inlier_rate", None),)),
             ("Real pairs · mean inlier spatial coverage", (("inlier_coverage", None),)))
    for axis, (title, columns) in zip(axes.flat, plots):
        style(axis, title, percentage=columns[0][0].startswith("inlier"))
        if columns[0][0].startswith("epe"):
            axis.set_yscale("log")
        for (key, label), color in zip(columns, COLOR):
            points = [(r["step"], r[key]) for r in history if key in r]
            axis.plot(*zip(*points), marker="o", ms=4, label=label, color=color)
        if len(columns) > 1:
            axis.legend(frameon=False)
    figure(fig, "val.png")


def plot_test():
    inputs = [SCRATCH / state / "test.json" for state in STATES]
    records = [read(path) for path in inputs if path.is_file()]
    summary, rows = [], []
    inventory = {str(r["step"]): r for r in read(DEST / "checkpoint-inventory.json")["checkpoints"] if r["present"]}
    by_state = {r["state"]: r for r in records}
    if set(by_state) != (set(inventory) | {"anymatch"}):
        raise ValueError("Missing or unexpected Test measurement for the inventoried weights")
    keys = ("affine", "fail", "n_inliers", "n_matches", "inlier_rate", "inlier_coverage", "error_px")
    for record in records:
        state = record["state"]
        if state != "anymatch" and record["weights_sha256"] != inventory[state]["sha256"]:
            raise ValueError(f"Weights hash does not match checkpoint inventory: {state}")
        entry = {k: v for k, v in record.items() if k not in ("pairs", "original")}
        if "original" in record:
            archive = record["original"]
            entry["original"] = {k: v for k, v in archive.items() if k != "pairs"}
            errors = np.array([[r["error_px"], reference["error_px"]]
                               for r, reference in zip(record["pairs"], archive["pairs"])
                               if r["error_px"] is not None and reference["error_px"] is not None])
            entry["original"]["median_abs_pair_error_delta_px"] = float(np.median(np.abs(errors[:, 0] - errors[:, 1])))
            entry["original"]["pairs_finite_in_both"] = len(errors)
        summary.append(entry)
        for source, cohort in (("archive" if state == "anymatch" else "repeat", record),
                               ("original", record.get("original"))):
            if cohort is None:
                continue
            for row in cohort["pairs"]:
                rows.append(dict(state=state, source=source, pair=row["pair"],
                                 **{key: row[key] for key in keys if key != "affine"},
                                 **{f"a{i}{j}": None if row["affine"] is None else row["affine"][i][j]
                                    for i in range(2) for j in range(3)}))
    write_csv("test-readings.csv", ("state", "source", "pair", *keys[1:],
              *(f"a{i}{j}" for i in range(2) for j in range(3))), rows)
    save(DEST / "test-summary.json", summary)

    fig, axes = plt.subplots(3, 2, figsize=(12.4, 9.6), layout="constrained")
    fig.suptitle("DCFlow on Moon-v2 Test · 1,605 labelled pairs · 3 px RANSAC", fontsize=17)
    steps = sorted(map(int, inventory))
    plots = (("Area under the success curve", ("auc@3", "auc@5", "auc@10")),
             ("Success rate", ("sr@3", "sr@5", "sr@10")), ("Median pair error (px)", ("median",)),
             ("Mean RANSAC inlier rate", ("inlier_rate",)), ("Mean inlier spatial coverage", ("inlier_coverage",)))
    control = by_state["anymatch"]
    for axis, (title, columns) in zip(axes.flat, plots):
        style(axis, title, percentage=columns != ("median",))
        if columns == ("median",):
            axis.set_yscale("log")
        for key, color in zip(columns, COLOR):
            label = f"{key.split('@')[1]} px" if "@" in key else None
            values = [by_state[str(s)]["summary"][key] for s in steps]
            axis.plot(steps, values, color=color, marker="o", ms=4, label=label)
            if key == "median":
                for step, value in zip(steps, values):
                    if value is None:
                        axis.text(step, 0.96, "∞", transform=axis.get_xaxis_transform(), color=color,
                                  horizontalalignment="center", verticalalignment="top", fontsize=13)
            axis.axhline(control["summary"][key], color=color, linestyle="--", lw=0.9, alpha=0.66)
        if len(columns) > 1:
            axis.legend(frameon=False, ncols=3)
    axis = axes.flat[-1]
    axis.axis("off")
    table = []
    for step in STEPS:
        if str(step) in by_state:
            metrics = by_state[str(step)]["summary"]
            median = metrics["median"]
            table.append((f"{step:,}", f'{metrics["auc@5"]:.2%}', f'{metrics["sr@5"]:.2%}',
                          "∞" if median is None else f"{median:.2f}"))
    cell = axis.table(cellText=table, colLabels=("Update", "AUC@5", "SR@5", "Median px"), cellLoc="center", loc="center")
    cell.scale(1, 1.55)
    for (r, _), box in cell.get_celld().items():
        box.set_edgecolor("#d5dfe5")
        if r == 0:
            box.set_facecolor("#e6eef4")
    fig.supxlabel("Dots: archived DCFlow weights, including random U-Net at update 0. Dashed: untranslated AnyMatch-RoMa control.",
                  fontsize=10)
    figure(fig, "test.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("sources", "test"))
    task = parser.parse_args().task
    validation = read(VAL)
    cfg = validation["config"]
    inference = read(RUN / "launch" / "dcflow_test.json")[-1]["config"]
    if [r["after_step"] for r in validation["switches"]] != [BOUNDARY]:
        raise ValueError("Original stage boundary disagrees with the report")
    DEST.mkdir(parents=True, exist_ok=True)
    record = f"dcflow_341_{task}"
    begin(record, cfg, inference)
    try:
        if task == "sources":
            inventory(inference, validation)
            plot_losses(training_rows(cfg["method"]))
            plot_val(validation)
        else:
            plot_test()
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", complete=True)


if __name__ == "__main__":
    main()
