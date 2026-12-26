"""Build training and checkpoint curves from the final E73 records."""

import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN = Path(__file__).resolve().parents[1]
METHODS = ("cmrw", "dcflow")
LEVELS = ("gm", "s16", "s8", "s4", "s2", "s1")
TIME = "%Y-%m-%d %H:%M:%S %z"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training(method):
    path = RUN / "ckpt" / method / "log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [row["step"] for row in rows] != list(range(1, 8001)) or not all("lr" in row for row in rows):
        raise ValueError(f"{method} does not have exactly 8,000 logged update attempts")
    stages = read(RUN / "launch" / f"{method}_train.json")
    elapsed = sum((dt.datetime.strptime(s["end"], TIME) - dt.datetime.strptime(s["start"], TIME)).total_seconds()
                  for s in stages if s["status"] == "ok")
    return rows, elapsed


def save_losses(data, dest):
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex=True)
    for method, (total, levels) in zip(METHODS, axes):
        rows = data[method][0]
        steps = [row["step"] for row in rows]
        total.plot(steps, [row["loss"] for row in rows], linewidth=0.6)
        total.set(title=f"{method.upper()} total loss", ylabel="Loss")
        for level in LEVELS:
            levels.plot(steps, [row[f"consistency_{level}"] for row in rows], linewidth=0.6, label=level)
        levels.set(title=f"{method.upper()} per-level loss")
        levels.legend(ncol=3)
        for axis in (total, levels):
            axis.set_xlabel("Planned update step")
    figure.savefig(dest / "losses.png", dpi=150)
    plt.close(figure)


def main():
    dest = RUN / "extra"
    dest.mkdir(exist_ok=True)
    metrics = read(RUN / "metrics.json")["methods"]
    baseline_val = metrics["anymatch"]["val"]["summary"]["inlier_mean"]
    result = {"anymatch": {"step": 0, "val_inlier_mean": baseline_val, "test": metrics["anymatch"]["test"]["summary"]}}
    data = {method: training(method) for method in METHODS}
    if [row["pairs"] for row in data["cmrw"][0]] != [row["pairs"] for row in data["dcflow"][0]]:
        raise ValueError("The two methods used different training pair sequences")
    save_losses(data, dest)
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.axhline(baseline_val, linestyle="--", color="0.5", label="Untrained AnyMatch-RoMa")
    for method in METHODS:
        peak = read(RUN / "sweep" / method / "peak.json")
        candidates = peak["candidates"]
        if [c["step"] for c in candidates] != list(range(250, 8001, 250)):
            raise ValueError(f"{method} is missing scheduled validation candidates")
        line, = axis.plot([0, *[c["step"] for c in candidates]],
                          [baseline_val, *[c["summary"]["inlier_mean"] for c in candidates]], label=method.upper())
        axis.scatter(peak["step"], peak["val"]["inlier_mean"], color=line.get_color())
        rows, elapsed = data[method]
        result[method] = {"step": peak["step"], "val_inlier_mean": peak["val"]["inlier_mean"], "test": peak["test"],
                          "updates": sum(not row.get("update_skipped", False) for row in rows),
                          "training_seconds": elapsed, "max_allocated_gib_at_step_1": rows[0]["mem_gb"]}
    axis.set(xlabel="Planned update step", ylabel="Mean Val inlier ratio")
    axis.legend()
    figure.savefig(dest / "validation.png", dpi=150)
    plt.close(figure)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
