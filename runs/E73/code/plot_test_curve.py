"""Plot Test observations against all Val candidates without selecting on Test."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .test_curve import ROOT, OUT, STEPS, METHODS


def read(path):
    return json.loads(path.read_text())


def main():
    old = read(ROOT / "extra/summary.json")
    metrics = ["auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10", "median"]
    rows = []
    fig, grid = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained")
    for method, color, axes in zip(METHODS, ["#006497", "#c65316"], grid.T):
        peak = read(ROOT / "sweep" / method / "peak.json")
        val = {0: old["anymatch"]["val_inlier_mean"]}
        val.update({r["step"]: r["summary"]["inlier_mean"] for r in peak["candidates"]})
        chosen = peak["step"]
        test = {0: old["anymatch"]["test"], chosen: old[method]["test"]}
        for step in STEPS:
            if step != chosen:
                test[step] = read(OUT / f"curve_{method}_{step}.json")["test"]
        steps = sorted(test)
        for step in steps:
            rows.append([method, step, int(step == chosen), val[step],
                         *[test[step][k] for k in metrics]])
        axes[0].plot(sorted(val), [100 * val[t] for t in sorted(val)], color=color,
                     label=method.upper(), marker=".", lw=1.6)
        axes[0].scatter(chosen, val[chosen]*100, marker="*", s=180, color=color)
        for ax, key in zip(axes[1:], ("auc@5", "sr@5")):
            ax.plot(steps, [100 * test[t][key] for t in steps], color=color, marker="o", ms=5)
            ax.scatter(chosen, test[chosen][key]*100, marker="*", s=180, color=color, zorder=4)
        for ax, ylabel, baseline in zip(axes, ("Val inliers (%)", "Test AUC@5 (%)", "Test SR@5 (%)"),
                                         (val[0], test[0]["auc@5"], test[0]["sr@5"])):
            ax.axhline(100 * baseline, ls="--", color="0.45", lw=1)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.2)
            ax.margins(y=.16)
        axes[0].set_title(method.upper(), color=color, weight="bold")
        axes[-1].set_xlabel("Training step")
    fig.suptitle("Moon-v2    /    Dashed: pretrained    /    Star: Val selection    /    Independent y scales")
    fig.savefig(OUT / "curves.png", dpi=170)
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "step", "selected_by_val", "val_inlier_mean", *metrics])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
