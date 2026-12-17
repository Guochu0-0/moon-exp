"""核对逐次选权重和正式评测记录，输出 Notes 表格和三种子的曲线。"""

import json
from pathlib import Path
from statistics import mean

RUN = Path(__file__).resolve().parents[1]
SCORES = ("auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10")
VAL_N = 980
TEST_N = 1605


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def method_name(stem, seed):
    return f"{stem}__seed{seed}" if seed else stem


def load_result(run, method, metrics):
    for record in (method, f"{method}_eval"):
        last = read_json(run / "launch" / f"{record}.json")[-1]
        if last["status"] != "ok" or not last["end"] or last["dirty"]:
            raise ValueError(f"{run.name}/{record} 缺少干净、成功的启动记录")

    peak = read_json(run / "sweep" / method / "peak.json")
    candidates = peak["candidates"]
    usable = [row for row in candidates if row.get("summary", {}).get("inlier_mean") is not None]
    for row in usable:
        if (row["summary"]["n"] != VAL_N or row["summary"]["execution_errors"]
                or row["coverage"]["n_pred"] != VAL_N or row["coverage"]["missing"]
                or row["coverage"]["unknown"]):
            raise ValueError(f"{run.name}/{method} 的 Val 候选 {row['step']} 不满足选权重条件")
    selected = max(usable, key=lambda row: (row["summary"]["inlier_mean"], -row["step"]))
    if peak["step"] != selected["step"] or peak["val"] != selected["summary"]:
        raise ValueError(f"{run.name}/{method} 的入选存档与 Val 排序不一致")

    test = metrics[method]["test"]
    if test["coverage"]["n_pred"] != TEST_N or test["coverage"]["missing"]:
        raise ValueError(f"{run.name}/{method} 的正式 Test 图对覆盖不完整")
    for split in ("val", "test"):
        meta = read_json(run / "preds" / method / f"{split}.meta.json")
        if meta["step"] != selected["step"] or meta["weights_sha256"] != peak["weights_sha256"]:
            raise ValueError(f"{run.name}/{method} 的正式 {split} 预测权重与入选存档不符")
    return {
        "step": peak["step"], "val": peak["val"]["inlier_mean"],
        "scores": [test["summary"][score] for score in SCORES],
        "usable": len(usable), "candidates": len(candidates),
        "val_manifest": peak["val_manifest_sha256"],
    }


def plot(results, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    auc = [[100 * results[k, seed]["scores"][1] for k in range(6)] for seed in range(3)]
    for seed, marker in enumerate(("o", "s", "^")):
        ax.plot(range(6), auc[seed], marker=marker, label=f"Seed {seed}")
    ax.plot(range(6), list(map(mean, zip(*auc))), "--", color="0.2", label="Seed mean")
    ax.scatter([0], [100 * results[0, 3]["scores"][1]], marker="D", color="tab:purple",
               label="Seed 3 (K=0 only)")
    ax.set(xlabel="K (refinement levels with position reward)", ylabel="Test AUC@5 (%)", xticks=range(6))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    baseline = RUN.parent / "E62"
    metrics = {run: read_json(run / "metrics.json")["methods"] for run in (RUN, baseline)}
    results = {}
    for k in range(6):
        run, stem = (baseline, "c16_f8") if k == 5 else (RUN, f"k{k}")
        for seed in range(3):
            results[k, seed] = load_result(run, method_name(stem, seed), metrics[run])
    results[0, 3] = load_result(RUN, "k0__seed3", metrics[RUN])
    if len({row["val_manifest"] for row in results.values()}) != 1:
        raise ValueError("各方法使用的 Val 图对清单不一致")

    print("| K | 种子 | 选中步数 | 有效 Val 候选 | Val 平均内点率 % | "
          "AUC@3 % | AUC@5 % | AUC@10 % | SR@3 % | SR@5 % | SR@10 % |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (k, seed), row in sorted(results.items()):
        scores = " | ".join(f"{100 * score:.3f}" for score in row["scores"])
        print(f"| {k} | {seed} | {row['step']:,} | {row['usable']}/{row['candidates']} | "
              f"{100 * row['val']:.3f} | {scores} |")

    destination = RUN / "extra" / "auc5_by_depth.png"
    destination.parent.mkdir(exist_ok=True)
    plot(results, destination)


if __name__ == "__main__":
    main()
