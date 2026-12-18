"""由 E62 和 E63 的正式记录生成三个种子的消融表，精度以百分比计。"""

import json
from pathlib import Path
from statistics import mean


RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parent / "E62"
METRICS = ("auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10")
GROUPS = ("c16_f8", "no_geo", "no_erase", "no_aug")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected_result(run, method, metrics, manifests):
    peak = read(run / "sweep" / method / "peak.json")
    candidates = peak["candidates"]
    if [row["step"] for row in candidates] != list(range(250, 8001, 250)):
        raise ValueError(f"{method} 的 32 个计划存档未全部登记")
    eligible = [
        row for row in candidates if row.get("summary", {}).get("inlier_mean") is not None
        and row["summary"]["execution_errors"] == 0 and row["coverage"]["n_pred"] == 980
        and row["coverage"]["missing"] == 0 and not row["coverage"]["unknown"]
    ]
    best = max(eligible, key=lambda row: (row["summary"]["inlier_mean"], -row["step"]))
    if best["step"] != peak["step"] or peak["metric"] != "val_inlier_mean":
        raise ValueError(f"{method} 入选存档与 Val 选模规则不一致")
    for split in ("val", "test"):
        meta = read(run / "preds" / method / f"{split}.meta.json")
        if (meta["step"] != best["step"] or meta["weights_sha256"] != peak["weights_sha256"]
                or meta["ransac_px"] != 3 or meta["manifest_sha256"] != manifests[split]):
            raise ValueError(f"{method} 的 {split} 清单、权重或 RANSAC 阈值不一致")
    test = metrics[method]["test"]
    if test["coverage"]["n_pred"] != 1605 or test["coverage"]["missing"] or test["coverage"]["unknown"]:
        raise ValueError(f"{method} 的正式 Test 覆盖不完整")
    scores = [100 * test["summary"][key] for key in METRICS]
    return best["step"], 100 * best["summary"]["inlier_mean"], scores


def main():
    metrics = {run: read(run / "metrics.json")["methods"] for run in (PARENT, RUN)}
    manifests = {
        split: read(PARENT / "preds" / "c16_f8" / f"{split}.meta.json")["manifest_sha256"]
        for split in ("val", "test")
    }
    auc5 = {}
    for seed in range(3):
        for group in GROUPS:
            method = group if seed == 0 else f"{group}__seed{seed}"
            run = PARENT if group == "c16_f8" else RUN
            step, val, scores = selected_result(run, method, metrics[run], manifests)
            auc5[seed, group] = scores[1]
            columns = " | ".join(f"{v:.3f}" for v in scores)
            print(f"| {seed} | {group} | {step} | {val:.3f} | {columns} |")

    print("\n| AUC@5（%） | 种子 0 | 种子 1 | 种子 2 | 三种子均值 |")
    print("|---|---:|---:|---:|---:|")
    for group in GROUPS:
        values = [auc5[s, group] for s in range(3)]
        print("|", group, "|", " | ".join(f"{v:.3f}" for v in (*values, mean(values))), "|")

    print("\n| AUC@5 差（百分点） | 种子 0 | 种子 1 | 种子 2 | 配对差均值 |")
    print("|---|---:|---:|---:|---:|")
    for group in GROUPS[1:]:
        diffs = [auc5[s, group] - auc5[s, "c16_f8"] for s in range(3)]
        print_diff(f"{group} 减完整方法", diffs)
    on = [auc5[s, "c16_f8"] - auc5[s, "no_geo"] for s in range(3)]
    off = [auc5[s, "no_erase"] - auc5[s, "no_aug"] for s in range(3)]
    print_diff("擦除开启时的几何收益", on)
    print_diff("擦除关闭时的几何收益", off)
    print_diff("交互差（开启擦除减关闭擦除）", [a - b for a, b in zip(on, off)])


def print_diff(label, differences):
    print("|", label, "|", " | ".join(f"{v:+.3f}" for v in (*differences, mean(differences))), "|")


if __name__ == "__main__":
    main()
