"""核对 E62 三个种子的记录，并输出结果表和配对差值表。"""

import argparse
import json
from datetime import datetime
from pathlib import Path


METHODS = ("c8_f8", "c16_f8", "c8_f16", "c16_f16")
TEST_METRICS = ("auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10")
STEPS = list(range(250, 8001, 250))
TIMESTAMP = "%Y-%m-%d %H:%M:%S %z"
AMP_INITIAL_SCALE = 65536.0
CONTRASTS = (
    ("细级 8，粗级 8→16", (-1, 1, 0, 0)),
    ("细级 16，粗级 8→16", (0, 0, -1, 1)),
    ("粗级 8，细级 8→16", (-1, 0, 1, 0)),
    ("粗级 16，细级 8→16", (0, -1, 0, 1)),
    ("交互差", (1, -1, -1, 1)),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def successful_updates(log_path):
    previous_scale = AMP_INITIAL_SCALE
    updates = steps = 0
    with log_path.open(encoding="utf-8") as log:
        for steps, line in enumerate(log, start=1):
            row = json.loads(line)
            if row["step"] != steps:
                raise ValueError(f"{log_path} 在第 {steps} 行跳步或重复")
            if "lr" in row:
                scale = row["scale"]
                # GradScaler 下调缩放系数的这一步没有执行参数更新。
                updates += scale >= previous_scale
                previous_scale = scale
    if steps != 8000:
        raise ValueError(f"{log_path} 仅记录 {steps} 个计划步")
    return updates


def run_result(run, ckpt, name, metrics):
    peak = read_json(run / "sweep" / name / "peak.json")
    launch = read_json(run / "launch" / f"{name}.json")[-1]
    evaluation = read_json(run / "launch" / f"{name}_eval.json")[-1]
    candidates = peak["candidates"]
    if [row["step"] for row in candidates] != STEPS or any(
        row.get("summary", {}).get("n") != 980
        or row["summary"]["inlier_mean"] is None
        or row["coverage"]["missing"] != 0
        for row in candidates
    ):
        raise ValueError(f"{name} 的 Val 候选不完整")
    selected = max(candidates, key=lambda row: (row["summary"]["inlier_mean"], -row["step"]))
    if peak["step"] != selected["step"] or peak["val"] != selected["summary"]:
        raise ValueError(f"{name} 的入选存档与 Val 排序不一致")
    test = metrics[name]["test"]
    if test["coverage"]["n_pred"] != 1605 or test["coverage"]["missing"]:
        raise ValueError(f"{name} 的正式 Test 图对覆盖不完整")
    duration = datetime.strptime(launch["end"], TIMESTAMP) - datetime.strptime(launch["start"], TIMESTAMP)
    if launch["status"] != "ok" or evaluation["status"] != "ok":
        raise ValueError(f"{name} 的训练或评测未成功完成")
    return (
        peak["step"],
        peak["val"]["inlier_mean"],
        tuple(test["summary"][key] for key in TEST_METRICS),
        successful_updates(ckpt / name / "log.jsonl"),
        duration,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed0_run", type=Path, help="归档种子 0 训练产物的 E62 目录")
    args = parser.parse_args()
    run = Path(__file__).resolve().parents[1]
    metrics = read_json(run / "metrics.json")["methods"]

    for seed in range(3):
        ckpt = (args.seed0_run if seed == 0 else run) / "ckpt"
        rows = []
        for method in METHODS:
            name = f"{method}__seed{seed}" if seed else method
            step, val, test, updates, duration = run_result(run, ckpt, name, metrics)
            scores = " | ".join(f"{100 * score:.3f}" for score in test)
            print(f"| {seed} | `{method}` | {step:,} | {100 * val:.3f} | {scores} | {updates:,} | {duration} |")
            rows.append((*test, duration.total_seconds()))

        print()
        for contrast, weights in CONTRASTS:
            differences = [sum(weight * value for weight, value in zip(weights, column)) for column in zip(*rows)]
            scores = " | ".join(f"{100 * difference:+.3f}" for difference in differences[:-1])
            print(f"| {seed} | {contrast} | {scores} | {differences[-1]:+.0f} |")
        print()


if __name__ == "__main__":
    main()
