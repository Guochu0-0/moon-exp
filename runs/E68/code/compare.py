"""核对 E68 与 E62 的成对结果，输出 Test 指标及逐尺度训练诊断。"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


METRICS = ("auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10")
LEVELS = ("coarse", "16", "8", "4", "2", "1")
BINS = tuple(f"win_bin{i}" for i in range(10))
COUNTS = ("groups", "tied", "skipped", "win_zero", "win_below0", "win_above1", *BINS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_training(run, method, diagnostics):
    launch = read_json(run / "launch" / f"{method}.json")[-1]
    if launch["status"] != "ok" or launch["phase"] != "train":
        raise ValueError(f"{run.name}/{method} 缺少成功的独立训练记录")
    args = launch["args"]
    planned = args["optim"]["steps"]
    stages = {level: dict.fromkeys(COUNTS, 0.0) for level in LEVELS} if diagnostics else {}
    updates, scale, steps = 0, 65536.0, 0
    with (run / "ckpt" / method / "log.jsonl").open(encoding="utf-8") as log:
        for steps, line in enumerate(log, start=1):
            row = json.loads(line)
            if row["step"] != steps:
                raise ValueError(f"{run.name}/{method} 日志第 {steps} 行跳步或重复")
            if "lr" in row:
                next_scale = row.get("scale", scale)
                updates += next_scale >= scale
                scale = next_scale
            for level, totals in stages.items():
                for key in totals:
                    # 训练日志每项先在四个 rank 上取平均，按有效 batch 还原计数。
                    totals[key] += row[f"rft_{level}_{key}"]
    if steps != planned:
        raise ValueError(f"{run.name}/{method} 记录了 {steps}/{planned} 个计划步")
    factor = args["run"]["ddp"] * args["optim"]["batch"]
    stages = {level: {key: round(value * factor) for key, value in totals.items()}
              for level, totals in stages.items()}
    for level, totals in stages.items():
        active = sum(totals[key] for key in (*BINS, "win_below0", "win_above1"))
        if totals["groups"] != totals["skipped"] + active or totals["tied"] > totals["skipped"]:
            raise ValueError(f"{run.name}/{method} 尺度 {level} 的组计数不一致")
        totals["skip_fraction"] = totals["skipped"] / totals["groups"]
        totals["tie_fraction"] = totals["tied"] / totals["groups"]
    elapsed = datetime.strptime(launch["end"], "%Y-%m-%d %H:%M:%S %z") - datetime.strptime(
        launch["start"], "%Y-%m-%d %H:%M:%S %z")
    return {"planned_steps": planned, "effective_updates": updates,
            "training_seconds": int(elapsed.total_seconds()), "training_host": launch["host"],
            "training_gpus": launch["cuda_visible_devices"], "reward_counts": stages}


def read_evaluation(run, method, metrics, steps, save_every):
    launch = read_json(run / "launch" / f"{method}_eval.json")[-1]
    if launch["status"] != "ok":
        raise ValueError(f"{run.name}/{method} 缺少成功的评测记录")
    peak = read_json(run / "sweep" / method / "peak.json")
    candidates = peak["candidates"]
    expected_steps = list(range(save_every, steps + 1, save_every))
    if [row["step"] for row in candidates] != expected_steps or any(
        row.get("summary", {}).get("n") != 980
        or row["summary"]["inlier_mean"] is None
        or row["summary"]["execution_errors"]
        or row["coverage"]["missing"]
        for row in candidates
    ):
        raise ValueError(f"{run.name}/{method} 的 Val 候选不完整")
    best = max(candidates, key=lambda row: (row["summary"]["inlier_mean"], -row["step"]))
    if peak["step"] != best["step"] or peak["val"] != best["summary"]:
        raise ValueError(f"{run.name}/{method} 入选存档与 Val 排序不符")
    test = metrics["methods"][method]["test"]
    if test["coverage"]["n_pred"] != 1605 or test["coverage"]["missing"] or test["coverage"]["unknown"]:
        raise ValueError(f"{run.name}/{method} 的正式 Test 覆盖不完整")
    val_meta, test_meta = (read_json(run / "preds" / method / f"{split}.meta.json")
                           for split in ("val", "test"))
    if any(meta["step"] != best["step"] or meta["weights_sha256"] != peak["weights_sha256"]
           or meta["ransac_px"] != 3.0 or meta["data_version"] != "v2" for meta in (val_meta, test_meta)):
        raise ValueError(f"{run.name}/{method} 的预测来源与入选存档或协议不符")
    return {"selected_step": best["step"], "val_inlier_mean": best["summary"]["inlier_mean"],
            "val_manifest": val_meta["manifest_sha256"], "test_manifest": test_meta["manifest_sha256"],
            "test": {key: test["summary"][key] for key in METRICS}}


def main():
    rft = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="归档 E62 训练日志的目录")
    reference = parser.parse_args().reference
    metrics = {run: read_json(run / "metrics.json") for run in (reference, rft)}
    if metrics[rft]["protocol"] != metrics[reference]["protocol"]:
        raise ValueError("两个实验的正式 Test 评分协议不一致")
    pairs = []
    for seed, suffix in enumerate(("", "__seed1", "__seed2")):
        results = {}
        for run, name, kind in ((reference, "c16_f8", "RLOO"), (rft, "main", "RFT")):
            method = name + suffix
            training = read_training(run, method, diagnostics=run == rft)
            evaluation = read_evaluation(run, method, metrics[run], training["planned_steps"], save_every=250)
            results[kind] = {"run": run.name, "method": method, **training, **evaluation}
        rloo, rejection = results["RLOO"], results["RFT"]
        for key in ("val_manifest", "test_manifest"):
            if rloo[key] != rejection[key]:
                raise ValueError(f"种子 {seed} 的 {key} 不一致")
        pairs.append({"seed": seed, **results, "auc@5_difference": rloo["test"]["auc@5"] - rejection["test"]["auc@5"]})
    print(json.dumps({"pairs": pairs, "mean_auc@5_difference": mean(row["auc@5_difference"] for row in pairs)},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
