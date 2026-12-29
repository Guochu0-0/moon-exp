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
NAMES = {"anymatch": "未微调 AnyMatch-RoMa", "cmrw": "+ CMRW", "dcflow": "+ DCFlow"}
TEST_METRICS = ("auc@3", "auc@5", "auc@10", "sr@3", "sr@5", "sr@10")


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


def write_notes(result):
    baseline = result["anymatch"]["test"]["auc@5"]
    comparison = []
    for method in METHODS:
        delta = 100 * (result[method]["test"]["auc@5"] - baseline)
        name = method.upper()
        if abs(delta) < 0.005:
            comparison.append(f"{name} 的 Test AUC@5 与未微调权重相差不足 0.005 个百分点")
        else:
            change = "高" if delta > 0 else "低"
            comparison.append(f"{name} 的 Test AUC@5 比未微调权重{change} {abs(delta):.2f} 个百分点")
    finding = "，".join(comparison) + "。"
    rows = []
    for method, record in result.items():
        values = [NAMES[method], f'{record["step"]:,}', f'{record["val_inlier_mean"]:.2%}']
        values.extend(f'{record["test"][metric]:.2%}' for metric in TEST_METRICS)
        rows.append("| " + " | ".join(values) + " |")
    table = "\n".join(rows)
    runtime = "\n".join(
        f'| {method.upper()} | {result[method]["updates"]:,} | {result[method]["training_seconds"] / 3600:.2f} |'
        for method in METHODS
    )
    notes = f"""# 使用 CMRW 和 DCFlow 的一致性损失微调 RoMa

**摘要**

我们在 Moon-v2 上从同一份 AnyMatch-RoMa 公开权重出发，分别只用跨模态循环一致性和几何变换一致性微调。两组各按无标注验证集的平均内点率选择一个权重，再在有人工检查点的合并测试集上评估。{finding}

**引言**

E72 分别考察过 CMRW 的多阶段回环训练和 DCFlow 含图像翻译、合成监督的训练。本实验比较两种一致性损失各自单独用于微调时的配准表现。

**方法**

*训练。* 两组使用相同的 6,909 对无标注训练影像、采样顺序和种子 0。光学除以 255，SAR 逐图做 min-max 归一化。训练输入为 560×560，冻结 DINOv2 和 BN 统计量，关闭 LoRA，更新 VGG 和完整 decoder。AdamW 的权重衰减为 0.01，主学习率为 1e-5，VGG 和 Refiner 为 4.7e-6，前 125 步线性 warmup 后恒定。每组计划 8,000 步，有效 batch 为 4。

*已知变换。* 在 512×512 原网格中心采样 ±20° 旋转和 0.8–1.2 等比缩放，平移均匀采自半径 128 px 的圆盘。变换使用双线性插值，图外补零。

*CMRW。* 两个跨模态回环都回到起始模态的变换图。粗级对 40×40 查询和 64×64 锚点计算双跳概率，仅计算双线性软标签覆盖的回环概率。五级 Refiner 保留 40、70、140、280 和 560 的原生边长，以各级绝对坐标场和鲁棒误差监督回环，两跳均回传梯度。六级与两个方向各自等权。

*DCFlow。* 对 SAR → 光学贴对，先用当前模型预测原图对的最终坐标场并停止该分支梯度。然后将同一个已知变换应用到两幅图，用逆变换查询原图预测再变换回新网格作为目标。六级各自排除无效位置，在原图像素单位下舍去误差最大的 20% 后取平均，再对六级等权。

*选权重与测试。* 两组各评估第 250 至 8,000 步的 32 份存档。在 980 对固定无标注 Val 上用 3 px RANSAC 拟合仿射，按逐对内点率的等权均值选最高分，同分取较早一步，零匹配记 0。公开权重用作第 0 步对照。正式 Test 使用同一份合并清单中的 1,605 对有人工检查点的图像。

**结果**

*入选权重与测试表现。* {finding}

| 方法 | 选中步数 | Val 平均内点率 | Test AUC@3 | AUC@5 | AUC@10 | Test SR@3 | SR@5 | SR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

表 1　公开权重与两种一致性微调在同一测试清单上的表现。

| 训练方法 | 实际成功更新 | 训练耗时（小时） |
|---|---:|---:|
{runtime}

表 2　训练耗时为各成功训练分段的墙钟时间之和。

![](extra/losses.png)

图 1　每步总损失、Global Matcher 损失和五级 Refiner 损失。

![](extra/validation.png)

图 2　固定 Val 平均内点率。标记点为两组送入正式 Test 的存档。

**讨论**

这组结果覆盖种子 0 和给定的变换范围。验证集内点率用于选权重，测试集人工检查点用于衡量配准误差，两组对照使用同一评测协议。
"""
    (RUN / "notes.md").write_text(notes, encoding="utf-8", newline="\n")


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
    write_notes(result)


if __name__ == "__main__":
    main()
