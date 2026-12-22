"""Visualize the DCFlow translator, direct RoMa output and actual training geometry."""

import argparse
import math
from copy import deepcopy

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cmrw_followup import examples, images, read, require_gpu, save
import dcflow
from dcflow_followup import DEST, STEPS, WEIGHTS, begin, context, translator, weights_path
from geometry import grid, inside, project, sample, synthetic_affine, warp
from moonlib.data_version import manifest_sha256, sha256
from train import RUN, Model, PairSet, batches
from validate import image_tensor
from workbench import launch

POINTS = ("#f8d44e", "#63dbef", "#f49cce", "#a7e76c")
PREDICTED, SUPERVISION = "#fd805f", "#66def3"
BRANCHES = {
    "optical-synthetic": ("Translated optical", "Translated affine optical"),
    "sar-synthetic": ("SAR", "Affine SAR"),
    "sar-translated": ("SAR", "Translated optical"),
    "translated-sar": ("Translated optical", "SAR"),
}


def image(tensor):
    return tensor[0, 0].detach().float().cpu().numpy()


def to_px(points, tensor):
    return (points + 1) * points.new_tensor(tensor.shape[-2:][::-1]) / 2


def as_grid(points, tensor):
    return torch.as_tensor(points, device=tensor.device, dtype=torch.float32) / tensor.new_tensor(
        tensor.shape[-2:][::-1]) * 2 - 1


def flow_at(flow, query):
    return sample(flow, query.reshape(1, 1, -1, 2), padding="border")[0, :, 0].T


def display(axis, array, title=None):
    h, w = array.shape
    if title:
        axis.set_title(title, fontsize=10)
    axis.imshow(array, vmin=0, vmax=1, extent=(0, w, h, 0),
                cmap=matplotlib.colormaps["gray"].with_extremes(bad="#ae5146"))
    axis.set_axis_off()


def aligned(source, target, flow):
    mapping = flow.permute(0, 2, 3, 1).float()
    if mapping.shape[1:3] != source.shape[-2:]:
        mapping = sample(flow, grid(*source.shape[-2:], source)[None], padding="border").permute(0, 2, 3, 1)
    result = image(sample(target, mapping)).copy()
    result[~inside(mapping)[0].cpu().numpy()] = np.nan
    return result


def phase(step):
    return "Random U-Net" if step == 0 else "Decoupled" if step <= 10000 else "Joint"


def model_at(cfg, checkpoint, weights_root, *, training=False):
    config = deepcopy(cfg)
    config["model"]["init"] = str(checkpoint)
    model = Model(config, str(weights_root))
    if not training:
        model.model.eval()
    return model


def panel_sample(model, left, right, query, truth):
    require_gpu()
    flow = model.forward(left, right)[1]["flow"].float()
    target = flow_at(flow, query)
    if not torch.isfinite(flow).all():
        raise ValueError("RoMa finest flow is non-finite")
    truth_px, target_px = (to_px(v, right) for v in (truth, target))
    errors = (target_px - truth_px).norm(dim=-1)
    valid = inside(query) & inside(truth)
    return dict(source=to_px(query, left).tolist(), truth=truth_px.tolist(), prediction=target_px.tolist(),
                prediction_in_frame=inside(target).tolist(), valid_query=valid.tolist(),
                error_px=[float(e) if bool(ok) else None for e, ok in zip(errors, valid)],
                mean_error_px=float(errors[valid].mean()), flow_shape=list(flow.shape),
                panels=(image(left), image(right), aligned(left, right, flow)))


def calc_examples(cfg, inference, data, ds, pairs, weights):
    selected = examples(ds, pairs)
    records = {pair: {"translation": [], "branches": {name: [] for name in BRANCHES}, "affines": {}}
               for _, pair, _ in selected}
    for step, checkpoint in weights.items():
        model = model_at(cfg, checkpoint, WEIGHTS)
        translate = translator(checkpoint, cfg)
        for index, pair, (cp_opt, cp_sar) in selected:
            opt, sar = images(data, pair, inference)
            record = records[pair]
            raw = torch.from_numpy(opt)[None, None].cuda()
            record["translation"].append((step, opt, image(translate(raw)), sar))
            a, b = image_tensor(opt, model), image_tensor(sar, model)
            translated = translate(a)
            rng = np.random.default_rng([cfg["run"]["val_seed"], index])
            # Queries are fixed ideal pixel locations on the original patch and
            # represented here in normalized training-grid coordinates.
            queries = as_grid([[140, 140], [340, 150], [154, 332], [332, 344]], raw)
            for branch, source, convert in (("optical-synthetic", a, translate), ("sar-synthetic", b, lambda x: x)):
                affine = synthetic_affine(rng, source, cfg["method"])
                target = warp(source, torch.linalg.inv(affine))
                reading = panel_sample(model, convert(source), convert(target), queries, project(affine, queries))
                record["affines"][branch] = affine.tolist()
                record["branches"][branch].append(dict(step=step, **reading))
            optical, radar = as_grid(cp_opt, raw), as_grid(cp_sar, raw)
            for branch, left, right, query, truth in (
                    ("sar-translated", b, translated, radar, optical),
                    ("translated-sar", translated, b, optical, radar)):
                record["branches"][branch].append(dict(step=step, **panel_sample(model, left, right, query, truth)))
        del model, translate
        print(f"Test example forwards ready at {step}", flush=True)
    return records


def mark(axis, point, color, symbol, *, size=29):
    axis.scatter(*point, c=color, marker=symbol, s=size, linewidths=0.9,
                 edgecolors=None if symbol in ("x", "+") else "black", zorder=5)


def render_examples(records):
    metadata = []
    pairs = list(records)
    steps = [row[0] for row in records[pairs[0]]["translation"]]
    fig, axes = plt.subplots(len(pairs), len(steps) + 2, figsize=(15, 4.9), squeeze=False, layout="constrained")
    fig.suptitle("DCFlow U-Net outputs on fixed Test pairs · grayscale [0, 1]", fontsize=16)
    for i, pair in enumerate(pairs):
        tape = records[pair]["translation"]
        panels = [(tape[0][1], f"Optical\n{pair}"), *((raw, f"{step:,}\n{phase(step)}") for step, _, raw, _ in tape),
                  (tape[0][3], "Original SAR")]
        for axis, (pixels, title) in zip(axes[i], panels):
            display(axis, pixels, title)
    fig.savefig(DEST / "translation.jpg", dpi=155, facecolor="white")
    plt.close(fig)

    for pair, record in records.items():
        for branch, rows in record["branches"].items():
            fig, axes = plt.subplots(3, len(rows), figsize=(13, 8.4), squeeze=False, layout="constrained")
            fig.suptitle(f"{pair} · {branch} · finest-scale RoMa before RANSAC", fontsize=15)
            for i, row in enumerate(rows):
                source, target, sampled = row["panels"]
                left, right, warped = axes[:, i]
                display(left, source, f"{row['step']:,} · {phase(row['step'])}\nA: {BRANCHES[branch][0]}")
                display(right, target, f"B: {BRANCHES[branch][1]}")
                out = sum(not okay for okay in row["prediction_in_frame"])
                display(warped, sampled, f"B sampled onto A · mean {row['mean_error_px']:.2f} px\n{out} queries out of frame")
                for j, (query, truth, prediction, err, in_frame) in enumerate(zip(
                        row["source"], row["truth"], row["prediction"], row["error_px"], row["prediction_in_frame"]), 1):
                    color = POINTS[j - 1]
                    mark(left, query, color, "o")
                    mark(warped, query, color, "o" if in_frame else "X")
                    mark(right, truth, color, "o")
                    if in_frame:
                        mark(right, prediction, color, "x")
                    right.annotate("", xy=np.clip(prediction, 1, np.array(target.shape[::-1]) - 1), xytext=truth,
                                   arrowprops=dict(arrowstyle="->", color=color, lw=1.3))
                    label = "invalid GT" if err is None else f"{err:.1f} px" + (" / out" if not in_frame else "")
                    warped.annotate(f"{j} · {label}", query, xytext=(4, 5), textcoords="offset points", fontsize=7,
                                    color=color, bbox=dict(facecolor="#191d22", edgecolor="none", alpha=0.76, pad=1.5))
            fig.supxlabel("Circles: A queries and ground truth in B · Crosses / arrows: prediction in B · Brick red: outside B",
                          fontsize=10)
            name = f"{pair.replace('/', '-')}-{branch}.jpg"
            fig.savefig(DEST / name, dpi=155, facecolor="white")
            plt.close(fig)
            metadata.append(dict(pair=pair, branch=branch, file=name, affine=record["affines"].get(branch),
                                 rows=[{k: v for k, v in row.items() if k != "panels"} for row in rows]))
    save(DEST / "example-readings.json", dict(coordinates="560x560 corner-origin pixels, pixel centers at i+0.5",
         settings="Original training forward at scale 1; cross-modal GT from Test checkpoints, scaled from 512",
         synthetic_sampling="numpy.default_rng([val_seed, index in Test manifest]); optical then SAR",
         mean="In-frame source and true target queries. Out-of-frame finite predictions count towards error.", examples=metadata))


def render_replay(pair, views, coords, valid, norm, matrix):
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
    fig.suptitle(f"Affine consistency · Train {pair} · update 10,001 from 10,000 weights", fontsize=17)
    for ax, (title, pixels) in zip(axes.flat, views):
        display(ax, pixels, title)
    q, p, match, target, output = coords
    mark(axes[0, 1], p, SUPERVISION, "o", size=95)
    mark(axes[0, 2], match, SUPERVISION, "o", size=95)
    mark(axes[1, 1], q, SUPERVISION, "o", size=95)
    mark(axes[1, 2], output, PREDICTED, "x", size=125)
    mark(axes[1, 2], target, SUPERVISION, "+", size=125)
    axes[1, 2].text(0.04, 0.93, f"Residual: {norm:.2f} px", transform=axes[1, 2].transAxes, color="#fff8db",
                    fontsize=9, bbox=dict(facecolor="#24262b", alpha=0.82))
    axes[1, 2].plot(*np.stack((output, target)).T, color="#fff8db", linewidth=1.7)
    mark(axes[2, 2], q, SUPERVISION, "o", size=95)
    for ax, pt, label in ((axes[1, 1], q, "1. q"), (axes[0, 1], p, "2. p = T⁻¹(q)"),
                          (axes[0, 2], match, "3. m = f(p)"), (axes[1, 2], target, "4. T(m)")):
        ax.annotate(label, pt, xytext=(-4, 12), textcoords="offset points", fontsize=10, color=SUPERVISION,
                    bbox=dict(facecolor="#171d24", edgecolor="none", alpha=0.85))
    axes[1, 2].legend(handles=[Line2D([], [], color=PREDICTED, marker="x", linestyle="", label="New prediction"),
                              Line2D([], [], color=SUPERVISION, marker="+", linestyle="", label="Stop-gradient target")],
                      loc="lower right", fontsize=8)
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    dx, dy = matrix[:2, 2] * 256
    fig.supxlabel(f"q → p → m → T(m). Valid area = {valid:.1%}. "
                  f"T: {angle:+.2f}°, scale {scale:.4f}, shift ({dx:+.2f}, {dy:+.2f}) px on 512 grid", fontsize=10)
    fig.savefig(DEST / "consistency.png", dpi=160, facecolor="white")
    plt.close(fig)


def replay(cfg, root, checkpoint, digest):
    update, sample_index = 10001, 0
    original_val = read(RUN / "extra/data/dcflow-validation.json")
    if original_val["switches"][0]["after_step"] != update - 1:
        raise ValueError("Unexpected original phase boundary")
    model = model_at(cfg, checkpoint, WEIGHTS, training=True)
    translate = translator(checkpoint, cfg, training=True)
    perceptual = dcflow.Perceptual(cfg["method"]["vgg_layers"]).cuda().eval()
    dataset = PairSet(root, "train", model.resize, **model.input)
    if manifest_sha256(dataset.pairs) != original_val["train_manifest_sha256"]:
        raise ValueError("Training manifest differs from E72")
    batch = next(batches(dataset, {**cfg["run"], "workers": 0}, update - 1))
    pair = batch["pair"][sample_index]
    opt, sar = [batch[key][sample_index:sample_index + 1].cuda() for key in ("image0", "image1")]
    seed = [cfg["run"]["seed"], update, sample_index]
    settings = cfg["method"]
    rng = np.random.default_rng(seed)
    # The first two draws are consumed by optical and SAR synthetic losses.
    matrices = [synthetic_affine(rng, sar, settings) for _ in range(3)]
    matrix = matrices[-1]
    inverse = torch.linalg.inv(matrix)
    passes = []

    def predict(source, target):
        require_gpu()
        outputs = model.forward(source, target)
        passes.append((source, target, outputs[1]["flow"].float().detach()))
        return outputs

    losses = {key: float(value) for _, log in dcflow.losses(predict, model.params, translate, perceptual, opt, sar,
              np.random.default_rng(seed), 2, settings) for key, value in log.items()}
    if len(passes) != 5:
        raise ValueError("Expected two synthetic, appearance, unaugmented and augmented forwards")
    _, translated, baseline = passes[-2]
    aug_sar, aug_translated, updated = passes[-1]
    aug_opt = warp(opt, inverse)
    torch.testing.assert_close(aug_sar, warp(sar, inverse))
    coordinates = grid(*updated.shape[-2:], updated)
    targets, valid = dcflow.consistency_target(baseline, matrix, inverse)(coordinates)
    if not torch.isfinite(updated).all() or not valid.any():
        raise ValueError("Invalid consistency replay")
    # Choose an actual finest-scale training pixel near the center with a
    # visible residual, both destinations in-frame and a finite target.
    prediction_grid = updated[0].permute(1, 2, 0)
    residual_grid = (prediction_grid - targets).norm(dim=-1) * 256
    candidates = valid & inside(prediction_grid) & (coordinates.abs() < 0.60).all(-1)
    if not candidates.any():
        raise ValueError("No interior consistency query with both destinations visible")
    residues = residual_grid[candidates]
    typical = torch.quantile(residues, 0.90)
    choice = (residues - typical).abs().argmin()
    query = coordinates[candidates][choice]
    orig = project(inverse, query)
    match = flow_at(baseline, orig[None])[0]
    target = project(matrix, match)
    torch.testing.assert_close(target, targets[candidates][choice])
    predicted = prediction_grid[candidates][choice]
    points = (query, orig, match, target, predicted)
    pixels = np.array([to_px(point, sar).tolist() for point in points])
    norm = float(np.linalg.norm(pixels[3] - pixels[4]))
    mask_fraction = float(valid.float().mean())
    views = (
        ("Original optical", image(opt)), ("Original SAR · p", image(sar)),
        ("Original U-Net output · m", image(translated)),
        ("T applied to optical", image(aug_opt)), ("T applied to SAR · q", image(aug_sar)),
        ("U-Net of augmented optical", image(aug_translated)),
        ("Original prediction · target sampled onto SAR", aligned(sar, translated, baseline)),
        ("Augmented prediction · target sampled onto T(SAR)", aligned(aug_sar, aug_translated, updated)),
        ("Valid supervision on T(SAR) · white", valid.cpu().numpy()),
    )
    render_replay(pair, views, pixels, mask_fraction, norm, matrix.cpu().numpy())
    names = ("query_augmented_sar", "inverse_query_original_sar", "match_original_translation",
             "stop_gradient_target_augmented_translation", "prediction_augmented_translation")
    save(DEST / "consistency-replay.json", dict(pair=pair, update=update, stage=2, weights_step=update - 1,
         weights_sha256=digest, train_manifest_sha256=original_val["train_manifest_sha256"],
         sample_index=sample_index, rng_seed=seed, affine_normalized=matrix.tolist(),
         inverse_affine_normalized=inverse.tolist(), preceding_synthetic_affines=[m.tolist() for m in matrices[:2]],
         rotation_degrees=math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))),
         scale=math.hypot(float(matrix[0, 0]), float(matrix[1, 0])), shift_px_512=(matrix[:2, 2] * 256).tolist(),
         grid_shape=list(sar.shape[-2:]), flow_shape=list(updated.shape[-2:]),
         points_normalized={name: point.tolist() for name, point in zip(names, points)},
         points_px_560=dict(zip(names, pixels.tolist())), valid_mask_fraction=mask_fraction, query_valid=True,
         residual_px_560=(pixels[4] - pixels[3]).tolist(), residual_euclidean_px_560=norm,
         residual_l1_px_512=float((predicted - target).abs().sum() * 256), losses_raw=losses,
         query_rule="Closest to 90th percentile residual among central valid actual scale-1 pixels with prediction in frame",
         modes="Training RoMa and U-Net modes; single forward replay in original call order; weights loaded before update; no optimizer step"))
    return pair


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    replay_only = parser.parse_args().replay_only
    _, cfg, inference, root, data, ds, pairs, manifest = context()
    weights = {step: weights_path(str(step), inference) for step in STEPS}
    weights = {step: path for step, path in weights.items() if path.is_file()}
    torch.set_num_threads(2)
    torch.manual_seed(cfg["run"]["seed"])
    torch.empty(1, device="cuda")
    require_gpu()
    DEST.mkdir(parents=True, exist_ok=True)
    record = "dcflow_341_replay" if replay_only else "dcflow_341_views"
    begin(record, cfg, inference, data=str(root), manifest_sha256=manifest,
          weights={step: str(path) for step, path in weights.items()}, gpu_model=torch.cuda.get_device_name(0))
    try:
        pair = replay(cfg, root, weights[10000], sha256(weights[10000]))
        if not replay_only:
            render_examples(calc_examples(cfg, inference, data, ds, pairs, weights))
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", complete=True, train_pair=pair)


if __name__ == "__main__":
    main()
