"""Replay the inputs and the forward outputs of one E72 CMRW training sample."""

import sys
from copy import deepcopy
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cmrw
from cmrw_followup import ORIGINAL, read
from geometry import inside, sample
from train import REPO, RUN, Model, PairSet, batches, exclusive_gpu, report
from moonlib.data_version import manifest_sha256, required_root, sha256
from workbench import launch

STEP = 8001
WEIGHT_STEP = STEP - 1
STAGE = 2
SAMPLE_INDEX = 0
RECORD = "cmrw_training_views"
DEST = RUN / "extra" / "cmrw-training"
CHAINS = (
    ("Optical cycle", ("Optical A", "Optical M", "Optical B")),
    ("SAR cycle", ("SAR A", "SAR M", "SAR B")),
    ("Optical-SAR cycle", ("Optical A", "SAR A", "Optical B")),
    ("SAR-optical cycle", ("SAR A", "Optical A", "SAR B")),
)
CALLS = [(a, b) for _, (a, m, b) in CHAINS for a, b in ((a, m), (m, b))]


def image(tensor):
    return tensor[0, 0].detach().float().cpu().numpy()


def show(axis, pixels, label=None):
    cmap = matplotlib.colormaps["gray"].with_extremes(bad="#9e4b3e")
    axis.imshow(pixels, cmap=cmap, vmin=0, vmax=1)
    if label:
        axis.set_title(label, fontsize=10)
    axis.set_axis_off()


def save_inputs(pair, base, views):
    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.7), layout="constrained")
    fig.suptitle(f"CMRW training inputs · update {STEP:,} · {pair}", fontsize=15)
    for index, modality in enumerate(("Optical", "SAR")):
        show(axes[index, 0], base[index], f"{modality} · before crop")
        for axis, view in zip(axes[index, 1:], ("A", "M", "B")):
            name = f"{modality} {view}"
            show(axis, views[name], name)
    fig.supxlabel("A: start crop    M: intermediate crop for same-modality cycles    B: end crop", fontsize=10)
    fig.savefig(DEST / "training-inputs.png", dpi=150, facecolor="white")
    plt.close(fig)


def save_outputs(pair, views, passes):
    fig = plt.figure(figsize=(15.6, 10.9), layout="constrained")
    figures = fig.subfigures(4, 2, wspace=0.07, hspace=0.05)
    fig.suptitle(f"CMRW training forwards · update {STEP:,} · {pair}", fontsize=18)
    for row, (description, _) in enumerate(CHAINS):
        for hop, panel in enumerate(figures[row]):
            result = passes[2 * row + hop]
            left, right = result["source"], result["target"]
            panel.suptitle(f"{description} · pass {hop + 1}", fontsize=11)
            axes = panel.subplots(1, 3)
            show(axes[0], views[left], f"Input 1 · {left}")
            show(axes[1], views[right], f"Input 2 · {right}")
            show(axes[2], result["output"], "Input 2 warped to input 1")
    fig.supxlabel("Warped images sample the target using RoMa's finest-scale predicted coordinates. Red: outside target.",
                  fontsize=10)
    fig.savefig(DEST / "training-forwards.png", dpi=150, facecolor="white")
    plt.close(fig)


@torch.no_grad()
def replay(cfg, root, checkpoint, expected_train):
    torch.set_num_threads(2)
    torch.manual_seed(cfg["run"]["seed"])
    torch.empty(1, device="cuda")
    if not exclusive_gpu():
        raise RuntimeError("Selected GPU has another compute process")
    cfg = deepcopy(cfg)
    cfg["model"]["init"] = str(checkpoint)
    model = Model(cfg, str(ORIGINAL.parents[2] / "weights"))
    dataset = PairSet(root, "train", model.resize, **model.input)
    if manifest_sha256(dataset.pairs) != expected_train:
        raise ValueError("Training manifest differs from the original run")
    # The original rank 0 received the first sample of the global batch.
    batch = next(batches(dataset, {**cfg["run"], "workers": 0}, WEIGHT_STEP))
    pair = batch["pair"][SAMPLE_INDEX]
    optical, sar = [batch[key][SAMPLE_INDEX:SAMPLE_INDEX + 1].cuda() for key in ("image0", "image1")]
    rng = np.random.default_rng([cfg["run"]["seed"], STEP, SAMPLE_INDEX])
    views, passes = {}, []

    def predict(source, target):
        left, right = CALLS[len(passes)]
        for name, value in ((left, source), (right, target)):
            pixels = image(value)
            if name in views and not np.array_equal(views[name], pixels):
                raise ValueError(f"Inconsistent appearance for training crop {name}")
            views[name] = pixels
        if not exclusive_gpu():
            raise RuntimeError("Selected GPU gained another compute process")
        outputs = model.forward(source, target)
        flow = outputs[1]["flow"].permute(0, 2, 3, 1)
        finite = torch.isfinite(flow).all(dim=-1)
        if not finite.all():
            raise ValueError(f"Non-finite flow for {left} -> {right}")
        valid = inside(flow)
        warped = image(sample(target, flow)).copy()
        warped[~valid[0].cpu().numpy()] = np.nan
        passes.append(dict(source=left, target=right, output=warped,
                           flow_shape=list(outputs[1]["flow"].shape),
                           in_bounds=float(valid.float().mean())))
        return outputs

    for _ in cmrw.losses(predict, optical, sar, rng, STAGE, 0.0, cfg["method"]):
        pass
    if len(passes) != len(CALLS) or len(views) != 6:
        raise ValueError("Unexpected number of training calls or crops")
    DEST.mkdir(parents=True, exist_ok=True)
    save_inputs(pair, (image(optical), image(sar)), views)
    save_outputs(pair, views, passes)
    return dict(pair=pair, split="train", update=STEP, stage=STAGE, sample_index=SAMPLE_INDEX,
                weights_step=WEIGHT_STEP, train_manifest_sha256=expected_train,
                passes=[{k: v for k, v in p.items() if k != "output"} for p in passes])


def main():
    original_run = read(ORIGINAL / "launch" / "cmrw.json")[-1]
    original_val = read(ORIGINAL / "extra" / "data" / "cmrw-validation.json")
    checkpoint = ORIGINAL / "ckpt" / "cmrw" / f"ckpt_{WEIGHT_STEP}.pt"
    weights_hash = sha256(checkpoint)
    test_record = read(ORIGINAL / "launch" / f"cmrw_335_s{WEIGHT_STEP}.json")[-1]
    if weights_hash != test_record["weights_sha256"] or original_val["switches"][0]["after_step"] != WEIGHT_STEP:
        raise ValueError("Original checkpoint or stage boundary differs from E72")
    cfg = original_run["args"]
    root = required_root("v2")
    launch.begin(RUN, RECORD, [sys.executable, *sys.argv], entry=Path(__file__).resolve().relative_to(REPO).as_posix(),
                 config_file="runs/E72/configs/cmrw.toml", args={**cfg, "model": {**cfg["model"], "init": str(checkpoint)}},
                 config=original_run["config"], data=str(root), step=STEP, weights_sha256=weights_hash)
    try:
        result = replay(cfg, root, checkpoint, original_val["train_manifest_sha256"])
        report(DEST / "training-replay.json", {**result, "weights_sha256": weights_hash})
    except BaseException as error:
        launch.end(RUN, RECORD, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, RECORD, "ok", complete=True, pair=result["pair"], passes=len(CALLS))


if __name__ == "__main__":
    main()
