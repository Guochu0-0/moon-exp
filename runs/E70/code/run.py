"""Train the three CMRW phases and score the terminal model on official PSC6K."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cmrw import CMRW, cycle_nll, load_backbone, prediction_grid, training_loss
from psc6k import GRID_SIZE, THRESHOLDS, TestPairs, TrainingPairs, distances, grid_xy, warped_labels


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
CONFIG = RUN / "configs/main.toml"
CKPT = RUN / "ckpt/main"
TERMINAL = CKPT / "terminal.pt"
CHECKPOINT = CKPT / "resume.pt"
sys.path.insert(0, str(REPO))

from workbench import launch
from workbench.records import tomllib
from workbench.tbwriter import ScalarWriter


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def atomic_save(path, payload, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save(payload, temporary)
    temporary.replace(path)


def save_json(path, payload):
    atomic_save(path, payload, lambda record, output: output.write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def gpu_processes():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    result = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"], text=True, timeout=10)
    pids = set(result.split())
    if any(not pid.isdecimal() for pid in pids):
        raise RuntimeError(f"Unexpected process list for GPU {gpu}: {result!r}")
    return pids


def check_gpu(expected):
    count = len(gpu_processes())
    if count != expected:
        raise RuntimeError(f"Selected GPU has {count} compute processes, expected {expected}")


def loader(dataset, batch, workers):
    return DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                      multiprocessing_context="spawn" if workers else None)


def loss_weights(step, cfg):
    intra_steps, cross_steps, _ = cfg["steps"]
    smooth_index = step - intra_steps - cross_steps
    weight = max(0.0, min(1.0, (smooth_index - 1) / (cfg["smooth_ramp_steps"] - 1)))
    return step > intra_steps, weight


def update(model, batches, optimizer, scaler, use_cross, smooth_weight, edge_sensitivity):
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(4, device="cuda")
    for batch in batches:
        images, labels, valid = (tensor.cuda(non_blocking=True) for tensor in batch)
        with torch.autocast("cuda", dtype=torch.float16):
            values = training_loss(model, images, labels, valid, use_cross, smooth_weight, edge_sensitivity)
        scaler.scale(values[0] / len(batches)).backward()
        totals += values.detach() / len(batches)
    if not totals.isfinite().all():
        raise FloatingPointError("Non-finite training loss")
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return totals, scaler.get_scale() >= scale


def finish_update(model, batches, optimizer, scaler, schedule, edge_sensitivity):
    for attempt in range(8):
        totals, updated = update(model, batches, optimizer, scaler, *schedule, edge_sensitivity)
        if updated:
            return totals, attempt
    raise FloatingPointError("Eight FP16 gradient overflows on one optimizer update")


def save_checkpoint(model, optimizer, scaler, step, cfg, commit):
    atomic_save(CHECKPOINT, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(), "step": step, "config": cfg, "commit": commit}, torch.save)


def train(model, cfg, state, commit, deadline, details):
    options = cfg["train"]
    total = sum(options["steps"])
    completed = state["step"] if state else 0
    if completed == total:
        return completed
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["base_lr"], weight_decay=options["weight_decay"],
                                  fused=True)
    scaler = torch.cuda.amp.GradScaler(init_scale=128)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    batch, microbatch = options["batch_size"], options["microbatch_size"]
    accumulation, remainder = divmod(batch, microbatch)
    if not accumulation or remainder:
        raise ValueError("Microbatch size must evenly divide the effective batch size")
    data = TrainingPairs(cfg["data"]["root"], options["seed"], completed * batch, total * batch)
    iterator = iter(loader(data, microbatch, options["workers"]))
    log_start = time.monotonic()
    next_gpu_check = log_start
    details["start_step"] = completed
    with ScalarWriter(RUN / "tb/main/scalars", flush_every=1) as tb:
        for step in range(completed + 1, total + 1):
            if time.monotonic() >= next_gpu_check:
                check_gpu(1)
                next_gpu_check = time.monotonic() + 30
            batches = [next(iterator) for _ in range(accumulation)]
            schedule = loss_weights(step, options)
            totals, retries = finish_update(model, batches, optimizer, scaler, schedule, options["edge_sensitivity"])
            details["step"] = step
            if step == completed + 1 or step % options["log_every"] == 0:
                values = dict(zip(("loss", "intra", "cross", "smooth"), totals.tolist()))
                values.update(smooth_weight=schedule[1], gradient_overflow_retries=retries)
                tb.add_dict(values, step)
                print(json.dumps({"step": step, "elapsed_seconds": round(time.monotonic() - log_start, 1), **values}),
                      flush=True)
            timed_out = time.monotonic() >= deadline
            if timed_out or step == total or step % options["checkpoint_every"] == 0:
                save_checkpoint(model, optimizer, scaler, step, cfg, commit)
            if timed_out:
                return step
    return total


def verify_geometry():
    full = (0, 0, 256, 256)
    labels, valid = warped_labels(full, full)
    torch.testing.assert_close(labels, torch.arange(GRID_SIZE**2))
    assert valid.all()
    shifted, present = warped_labels(full, (32, 0, 256, 256))
    assert not present.reshape(GRID_SIZE, GRID_SIZE)[:, :2].any()
    assert present.reshape(GRID_SIZE, GRID_SIZE)[:, 2:].all()
    torch.testing.assert_close(shifted[present], labels[present] - 2)
    a, b = (torch.rand(2, 6, 6).softmax(dim=-1) for _ in range(2))
    indexes = torch.tensor([[2, 3, 1, 4, 5, 0], [0, 2, 3, 5, 1, 4]])
    mask = torch.tensor([[True] * 6, [True, True, True, False, False, False]])
    product = (a @ b).gather(2, indexes[:, :, None]).squeeze(-1)
    expected = torch.stack([-(p[m] + 1e-7).log().mean() for p, m in zip(product, mask)]).mean()
    torch.testing.assert_close(cycle_nll(a, b, indexes, mask), expected)

    xy = grid_xy(GRID_SIZE).reshape(-1, 2)
    identity = torch.eye(GRID_SIZE**2).unsqueeze(0)
    field = prediction_grid(identity, xy)
    points = torch.tensor([[[0.0, 255.0], [189.0, 23.0], [31.3, 50.8]]])
    errors = distances(field, points, points.round())
    torch.testing.assert_close(errors, torch.zeros_like(errors), atol=1e-4, rtol=0)
    swapped = prediction_grid(identity, xy.flip(-1))
    torch.testing.assert_close(distances(swapped, points, points.round().flip(-1)),
                               torch.zeros_like(errors), atol=1e-4, rtol=0)


def smoke(model, cfg, details):
    verify_geometry()
    options = cfg["train"]
    start = time.monotonic()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["base_lr"], weight_decay=options["weight_decay"],
                                  fused=True)
    scaler = torch.cuda.amp.GradScaler(init_scale=128)
    tracked = {"projection": model.projection.weight, "matching_head": model.blocks[0].self_attention.query.weight,
               "encoder": model.backbone.patch_embed.proj.weight}
    before = {key: parameter.detach().clone() for key, parameter in tracked.items()}
    data = TrainingPairs(cfg["data"]["root"], options["seed"], 0, 3 * options["batch_size"])
    batches = iter(loader(data, options["microbatch_size"], options["workers"]))
    timings = []
    for schedule in ((False, 0.0), (True, 0.0), (True, 0.5)):
        start_update = time.monotonic()
        accumulated = [next(batches) for _ in range(options["batch_size"] // options["microbatch_size"])]
        totals, retries = finish_update(model, accumulated, optimizer, scaler, schedule, options["edge_sensitivity"])
        timings.append({"cross": schedule[0], "smooth_weight": schedule[1], "losses": totals.tolist(),
                        "seconds": time.monotonic() - start_update, "overflow_retries": retries})
    changes = {key: (parameter.detach() - before[key]).abs().max().item() for key, parameter in tracked.items()}
    if not all(math.isfinite(delta) and delta > 0 for delta in changes.values()):
        raise RuntimeError(f"Expected finite nonzero parameter updates: {changes}")
    check_gpu(1)
    details.update(coordinates_verified=True, update_timings=timings, largest_parameter_changes=changes,
                   elapsed_seconds=time.monotonic() - start,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
    print(json.dumps(details, indent=2), flush=True)


@torch.inference_mode()
def evaluate(model, cfg, commit, details):
    model.eval()
    root = Path(cfg["data"]["root"])
    verify_input(root / "annotations/test_pairs_ps.csv", cfg["data"]["test_sha256"])
    options = cfg["eval"]
    data = TestPairs(root)
    hits = torch.zeros((2, len(THRESHOLDS)), dtype=torch.long, device="cuda")
    thresholds = torch.tensor(THRESHOLDS, dtype=torch.float64, device="cuda")
    pairs = 0
    next_gpu_check = time.monotonic()
    for images, photo_xy, sketch_xy in loader(data, options["batch_size"], options["workers"]):
        if time.monotonic() >= next_gpu_check:
            check_gpu(1)
            next_gpu_check = time.monotonic() + 30
        photo, sketch = model.encode(images.cuda(non_blocking=True)).unbind(1)
        directions = model.match(photo, sketch)
        photo_xy, sketch_xy = photo_xy.cuda(non_blocking=True), sketch_xy.cuda(non_blocking=True)
        for index, (probability, source, target) in enumerate(
                zip(directions, (photo_xy, sketch_xy), (sketch_xy, photo_xy))):
            error = distances(prediction_grid(probability, model.xy), source, target)
            if not error.isfinite().all():
                raise FloatingPointError("Non-finite error in official PSC6K evaluation")
            hits[index] += (error[..., None] <= thresholds).sum((0, 1))
        pairs += len(images)
    if pairs != 6250:
        raise RuntimeError(f"Expected 6250 evaluated pairs, got {pairs}")
    counts = hits.cpu().tolist()
    scores = [[100 * hits / (pairs * 8) for hits in direction] for direction in counts]
    average = [(a + b) / 2 for a, b in zip(*scores)]
    paper = options["paper_pck_percent"]
    result = {"dataset": "PSC6K", "pairs": pairs, "points_per_pair": 8, "threshold_px": list(THRESHOLDS),
              "photo_to_sketch": {"correct": counts[0], "pck_percent": scores[0]},
              "sketch_to_photo": {"correct": counts[1], "pck_percent": scores[1]},
              "mean_pck_percent": average, "paper_pck_percent": paper,
              "delta_percentage_points": [a - b for a, b in zip(average, paper)],
              "step": sum(cfg["train"]["steps"]), "weights_sha256": sha256(TERMINAL),
              "test_csv_sha256": cfg["data"]["test_sha256"], "commit": commit}
    save_json(RUN / "extra/psc6k-pck.json", result)
    details.update(evaluated_pairs=pairs, weights_sha256=result["weights_sha256"])
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "eval"))
    parser.add_argument("--segment-hours", type=float, default=3.7)
    args = parser.parse_args()
    if not math.isfinite(args.segment_hours) or not 0 < args.segment_hours <= 3.9:
        parser.error("--segment-hours must be in (0, 3.9]")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    method = {"train": "main", "eval": "main", "smoke": "smoke"}[args.mode]
    recipe = {**cfg, "entry_mode": args.mode, "segment_hours": args.segment_hours}
    launch_info = launch.begin(RUN, method, [sys.executable, *sys.argv], entry=str(Path(__file__).relative_to(REPO)),
                               config_file=str(CONFIG.relative_to(REPO)), args=recipe,
                               config={"input_size": 224, "grid_size": GRID_SIZE, "eval_size": 256,
                                       "interpolation": "bilinear", "align_corners": True, "precision": "fp32"})
    status, details = "fail", {"mode": args.mode}
    try:
        torch.set_num_threads(1)
        torch.manual_seed(cfg["train"]["seed"])
        options = cfg["model"]
        verify_input(options["dinov2_weights"], options["dinov2_sha256"])
        if args.mode != "eval":
            verify_input(Path(cfg["data"]["root"]) / "annotations/train_pairs_ps.csv", cfg["data"]["train_sha256"])
        backbone = load_backbone(options["dinov2_source"], options["dinov2_commit"], options["dinov2_weights"])
        model = CMRW(backbone, options["window_side"])
        state = None
        commit = launch_info["commit"]
        if args.mode == "eval":
            state = torch.load(TERMINAL, map_location="cpu", weights_only=True)
            if state["step"] != sum(cfg["train"]["steps"]) or state["config"] != cfg:
                raise ValueError("Terminal weights do not match the full training schedule")
        elif args.mode == "train" and CHECKPOINT.is_file():
            state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            if state["config"] != cfg or not 1 <= state["step"] <= sum(cfg["train"]["steps"]):
                raise ValueError("Checkpoint does not match the training configuration")
        if state:
            model.load_state_dict(state["model"], strict=True)
            details["checkpoint_commit"] = state["commit"]
        check_gpu(0)
        model.cuda()
        check_gpu(1)
        deadline = time.monotonic() + args.segment_hours * 3600
        details.update(gpu_model=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
        if args.mode == "smoke":
            smoke(model, cfg, details)
        elif args.mode == "train":
            completed = train(model, cfg, state, commit, deadline, details)
            details.update(step=completed, terminal=completed == sum(cfg["train"]["steps"]))
            if details["terminal"] and not TERMINAL.exists():
                atomic_save(TERMINAL, {"model": model.state_dict(), "step": completed,
                                       "commit": commit, "config": cfg}, torch.save)
        else:
            evaluate(model, cfg, commit, details)
        status = "ok"
    finally:
        launch.end(RUN, method, status, **details)


if __name__ == "__main__":
    main()
