"""Train and score the pinned SSHNet-IHN on the Moon-v2 manifests for #324."""
import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import subprocess
import sys
import time


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
CONFIG = RUN / "configs" / "main.toml"
CKPT = RUN / "ckpt" / "main"
sys.path.insert(0, str(REPO))

import cv2
import kornia
import torch
import torchvision

from geometry import verify_coordinates
from model import load_upstream, update
from moonlib.data_version import CURRENT, root_for
from workbench import launch
from workbench.records import tomllib
from workbench.tbwriter import ScalarWriter


def gpu_processes():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    processes = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    pids = set(processes.split())
    if any(not pid.isdigit() for pid in pids):
        raise RuntimeError(f"GPU {gpu}: unexpected nvidia-smi output {processes!r}")
    return pids


def check_gpu(expected_processes):
    pids = gpu_processes()
    if len(pids) != expected_processes:
        raise RuntimeError(f"GPU process count is {len(pids)}, expected {expected_processes}")


def wait_for_idle_gpu():
    # Other queues may release their CUDA process briefly between jobs.
    # Require a sustained gap before touching the selected card.
    print("CPU preparation finished; waiting for the selected GPU to be idle", flush=True)
    idle_since = None
    while True:
        if gpu_processes():
            idle_since = None
        elif idle_since is None:
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since >= 120:
            return
        time.sleep(5)


def save_torch(path, state):
    staged = path.with_suffix(".tmp")
    torch.save(state, staged)
    staged.replace(path)


def fit(model, optimizer, scheduler, losses, cfg, train_data, val_data, checkpoint, deadline, state, details):
    from data import batches
    from evaluate import validate

    steps_per_epoch = math.ceil(len(train_data) / cfg["batch_size"])
    completed = 0 if state is None else state["updates"]
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    first_epoch, skip = divmod(completed, steps_per_epoch)
    print(f"Training from {completed} updates, {steps_per_epoch} batches per epoch", flush=True)
    last_index = cfg["num_steps"]
    check_gpu(1)
    next_gpu_check = time.monotonic() + 15
    with ScalarWriter(RUN / "tb" / "main" / "scalars") as scalars:
        epoch = first_epoch
        while completed <= last_index:
            loader = batches(train_data, cfg, epoch, skip=skip)
            skip = 0
            started = time.monotonic()
            for i, batch in enumerate(loader, start=1):
                step = completed
                try:
                    values = update(model, optimizer, scheduler, *losses, batch, cfg)
                except (torch.linalg.LinAlgError, FloatingPointError):
                    print(f"SSHNet update failed at index {step} on {list(batch[0])}", flush=True)
                    raise
                completed += 1
                details.update(step=step, updates=completed)
                if step % 20 == 0:
                    for name, value in values.items():
                        scalars.add(f"loss/{name}", value, step)
                    scalars.add("lr", optimizer.param_groups[0]["lr"], step)
                if step % 100 == 0:
                    seconds_per_update = (time.monotonic() - started) / i
                    print(f"index={step}/{last_index} sec/update={seconds_per_update:.3f} {values}", flush=True)
                if time.monotonic() >= next_gpu_check:
                    check_gpu(1)
                    next_gpu_check = time.monotonic() + 15
                is_val = step > 0 and step % cfg["val_freq"] == 0
                if is_val:
                    validate(model, val_data, cfg, step, RUN, scalars)
                segment_done = time.monotonic() >= deadline
                if completed % steps_per_epoch == 0 or is_val or segment_done or step == last_index:
                    save_torch(checkpoint, {
                        "config": cfg,
                        "updates": completed,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    })
                    print(f"Checkpoint contains {completed} updates", flush=True)
                if segment_done or step == last_index:
                    return completed
            epoch += 1
    return completed


def verify_upstream(cfg):
    load_upstream(REPO / "third_party" / "SSHNet", cfg["upstream_commit"])
    from utils import flow_utils
    from utils.homo_utils import sequence_loss

    verify_coordinates(flow_utils)
    target = torch.zeros(1, 4, 2)
    optical = [torch.ones_like(target) for _ in range(cfg["iters"])]
    torch.testing.assert_close(
        sequence_loss(optical, target),
        torch.tensor(sum(cfg["gamma"] ** i for i in range(cfg["iters"]))),
    )
    print("Verified IHN corner order, warp direction, pixel centers and affine scoring", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run the CPU coordinate checks only")
    parser.add_argument("--segment-hours", type=float, default=3.7)
    args = parser.parse_args()
    if not math.isfinite(args.segment_hours) or args.segment_hours <= 0:
        parser.error("--segment-hours must be positive")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    if args.verify:
        verify_upstream(cfg)
        return

    root = root_for(CURRENT, default=REPO.parent.parent / "dataset" / "Moon-v2")
    CKPT.mkdir(parents=True, exist_ok=True)
    checkpoint = CKPT / "training.pt"
    launch.begin(
        RUN, "main", [sys.executable, *sys.argv], entry=str(Path(__file__).relative_to(REPO)),
        config_file=str(CONFIG.relative_to(REPO)), args={**cfg, **vars(args), "data_root": str(root)},
        config={k: cfg[k] for k in ("trans", "homo", "iters", "image_size", "optical", "sar")},
        geometry_model="homography",
    )
    status = "fail"
    details = {}
    try:
        verify_upstream(cfg)
        from SSHNet import SSHNet
        from data import MoonPairs
        from evaluate import evaluate_test
        from utils.loss import loss_func
        from utils.utils import seed_everything

        runtime = {name: version(name) for name in ("albumentations", "lpips", "timm", "numpy", "einops")}
        runtime.update(torch=torch.__version__, torchvision=torchvision.__version__,
                       kornia=kornia.__version__, opencv=cv2.__version__)
        details["versions"] = runtime
        torch.set_num_threads(cfg["workers"])
        cv2.setNumThreads(1)
        seed_everything(cfg["seed"])

        model = SSHNet(trans=cfg["trans"], homo=cfg["homo"])
        state = torch.load(checkpoint, map_location="cpu") if checkpoint.is_file() else None
        terminal = cfg["num_steps"] + 1
        completed = 0 if state is None else state["updates"]
        if state is not None:
            if state["config"] != cfg or not 1 <= completed <= terminal:
                raise ValueError("Checkpoint and run configuration differ")
            model.load_state_dict(state["model"])
        details.update(step=completed - 1, updates=completed)
        if completed < terminal:
            perceptual = loss_func(cfg["trans_loss"]).requires_grad_(False)
            correlation = loss_func(cfg["feature_loss"])
            train_data = MoonPairs(root, "train", cfg)
            val_data = MoonPairs(root, "val", cfg)

        # Decode the input on the CPU before taking a card. If another job
        # claimed the selected GPU in the meantime, keep waiting on the CPU.
        wait_for_idle_gpu()
        check_gpu(0)
        if not torch.cuda.is_available():
            raise RuntimeError("SSHNet training requires CUDA")
        deadline = time.monotonic() + args.segment_hours * 3600
        details["gpu_model"] = torch.cuda.get_device_name()
        torch.backends.cuda.preferred_linalg_library("cusolver")
        model.cuda()
        check_gpu(1)
        optimizer = getattr(torch.optim, cfg["optimizer"])(
            model.parameters(), lr=cfg["max_lr"], weight_decay=cfg["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg["max_lr"], total_steps=cfg["num_steps"] + cfg["schedule_extra_steps"],
            pct_start=cfg["pct_start"], anneal_strategy=cfg["anneal_strategy"],
            cycle_momentum=cfg["cycle_momentum"],
        )
        if completed < terminal:
            completed = fit(model, optimizer, scheduler, (perceptual.cuda(), correlation), cfg,
                            train_data, val_data, checkpoint, deadline, state, details)
        if completed == terminal:
            check_gpu(1)
            terminal_weights = CKPT / "terminal_sshnet.pt"
            save_torch(terminal_weights, model.state_dict())
            evaluate_test(model, cfg, root, RUN, CONFIG, terminal_weights, checkpoint)
        details["terminal"] = completed == terminal
        status = "ok"
    finally:
        launch.end(RUN, "main", status, **details)


if __name__ == "__main__":
    main()
