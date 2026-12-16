"""Run resumable CMRW or DCFlow stages on the fixed Moon-v2 splits."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
sys.path.insert(0, str(REPO))

import cmrw
import dcflow
import validate
from baselines.data import Data
from finetune.config import read
from finetune.data import PairSet
from finetune.models.roma import Model, PARAMS
from moonlib.data_version import manifest_sha256, required_root, sha256
from schedule import transition_reason
from workbench import launch
from workbench.tbwriter import ScalarWriter


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def report(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def retain_checkpoint(source, target):
    if source != target:
        temporary = target.with_suffix(".pt.link")
        temporary.unlink(missing_ok=True)
        os.link(source, temporary)
        temporary.replace(target)


def settings(method, smoke):
    path = RUN / "configs" / f"{method}.toml"
    cfg = read(path)
    cfg["model"] = {**PARAMS, **cfg["model"]}
    cfg["optim"]["lr"] = cfg["optim"]["matcher_lr"]
    if smoke:
        cfg["run"].update(steps=3 if method == "cmrw" else 2, save_every=1, validate_every=1,
                          workers=0, effective_batch=1, segment_seconds=3600)
        cfg["method"].update(stage1_max=1, stage2_max=2, smooth_ramp_steps=1)
    return path, cfg


def exclusive_gpu():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    pids = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10).split()
    return len(set(pids)) == 1


def batches(dataset, run, done):
    batch_size = run["effective_batch"]
    per_epoch = len(dataset) // batch_size
    epoch, offset = divmod(done, per_epoch)
    while True:
        order = np.random.default_rng([run["seed"], epoch]).permutation(len(dataset))
        batch_sampler = order[:per_epoch * batch_size].reshape(per_epoch, batch_size)[offset:].tolist()
        yield from DataLoader(dataset, batch_sampler=batch_sampler, num_workers=run["workers"],
                              pin_memory=True, multiprocessing_context="spawn" if run["workers"] else None,
                              prefetch_factor=1 if run["workers"] else None)
        epoch += 1
        offset = 0


def set_learning_rates(optimizer, cfg, step):
    optim = cfg["optim"]
    warmup = min(1.0, step / max(optim["warmup"], 1))
    progress = max(0.0, (step - optim["warmup"]) / max(1, cfg["run"]["steps"] - optim["warmup"]))
    for group in optimizer.param_groups:
        rate = warmup * group["base_lr"]
        if group.get("translator") or "translator_lr" in optim:
            rate *= 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        group["lr"] = rate


def gradient_groups(model, translate):
    parts, _ = model.update_parts()
    if translate is not None:
        parts["translator"] = list(translate.parameters())
    return {name: float(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in parameters
                                    if p.grad is not None]).norm())
            for name, parameters in parts.items() if any(p.grad is not None for p in parameters)}


def update(method, model, translate, perceptual, optimizer, scaler, batch, cfg, step, stage, stage_start, smoke):
    images = list(zip(batch["image0"].cuda(non_blocking=True).split(1), batch["image1"].cuda(non_blocking=True).split(1)))
    scale_loss = 1 / len(images)
    set_learning_rates(optimizer, cfg, step)

    def predict(source, target):
        return checkpoint(model.forward, source, target, use_reentrant=False) if torch.is_grad_enabled() else model.forward(source, target)

    method_cfg = cfg["method"]
    smooth = min(1.0, (step - stage_start) / method_cfg["smooth_ramp_steps"]) if method == "cmrw" and stage == 3 else 0.0
    for attempt in range(cfg["optim"]["max_overflows"]):
        optimizer.zero_grad(set_to_none=True)
        metrics = {}
        for index, (opt, sar) in enumerate(images):
            rng = np.random.default_rng([cfg["run"]["seed"], step, index])
            if method == "cmrw":
                losses = cmrw.losses(predict, opt, sar, rng, stage, smooth, method_cfg)
            else:
                losses = dcflow.losses(predict, model.params, translate, perceptual, opt, sar, rng, stage, method_cfg)
            total = opt.new_zeros(())
            for loss, values in losses:
                scaler.scale(loss * scale_loss).backward()
                total += loss.detach()
                for key, value in values.items():
                    metrics[key] = metrics.get(key, 0.0) + value * scale_loss
            metrics["loss"] = metrics.get("loss", 0.0) + total * scale_loss
        scale_before = scaler.get_scale()
        if smoke:
            scaler.unscale_(optimizer)
            grad_norms = gradient_groups(model, translate)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            numbers = {key: float(value) for key, value in metrics.items()}
            if not all(math.isfinite(value) for value in numbers.values()):
                raise FloatingPointError("Non-finite training loss")
            if smoke:
                required = {"coarse", "vgg", "ref16", "ref8", "ref4", "ref2", "ref1"}
                if translate is not None:
                    required.add("translator")
                if required - grad_norms.keys() or any(not math.isfinite(value) or value <= 0 for value in grad_norms.values()):
                    raise RuntimeError(f"Missing gradients in smoke update {step}: {grad_norms}")
                print(f"smoke gradients step={step} {grad_norms}", flush=True)
            return {**numbers, "overflow_retries": attempt, "smooth_weight": smooth}
    raise FloatingPointError(f"Exceeded FP16 overflow retry budget at update {step}")


def run_experiment(method, smoke, cfg, data_root, weights_root, started):
    torch.empty(1, device="cuda")
    if not exclusive_gpu():
        raise validate.GPUContended("GPU gained another compute process at startup")
    torch.manual_seed(cfg["run"]["seed"])
    torch.set_num_threads(2)
    model = Model(cfg, weights_root)
    start_hash = sha256(model.weights)
    translate = perceptual = None
    groups = [{"params": group["params"], "base_lr": cfg["optim"]["matcher_lr"] * group["lr_scale"]}
              for group in model.groups]
    if method == "dcflow":
        translate = dcflow.Translator(cfg["method"]["width"]).cuda()
        perceptual = dcflow.Perceptual(cfg["method"]["vgg_layers"]).cuda().eval()
        groups.append({"params": translate.parameters(), "base_lr": cfg["optim"]["translator_lr"], "translator": True})
    optimizer = torch.optim.AdamW(groups, lr=cfg["optim"]["matcher_lr"], weight_decay=cfg["optim"]["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(init_scale=cfg["optim"]["scaler_start"])
    control = cfg["run"]
    # DataLoader workers only need the resize setting. Keep the CUDA model
    # out of the object sent to spawned workers.
    resize = partial(Model.resize, SimpleNamespace(long_side=model.long_side))
    train = PairSet(data_root, "train", resize, **model.input)
    val = Data(data_root).pairs("val", labelled_only=False)
    if len(train) != control["train_count"] or len(val) != control["val_count"]:
        raise ValueError(f"Unexpected Moon-v2 split sizes: {len(train)} train and {len(val)} val")
    train_manifest = manifest_sha256(train.pairs)
    if smoke:
        val = val[:2]
    manifest = manifest_sha256(val)
    signature = {"config": cfg, "initial_weights_sha256": start_hash,
                 "train_manifest_sha256": train_manifest, "val_manifest_sha256": manifest}
    record = f"{method}_smoke" if smoke else method
    ckpt = RUN / "ckpt" / record
    curve = ckpt / "validation.json" if smoke else RUN / "extra" / "data" / f"{method}-validation.json"
    resume = ckpt / "resume.pt"
    state = {"step": 0, "stage": 1, "stage_start": 0, "history": [], "switches": [], "overflow_retries": 0}
    weights_changed = False

    def weights():
        return {**model.state_dict(), **({"translator": translate.state_dict()} if translate is not None else {})}

    def save_state(payload=None):
        atomic_save({"weights": weights() if payload is None else payload, "state": state,
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "signature": signature}, resume)

    if resume.exists():
        saved = torch.load(resume, map_location="cpu")
        if saved["signature"] != signature:
            raise ValueError("Resume config, released weights or Moon-v2 manifest differs from the saved run")
        model.load_state_dict(saved["weights"])
        if translate is not None:
            translate.load_state_dict(saved["weights"]["translator"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        del saved
    stream = batches(train, control, state["step"])
    next_step = state["step"] + 1
    if state["history"]:
        report(curve, {**signature, **state})
    with ScalarWriter(RUN / "tb" / record / "scalars") as writer:
        while True:
            step, stage = state["step"], state["stage"]
            terminal = step == control["steps"]
            switching = bool(state["switches"] and step == state["switches"][-1]["after_step"] + 1)
            validate_now = terminal or step % control["validate_every"] == 0
            pending_val = validate_now and (not state["history"] or state["history"][-1]["step"] != step)
            keep = terminal or switching or step % control["save_every"] == 0
            retained = ckpt / f"ckpt_{step}.pt"
            path = retained if smoke or terminal or switching or step in control["retain_steps"] else ckpt / "rolling.pt"
            if keep and (weights_changed or not path.exists()):
                payload = weights()
                atomic_save(payload, path)
                save_state(payload)
                del payload
            weights_changed = False

            if pending_val:
                optimizer.zero_grad(set_to_none=True)
                provenance = None
                if terminal and not smoke:
                    provenance = {"data_version": "v2", "step": step, "split": "val", "ransac_px": control["ransac_px"],
                                  "manifest_sha256": manifest, "weights_sha256": sha256(path),
                                  "config_sha256": cfg_hash(cfg)}
                try:
                    validation = validate.evaluate(method, RUN, model, translate, perceptual, data_root, val, cfg,
                                                   stage, provenance, exclusive_gpu)
                except validate.GPUContended:
                    print("GPU gained another compute process during Val; replaying Val after resuming", flush=True)
                    return state, False
                writer.add_dict(validation, step, prefix="val/")
                state["history"].append({"step": step, "stage": stage, "pairs": len(val), **validation})
                reason = None if terminal else transition_reason(method, stage, state["stage_start"], state["history"], cfg["method"])
                if reason:
                    retain_checkpoint(path, retained)
                    state["switches"].append({"after_step": step, "from": stage, "to": stage + 1, "reason": reason})
                    state.update(stage=stage + 1, stage_start=step)
                save_state()
                report(curve, {**signature, **state})
                writer.flush()
                print(f"Val {step} stage={stage} {validation} {reason or ''}", flush=True)
            if terminal:
                return state, True
            contended = step % 10 == 0 and not exclusive_gpu()
            if contended or time.monotonic() - started >= control["segment_seconds"]:
                save_state()
                if contended:
                    print("GPU gained another compute process; saved the current update and released the device", flush=True)
                return state, False

            values = update(method, model, translate, perceptual, optimizer, scaler, next(stream), cfg,
                            next_step, state["stage"], state["stage_start"], smoke)
            writer.add_dict(values, next_step, prefix="train/")
            state["step"] = next_step
            state["overflow_retries"] += values["overflow_retries"]
            if next_step % 10 == 0 or smoke:
                print(f"train {next_step}/{control['steps']} stage={state['stage']} {values}", flush=True)
            next_step += 1
            weights_changed = True


def cfg_hash(cfg):
    import hashlib

    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cmrw", "dcflow"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data")
    parser.add_argument("--weights", default=os.environ.get("MOON_WEIGHTS", "/remote-home/xufang/YGC/weights"))
    args = parser.parse_args()
    root = required_root("v2", args.data)
    path, cfg = settings(args.method, args.smoke)
    record = args.method + "_smoke" if args.smoke else args.method
    inference = json.loads((REPO / cfg["model"]["config"]).read_text(encoding="utf-8"))
    inference.update(translation="optical_to_sar_unet" if args.method == "dcflow" else None,
                     affine_ransac_px=cfg["run"]["ransac_px"])
    launch.begin(RUN, record, [sys.executable, *sys.argv], entry=Path(__file__).relative_to(REPO).as_posix(),
                 config_file=path.relative_to(REPO).as_posix(), args=cfg, config=inference,
                 data=str(root), weights_root=args.weights)
    try:
        state, complete = run_experiment(args.method, args.smoke, cfg, root, args.weights, time.monotonic())
    except validate.GPUContended as error:
        launch.end(RUN, record, "paused", error=str(error), complete=False)
        raise SystemExit(4) from error
    except BaseException as error:
        launch.end(RUN, record, "fail", error=f"{type(error).__name__}: {error}")
        raise
    launch.end(RUN, record, "ok", step=state["step"], stage=state["stage"], complete=complete,
               peak_cuda_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
