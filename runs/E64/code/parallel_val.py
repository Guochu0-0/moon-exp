"""Fill pending Val candidates and keep the selected GPU until asked to release it."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from run import STEPS, run
from workbench import launch

R = run.REPO / "runs/E64"


class Worker(run.Job):
    def sh(self, cmd, logname, gpu=True):
        run.run(cmd, self.ck / logname, self.env, self.gpu if gpu else None)


def query_gpu(gpu, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).strip()


def reserve(gpu):
    uuid, memory, util = query_gpu(gpu, "uuid,memory.used,utilization.gpu").split(", ")
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True, timeout=15,
    ).splitlines()
    if uuid in processes or int(memory) >= 100 or int(util):
        raise RuntimeError(f"GPU {gpu} is occupied")
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    import torch

    reservation = torch.empty(4 * 1024**2, device="cuda", dtype=torch.uint8)
    reservation.zero_()
    torch.cuda.synchronize()
    print(f"reserved physical GPU {gpu}", flush=True)
    return reservation


def sweep(method, gpu, worker):
    config = run.C.load(R / "configs" / f"{method}.toml")
    job = Worker(R, method, config, gpu)
    run.validate_selection(config, job.version)
    canonical = job.sw
    raw = R / "raw" / worker
    raw.mkdir(parents=True, exist_ok=True)
    failures = []
    for step in reversed(STEPS):
        name = f"step{step}"
        dest = canonical / "S" / "preds" / name
        raw_dest = canonical / "match" / name
        if dest.exists() or raw_dest.exists():
            continue
        lock = R / ".claims" / f"parallel_{method}_{step}"
        try:
            lock.mkdir()
        except FileExistsError:
            continue
        try:
            # Each worker writes a complete candidate in isolation. The
            # original ascending sweep can reuse it as soon as it appears.
            with TemporaryDirectory(dir=raw) as tmp:
                job.sw = Path(tmp)
                job.S = job.sw / "S"
                job.S.mkdir()
                (job.S / "exp.toml").write_text('id = "S"\ndata_version = "v2"\n', encoding="utf-8")
                print(f"evaluating {method}/{name}", flush=True)
                result = job.evaluate_versioned("val", step)
                if result["summary"]["inlier_mean"] is None or result["summary"]["n"] != 980:
                    raise run.EvaluationError(f"{method}/{name} lacks a complete Val score")
                if dest.exists() or raw_dest.exists():
                    print(f"original sweep picked up {method}/{name}", flush=True)
                    continue
                source = job.S / "preds" / name
                source.rename(dest)
                if not raw_dest.exists():
                    (job.sw / "match" / name).rename(raw_dest)
                print(f"published {method}/{name}", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError, run.EvaluationError) as error:
            failures.append(step)
            print(f"failed {method}/{name}: {error}", flush=True)
        finally:
            lock.rmdir()
    if failures:
        raise run.EvaluationError(f"Worker candidate failures: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu")
    parser.add_argument("worker")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--method", choices=("with_aug", "no_aug"))
    action.add_argument("--after-pid", type=int)
    args = parser.parse_args()
    if args.after_pid:
        while Path(f"/proc/{args.after_pid}").exists():
            time.sleep(2)
    reservation = reserve(args.gpu)
    if args.method:
        launch.begin(R, args.worker, [sys.executable, *sys.argv],
                     entry="runs/E64/code/parallel_val.py")
        try:
            sweep(args.method, args.gpu, args.worker)
        except Exception as error:
            launch.end(R, args.worker, "fail")
            print(error, flush=True)
        else:
            launch.end(R, args.worker, "ok")
    print(f"holding physical GPU {args.gpu} after evaluation", flush=True)
    release = R / ".claims" / "release_eval_gpus"
    while not release.exists():
        time.sleep(2)
    del reservation


if __name__ == "__main__":
    main()
