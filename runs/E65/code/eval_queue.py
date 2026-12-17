"""Evaluate completed E65 training runs using the main Moon-v2 driver."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.finetune import run

R = REPO / "runs" / "E65"
CLAIMS = R / ".claims"


def gpu_query(gpu, field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, field, "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).strip()


def gpu_idle(gpu):
    try:
        apps = gpu_query(gpu, "--query-compute-apps=pid")
        readings = gpu_query(gpu, "--query-gpu=memory.used,utilization.gpu").splitlines()
        cards = [tuple(map(int, reading.split(","))) for reading in readings]
        return (not apps and len(cards) == len(gpu.split(","))
                and all(memory < 100 and utilization == 0 for memory, utilization in cards))
    except (subprocess.SubprocessError, ValueError) as exc:
        run.log(f"GPU {gpu} query failed: {exc}")
        return False


class IdleGpuJob(run.Job):
    def sh(self, cmd, logname, gpu=True):
        if gpu and not gpu_idle(self.gpu):
            run.log(f"{self.m}: GPU {self.gpu} became busy; waiting before {logname}")
            while not gpu_idle(self.gpu):
                time.sleep(30)
        super().sh(cmd, logname, gpu=gpu)


def finished(method):
    path = R / "launch" / f"{method}_eval.json"
    try:
        last = json.loads(path.read_text(encoding="utf-8"))[-1]
    except (FileNotFoundError, json.JSONDecodeError, IndexError):
        return False
    return last.get("status") == "ok" and bool(last.get("end"))


def dispatch(gpu):
    run.log(f"GPU {gpu} waiting for completed E65 training")
    while True:
        pending = [method for method in run.methods(R) if not finished(method)]
        if not pending:
            run.log("All E65 evaluations are complete")
            return
        ready = [method for method in pending
                 if (R / "ckpt" / method / "train.done").is_file()
                 and not (CLAIMS / f"{method}_eval").exists()]
        if ready and gpu_idle(gpu):
            # The main driver atomically claims the method if two workers pick it.
            subprocess.run(
                [sys.executable, __file__, "--method", ready[0]],
                cwd=REPO, env={**os.environ, "GPU": gpu}, check=True,
            )
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpu", choices=("0", "1"))
    mode.add_argument("--method", choices=run.methods(R))
    mode.add_argument("--train-method", choices=run.methods(R))
    args = parser.parse_args()
    if method := args.train_method or args.method:
        run.Job = IdleGpuJob
        run.ENTRY = "runs/E65/code/eval_queue.py"
        phase = "--train-only" if args.train_method else "--eval-only"
        run.main([str(R), "--method", method, phase])
        return

    CLAIMS.mkdir(exist_ok=True)
    lock = CLAIMS / f"evaluation_queue_{socket.gethostname()}_{args.gpu}"
    lock.mkdir()
    try:
        dispatch(args.gpu)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
