"""Supplementary Test sweep. GPU=0 python -m runs.E73.code.test_curve"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.finetune import run as driver
from workbench import launch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extra" / "test_curve"
STEPS = (250, 500, 1000, 2000, 4000, 6000, 8000)
METHODS = ("cmrw", "dcflow")


class CurveJob(driver.Job):
    def sh(self, cmd, logname, gpu=True):
        super().sh(cmd, str(self.sw / logname), gpu=gpu)


def evaluate(method, step, gpu, name):
    cfg_path = ROOT / "configs" / f"{method}.toml"
    cfg = driver.C.load(cfg_path)
    job = CurveJob(ROOT, method, cfg, gpu)
    job.ck = Path(driver.Y) / "moon-exp/runs/E73/ckpt" / method
    job.sw = ROOT / "ckpt" / "test_curve" / name
    job.S = job.sw / "S"
    job.S.mkdir(parents=True, exist_ok=True)
    (job.S / "exp.toml").write_bytes((ROOT / "sweep" / method / "S/exp.toml").read_bytes())
    launch.begin(ROOT, name, [sys.executable, "-m", "runs.E73.code.test_curve"],
                 entry="runs/E73/code/test_curve.py", args=cfg, method_name=method, step=step,
                 config_file=cfg_path.relative_to(driver.REPO).as_posix(),
                 config=json.loads((driver.REPO / job.infer).read_text()))
    try:
        result = job.evaluate("test", step)
        meta = json.loads((job.S / "preds" / f"step{step}" / "test.meta.json").read_text())
        original = json.loads((ROOT / "preds" / method / "test.meta.json").read_text())
        if result["summary"]["n"] != 1605 or any(meta[k] != original[k] for k in
                ("manifest_sha256", "config_sha256", "ransac_px")):
            raise ValueError("Test protocol differs from E73")
        path = OUT / f"{name}.json"
        path.with_suffix(".tmp").write_text(json.dumps(dict(meta=meta, test=result["summary"]), indent=2))
        path.with_suffix(".tmp").replace(path)
    except BaseException:
        launch.end(ROOT, name, "fail")
        raise
    launch.end(ROOT, name, "ok")


def main():
    gpu = os.environ["GPU"]
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for step in STEPS:
        for method in METHODS:
            if (method, step) == ("cmrw", 250):
                continue
            name = f"curve_{method}_{step}"
            if (OUT / f"{name}.json").exists():
                continue
            if time.monotonic() - start > 3 * 3600:
                return
            used = subprocess.check_output(["timeout", "15", "nvidia-smi", "-i", gpu,
                "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            if int(used) >= 100:
                return
            lock = ROOT / ".claims" / name
            try:
                lock.mkdir(parents=True)
            except FileExistsError:
                continue
            try:
                if not (OUT / f"{name}.json").exists():
                    driver.log(name)
                    evaluate(method, step, gpu, name)
                    driver.log(f"done {name}")
            finally:
                lock.rmdir()


if __name__ == "__main__":
    main()
