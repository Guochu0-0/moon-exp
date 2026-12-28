"""Evaluate assigned E73 Val checkpoints and publish complete predictions."""

import argparse
import errno
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from finetune import config
from workbench import launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cmrw", "dcflow"))
    parser.add_argument("worker")
    parser.add_argument("steps", nargs="+", type=int)
    args = parser.parse_args()

    entry = Path("scripts/finetune/run.py").resolve()
    spec = importlib.util.spec_from_file_location("finetune_driver", entry)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    run = Path("runs/E73").resolve()
    cfg_path = run / "configs" / f"{args.method}.toml"
    cfg = config.load(cfg_path)
    gpu = os.environ["GPU"]
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    stage = run / "ckpt" / "parallel" / args.worker
    stage.mkdir(parents=True, exist_ok=True)

    class WorkerJob(driver.Job):
        def sh(self, cmd, logname, gpu=True):
            super().sh(cmd, str(stage / logname), gpu=gpu)

    job = WorkerJob(run, args.method, cfg, gpu)
    official_run = job.S
    official = official_run / "preds"
    job.sw, job.S = stage, stage / "S"
    job.S.mkdir(exist_ok=True)
    shutil.copyfile(official_run / "exp.toml", job.S / "exp.toml")
    record = f"val_{args.worker}"
    launch.begin(run, record, [sys.executable, "-m", "runs.E73.code.parallel_val", *sys.argv[1:]],
                 entry="runs/E73/code/parallel_val.py", config_file=cfg_path.relative_to(driver.REPO).as_posix(),
                 args=cfg, config=json.loads((driver.REPO / job.infer).read_text()), steps=args.steps)
    completed = []
    failed = []
    try:
        official.mkdir(parents=True, exist_ok=True)
        for step in args.steps:
            name = f"step{step}"
            dest = official / name
            if (dest / "val.meta.json").is_file():
                continue
            driver.log(f"VAL {args.method} {step}")
            try:
                result = job.evaluate("val", step)
                if result["summary"]["inlier_mean"] is None:
                    raise driver.EvaluationError("Incomplete Val predictions")
                os.rename(job.S / "preds" / name, dest)
            except OSError as e:
                if e.errno in (errno.EEXIST, errno.ENOTEMPTY):
                    driver.log(f"Concurrent result already being written for {name}")
                    continue
                failed.append(step)
                driver.log(f"FAIL {name}: {e}")
            except (driver.EvaluationError, driver.subprocess.CalledProcessError, ValueError) as e:
                failed.append(step)
                driver.log(f"FAIL {name}: {e}")
            else:
                completed.append(step)
                driver.log(f"DONE {name}")
    except BaseException:
        launch.end(run, record, "fail", completed=completed, failed=failed)
        raise
    launch.end(run, record, "fail" if failed else "ok", completed=completed, failed=failed)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
