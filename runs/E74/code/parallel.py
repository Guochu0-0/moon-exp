"""共享 gpfs 的各主机各起一个调度进程。训练占四卡，Val 一份存档占一张卡。"""
import json
import math
import os
import socket
import subprocess
import sys
import time
import zipfile

from .search import (R, EXTRA, ENV, GPUS, PY, WB, C, Job, TimedJob, MANIFEST, decide,
                     idle_cards, launch, methods, phase, train, write, grid)

CLAIMS = R / ".claims"
ROUNDS = [(0, 2000, 4, 2), (2000, 4000, 2, 1), (4000, 8000, 3, 0)]


def read(path):
    return json.loads(path.read_text())


def claim(name):
    path = CLAIMS / name
    try:
        path.mkdir()
    except FileExistsError:
        return False
    (path / "host").write_text(f"{socket.gethostname()} {time.time()}\n")
    return True


def val(job, step):
    with phase(job, "val", [PY, "-m", "runs.E74.code.parallel", *sys.argv[1:]],
               record=f"{job.m}_val_{step}", step=step):
        result = job.evaluate("val", step)
        summary = result["summary"]
        meta = read(job.S / "preds" / f"step{step}" / "val.meta.json")
        assert meta["manifest_sha256"] == MANIFEST
        assert summary["n"] == 980 and summary["execution_errors"] == 0
        assert math.isfinite(summary["inlier_mean"])
        row = dict(step=step, summary=summary, coverage=result["coverage"])
    write(job.ck / f"val_{step}.json", row)


def frontier(jobs):
    active = sorted(jobs)
    for begin, end, top, extra in ROUNDS:
        result = EXTRA / f"round_{end}.json"
        if result.exists():
            active = read(result)["active"]
            continue
        trains, vals, halted, curves = [], [], {}, {}
        for m in active:
            job = jobs[m]
            done = (job.ck / f"done_{end}").exists()
            if not done and not (CLAIMS / f"train_{m}_{end}").exists():
                trains.append((m, begin, end))
            last = end
            if done and (job.ck / "halt.json").exists():
                halted[m] = read(job.ck / "halt.json")
                last = halted[m]["step"] // 250 * 250
            steps = range(begin+250, last+1, 250)
            path = job.sw / f"val_{last}.json"
            if steps and not path.exists():
                missing = [s for s in steps if not (job.ck / f"val_{s}.json").exists()]
                for s in missing:
                    if not (CLAIMS / f"val_{m}_{s}").exists() and zipfile.is_zipfile(job.ck / f"ckpt_{s}.pt"):
                        vals.append((m, s))
                if done and not missing and claim(f"collect_{m}_{end}"):
                    write(path, [read(job.ck / f"val_{s}.json") for s in steps])
            if done and (not steps or path.exists()) and m not in halted:
                curves[m] = {r["step"]: r["summary"]["inlier_mean"] for _, t, _, _ in ROUNDS if t <= end
                             for r in read(job.sw / f"val_{t}.json")}
        if len(curves) == len(active)-len(halted) and not vals and all(
                not (h["step"]//250*250 > begin) or (jobs[m].sw / f"val_{h['step']//250*250}.json").exists()
                for m,h in halted.items()) and claim(f"decide_{end}"):
            scores = decide(curves, end, top, extra)
            keep = sorted(m for m in scores if scores[m]["reason"] != "out")
            write(result, dict(scores=scores, halted=halted, active=keep, curves=curves))
        return trains, vals
    return None


def schedule(jobs):
    running = {}
    four = set(GPUS.split(","))
    while True:
        for task, (proc, cards) in list(running.items()):
            if proc.poll() is not None:
                print(time.ctime(), task, proc.returncode, flush=True)
                del running[task]
        todo = frontier(jobs)
        if todo is None:
            if not running and "0" in idle_cards() and claim("final"):
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                grid(jobs)
            return
        trains, vals = todo
        assigned = set().union(*(cards for proc,cards in running.values()))
        free = idle_cards() - assigned
        if trains and four <= (free | assigned):
            # 本机四卡可用时让已经开始的评测自然结束，优先开下一段训练。
            candidates = [(f"train_{m}_{end}", four, ["train", m, begin, end]) for m,begin,end in trains]
        else:
            candidates = [(f"val_{m}_{s}", None, ["val", m, s]) for m,s in vals]
        for name, cards, args in candidates:
            if not free:
                break
            cards = cards or {min(free)}
            if not cards <= free or not claim(name):
                continue
            devices = ",".join(sorted(cards))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
            cmd = [PY, "-u", "-m", "runs.E74.code.parallel", *map(str, args)]
            print(time.ctime(), name, devices, flush=True)
            running[name] = subprocess.Popen(cmd, env=env), cards
            free -= cards
        time.sleep(15)


def main():
    os.environ.update(ENV)
    assert (R / "ckpt/_probe/verified").exists()
    if len(sys.argv) == 1:
        launch.require_clean()
        jobs = {m: Job(R, m, C.load(R / "configs" / f"{m}.toml"), GPUS) for m in methods(R)}
        assert len(jobs) == 9
        schedule(jobs)
        return
    action, m, *args = sys.argv[1:]
    cfg = C.load(R / "configs" / f"{m}.toml")
    job = TimedJob(R, m, cfg, os.environ["CUDA_VISIBLE_DEVICES"])
    if action == "val":
        val(job, int(args[0]))
    elif action == "train":
        job.ck.mkdir(parents=True, exist_ok=True)
        if not job.S.exists():
            job.sh([WB, "-m", "workbench", "--runs", job.sw, "new", "S", "--title",
                    f"E74/{m} ckpt sweep", "--data-version", "v2"], "sweep.log", gpu=False)
        begin, end = map(int, args)
        for step in (250, 1000, 3000, 6000):
            if begin < step < end and all((job.ck / f"state_{step}_{i}.pt").exists() for i in range(4)):
                if not (job.ck / f"ready_{step}").exists():
                    raise RuntimeError("恢复前先核对并归档该步之后的训练日志和评测产物")
                begin = step
        train(job, begin, end, job.ck)


if __name__ == "__main__":
    main()
