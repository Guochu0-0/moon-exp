"""在 160 独占空闲的 0–3 卡分段跑 E74。python -m runs.E74.code.search probe|grid"""
import json
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import torch

from scripts.finetune.run import C, ENV, Job, PY, WB, launch, methods
from moonlib.data_version import sha256

R = Path("runs/E74").resolve()
EXTRA = R / "extra"
GPUS = "0,1,2,3"
MANIFEST = json.loads(Path("runs/E62/preds/c16_f8/val.meta.json").read_text())["manifest_sha256"]


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def idle_cards():
    def query(kind, fields):
        return subprocess.check_output(["timeout", "15", "nvidia-smi", f"--query-{kind}={fields}",
                                        "--format=csv,noheader,nounits"], text=True).splitlines()

    busy = set(query("compute-apps", "gpu_uuid"))
    cards = [line.split(", ") for line in query("gpu", "index,uuid,memory.used")]
    return {i for i, uuid, used in cards if uuid not in busy and int(used) < 100}


def wait_idle(devices=GPUS):
    start = time.monotonic()
    while True:
        if set(devices.split(",")) <= idle_cards():
            return time.monotonic() - start
        time.sleep(30)


@contextmanager
def phase(job, name, cmd, record=None, **info):
    record = record or job.m
    wait = wait_idle(str(job.gpu))
    cfg = job.cfg
    launch.begin(R, record, list(map(str, cmd)), entry="runs/E74/code/search.py", phase=name,
                 config_file=f"runs/E74/configs/{job.m}.toml", args=cfg,
                 config=json.loads(Path(job.infer).read_text()), data_version="v2", wait_s=wait, **info)
    start = time.monotonic()
    print(time.ctime(), job.m, name, info, flush=True)
    try:
        yield
    except BaseException:
        launch.end(R, record, "fail", elapsed_s=time.monotonic()-start)
        raise
    launch.end(R, record, "ok", elapsed_s=time.monotonic()-start)


def train(job, begin, end, out):
    out.mkdir(exist_ok=True, parents=True)
    cmd = [PY, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
           "-m", "runs.E74.code.segment", R / "configs" / f"{job.m}.toml", "--begin", str(begin),
           "--stop-at", str(end), "--out", out, "--data", job.roots["v2"]]
    if job.m != "_probe":
        cmd += ["--tb", R / "tb" / job.m / "scalars"]
    with phase(job, "train", cmd, begin_step=begin, stop_at=end):
        job.sh(cmd, "train.log")
        if not (out / "halt.json").exists():
            assert (out / f"ckpt_{end}.pt").exists()
            assert all((out / f"state_{end}_{i}.pt").exists() for i in range(4))
        (out / f"done_{end}").touch()


def probe(job):
    a, b = job.ck / "continuous", job.ck / "resumed"
    job.ck.mkdir(exist_ok=True, parents=True)
    train(job, 0, 14, a)
    b.mkdir()
    for rank in range(4):
        p = a / f"state_12_{rank}.pt"
        os.link(p, b / p.name)
    train(job, 12, 14, b)

    def tail(d):
        return [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()][-2:]

    x, y = tail(a), tail(b)
    report = dict(continuous=x, resumed=y, ranks=[])
    for rank in range(4):
        left, right = [torch.load(d / f"state_14_{rank}.pt", map_location="cpu") for d in (a, b)]
        for key in ("torch", "cuda"):
            torch.testing.assert_close(left["rng"][key], right["rng"][key], rtol=0, atol=0)
        torch.testing.assert_close(left["cursor"], right["cursor"], rtol=0, atol=0)
        assert left["optim"]["scaler"] == right["optim"]["scaler"]
        assert left["halt"][1] == right["halt"][1] == 56
        assert left["rloo"]["calls"] == right["rloo"]["calls"]
        diff = max((v-w).abs().max().item() for v, w in zip(left["rloo"]["slow"], right["rloo"]["slow"]))
        report["ranks"].append(dict(batch=left["cursor"]["batch"], ema_max_diff=diff))
        del left, right
    write(EXTRA / "probe.json", report)
    assert [r["pairs"] for r in x] == [r["pairs"] for r in y]
    assert max(abs(i["loss"]-j["loss"]) for i,j in zip(x,y)) < 0.01
    assert max(r["ema_max_diff"] for r in report["ranks"]) < 1e-5
    (job.ck / "verified").touch()


class TimedJob(Job):
    def sh(self, cmd, logname, gpu=True):
        wait = wait_idle(str(self.gpu)) if gpu else 0
        started = time.monotonic()
        try:
            super().sh(cmd, logname, gpu)
        finally:
            row = dict(command=list(map(str, cmd)), gpu=self.gpu if gpu else None,
                       wait_s=wait, elapsed_s=time.monotonic()-started)
            with (self.ck / f"time_{self.gpu}.jsonl").open("a") as f:
                print(json.dumps(row), file=f)


def validate(job, begin, end):
    cfg = deepcopy(job.cfg)
    cfg["run"]["eval_gpus"] = list(range(4))
    job = Job(R, job.m, cfg, GPUS)
    with phase(job, "val", sys.argv, begin_step=begin, stop_at=end):
        if not job.S.exists():
            job.sh([WB, "-m", "workbench", "--runs", job.sw, "new", "S", "--title",
                    f"E74/{job.m} ckpt sweep", "--data-version", "v2"], "sweep.log", gpu=False)
        steps = list(range(begin + 250, end+1, 250))
        def worker(gpu):
            worker_cfg = deepcopy(cfg)
            worker_cfg["run"]["eval_gpus"] = []
            worker_job = TimedJob(R, job.m, worker_cfg, gpu)
            return worker_job.sweep_val([job.ck / f"ckpt_{s}.pt" for s in steps[gpu::4]], False)

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = sorted((r for group in pool.map(worker, range(4)) for r in group), key=lambda r:r["step"])
        assert [r["step"] for r in rows] == steps
        for row in rows:
            summary = row["summary"]
            meta = job.S / "preds" / f"step{row['step']}" / "val.meta.json"
            assert json.loads(meta.read_text())["manifest_sha256"] == MANIFEST
            assert summary["n"] == 980 and summary["execution_errors"] == 0
            assert math.isfinite(summary["inlier_mean"])
        write(job.sw / f"val_{end}.json", rows)


def decide(curves, end, top, extra):
    scores = {}
    for m, values in curves.items():
        def recent(t):
            return mean(values[i] for i in range(t-750, t+1, 250))
        p = recent(end)
        scores[m] = (p, p-recent(end-1000))
    first = sorted(scores, key=lambda m: (-scores[m][0], -scores[m][1], m))[:top]
    more = sorted(scores.keys()-set(first), key=lambda m: (-scores[m][1], -scores[m][0], m))[:extra]
    return {m: dict(p=p, growth=g, reason="P" if m in first else "growth" if m in more else "out")
            for m, (p,g) in scores.items()}


class Final(TimedJob):
    def evaluate(self, split, st):
        if split == "test":
            frozen = json.loads((EXTRA / "frozen.json").read_text())[self.m]
            if int(st) != frozen["step"] or sha256(self.ck / f"ckpt_{st}.pt") != frozen["sha256"]:
                raise ValueError("Test 权重与冻结结果不符")
        return super().evaluate(split, st)


def grid(jobs):
    assert (R / "ckpt/_probe/verified").exists()
    curves = {m: {} for m in jobs}
    active = sorted(jobs)
    for begin, end, top, extra in [(0,2000,4,2), (2000,4000,2,1), (4000,8000,3,0)]:
        halted = {}
        for m in active:
            job = jobs[m]
            if not (job.ck / f"done_{end}").exists():
                train(job, begin, end, job.ck)
            halt = job.ck / "halt.json"
            reason = json.loads(halt.read_text()) if halt.exists() else None
            if reason and begin < reason["step"] <= end:
                halted[m] = reason
                last = reason["step"] // 250 * 250
                if last > begin and not (job.sw / f"val_{last}.json").exists():
                    validate(job, begin, last)
                continue
            path = job.sw / f"val_{end}.json"
            if not path.exists():
                validate(job, begin, end)
            curves[m].update({r["step"]: r["summary"]["inlier_mean"] for r in json.loads(path.read_text())})
        valid = {m: curves[m] for m in active if m not in halted}
        scores = decide(valid, end, top, extra)
        active = sorted(m for m in scores if scores[m]["reason"] != "out")
        write(EXTRA / f"round_{end}.json", dict(scores=scores, halted=halted, active=active, curves=curves))
    frozen = {}
    for m in active:
        step = max(sorted(curves[m]), key=curves[m].get)
        meta = jobs[m].S / "preds" / f"step{step}" / "val.meta.json"
        frozen[m] = dict(step=step, sha256=json.loads(meta.read_text())["weights_sha256"])
    path = EXTRA / "frozen.json"
    if path.exists():
        assert json.loads(path.read_text()) == frozen
    else:
        write(path, frozen)
    for m, selected in frozen.items():
        cfg = deepcopy(jobs[m].cfg)
        cfg["run"]["require_complete_sweep"] = True
        job = Final(R, m, cfg, 0)
        if (job.sw / "peak.json").exists():
            assert json.loads((job.sw / "peak.json").read_text())["step"] == selected["step"]
            continue
        (job.ck / "train.done").touch()
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        with phase(job, "test", sys.argv, frozen=selected):
            job.run_evaluation()
            assert json.loads((job.sw / "peak.json").read_text())["step"] == selected["step"]


if __name__ == "__main__":
    os.environ.update(ENV, CUDA_VISIBLE_DEVICES=GPUS)
    launch.require_clean()
    EXTRA.mkdir(exist_ok=True)
    jobs = {m: Job(R, m, C.load(R / "configs" / f"{m}.toml"), GPUS) for m in methods(R)}
    assert len(jobs) == 9
    if sys.argv[1:] == ["probe"]:
        probe(Job(R, "_probe", C.load(R / "configs/_probe.toml"), GPUS))
    elif sys.argv[1:] == ["grid"]:
        grid(jobs)
    else:
        raise ValueError(sys.argv)
