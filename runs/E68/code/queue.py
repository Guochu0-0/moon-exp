"""在共享 GPU 空闲时调用训练驱动，分开排队训练和评测。"""

import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from workbench import launch


REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "runs" / "E68"
ROOT = REPO.parents[1]
STATE = ROOT / "roma-rl-326-queue"
METHODS = ("main", "main__seed1", "main__seed2")
POLL_SECONDS = 15
# 避开同机其他队列相邻任务之间的短暂空档。
IDLE_SECONDS = 180
# Pipe batches still need multiprocessing semaphores and NCCL needs buffers.
MIN_TRAIN_SHM_BYTES = 128 * 1024**2
PYTHON = "/opt/envs/loftr/bin/python"


def smi(query):
    output = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=12
    )
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def gpu_state():
    processes = defaultdict(set)
    for uuid, pid in smi("--query-compute-apps=gpu_uuid,pid"):
        processes[uuid].add(int(pid))
    devices = smi("--query-gpu=index,uuid,memory.used,utilization.gpu")
    return {index: (processes[uuid], int(used), int(util)) for index, uuid, used, util in devices}


def pending(record):
    return not (RUN / ".claims" / record).exists() and not (STATE / f"{record}.failed").exists()


def launch_status(record):
    path = RUN / "launch" / f"{record}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))[-1]
    return {}


def select(host, idle):
    trained = {method for method in METHODS if (RUN / "ckpt" / method / "train.done").is_file()
               and launch_status(method).get("status") == "ok"}
    if host != "154":
        if len(idle) == 4:
            for method in METHODS:
                if method not in trained and pending(method):
                    return method, "train", idle
        if len(trained) != len(METHODS):
            return None
    if idle:
        for method in METHODS:
            record = f"{method}_eval"
            if method in trained and launch_status(record).get("status") != "ok" and pending(record):
                return method, "eval", idle[:1]
    return None


def start_job(host, phase, cards, record, command, env, log, reservations):
    """Use the same GPU launch lock and reservations as E71 on 160."""
    reservation_dir = ROOT / f".gpu-reservations-{host}"
    reservation_dir.mkdir(exist_ok=True)
    with (ROOT / f".gpu-launch-{host}.lock").open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        paths = [reservation_dir / card for card in cards]
        current = gpu_state()
        if any(path.exists() for path in paths) or any(not is_idle(current[card]) for card in cards):
            return None
        local_ipc = os.getenv("E68_LOCAL_IPC") if phase == "train" and host == "160" else None
        if phase == "train":
            shm_path = Path(local_ipc) / "shm" if local_ipc else Path("/dev/shm")
            shm = os.statvfs(shm_path)
            available = shm.f_bavail * shm.f_frsize
            if available < MIN_TRAIN_SHM_BYTES:
                print(f"{host} {record} waiting for {shm_path} ({available // 1024**2} MiB available)", flush=True)
                return None
        driver = ["-m", "runs.E68.code.train_local_ipc"] if local_ipc else ["scripts/finetune/run.py"]
        proc = subprocess.Popen([PYTHON, *driver, *command], cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for path in paths:
                with path.open("x") as reservation:
                    reservations.append(path)
                    reservation.write(f"{proc.pid} E68/{record}\n")
        except OSError:
            stop(proc)
            raise
        return proc


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.wait()


def run_method(host, method, phase, cards):
    record = method if phase == "train" else f"{method}_eval"
    lock = STATE / f"{record}.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        return
    reservations = []
    try:
        if not pending(record) or launch_status(record).get("status") == "ok":
            return
        # GPFS GPU containers share /dev/shm with other jobs. The pipe route
        # passes the same batch values without using the tensor shm transport.
        env = {**os.environ, "GPU": ",".join(cards), "MOON_GIT_TIMEOUT": "300",
               "MOON_BATCH_TRANSPORT": "pipe"}
        logfile = RUN / "ckpt" / f"{record}_{host}_queue.log"
        logfile.parent.mkdir(exist_ok=True)
        command = [str(RUN.relative_to(REPO)), "--method", method, f"--{phase}-only"]
        with logfile.open("a", encoding="utf-8") as log:
            proc = start_job(host, phase, cards, record, command, env, log, reservations)
            if proc is None:
                return
            print(f"{host} {record} GPU={env['GPU']} PID={proc.pid}", flush=True)
            reason = None
            conflicts = {}
            remaining = {}
            while proc.poll() is None:
                time.sleep(POLL_SECONDS)
                if proc.poll() is not None:
                    break
                try:
                    state = gpu_state()
                    conflicts = {card: sorted(state[card][0]) for card in cards if len(state[card][0]) > 1}
                    if conflicts:
                        reason = "shared_gpu"
                except (KeyError, OSError, ValueError, subprocess.SubprocessError):
                    reason = "gpu_monitor"
                if reason:
                    stop(proc)
                    if conflicts:
                        # torchrun 接到 SIGTERM 后还要关闭各 rank。
                        time.sleep(POLL_SECONDS)
                        try:
                            state = gpu_state()
                            remaining = {card: sorted(state[card][0].intersection(pids))
                                         for card, pids in conflicts.items() if card in state}
                        except (OSError, ValueError, subprocess.SubprocessError):
                            pass
                    break
            status = launch_status(record)
            if reason and status and not status["end"]:
                launch.end(RUN, record, "fail", queue_stop=reason,
                           gpu_conflicts=conflicts, gpu_pids_after_stop=remaining)
            if proc.returncode or status.get("status") != "ok":
                (STATE / f"{record}.failed").write_text(f"{host} {proc.returncode} {reason}\n", encoding="utf-8")
            print(f"{host} {record} rc={proc.returncode} stop={reason} "
                  f"gpu_conflicts={conflicts} gpu_pids_after_stop={remaining}", flush=True)
    finally:
        for path in reservations:
            path.unlink(missing_ok=True)
        lock.rmdir()


def main():
    host, = sys.argv[1:]
    idle_since = {}
    print(f"{host} waiting for eligible GPUs", flush=True)
    while not all(launch_status(f"{method}_eval").get("status") == "ok" for method in METHODS):
        try:
            current = gpu_state()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"{host} GPU query failed: {exc}", flush=True)
            idle_since.clear()
            time.sleep(60)
            continue
        now = time.monotonic()
        idle_since = {index: idle_since.get(index, now) for index, state in current.items() if is_idle(state)}
        idle = sorted(index for index, since in idle_since.items() if now - since >= IDLE_SECONDS)
        job = select(host, idle)
        if job:
            try:
                run_method(host, *job)
            except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"{host} job dispatch failed: {exc}", flush=True)
            idle_since.clear()
        time.sleep(POLL_SECONDS)


def is_idle(state):
    pids, used, util = state
    return not pids and used < 100 and util == 0


if __name__ == "__main__":
    main()
