"""Dispatch E71 on idle GPUs using the committed fine-tuning driver."""

import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

from workbench import launch


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO.parents[1]
RUN = REPO / "runs" / "E71"
STATE = ROOT / ".experiment-321"
METHODS = sorted(path.stem for path in (RUN / "configs").glob("no_*.toml"))
POLL_SECONDS = 15
IDLE_SECONDS = 30
MIN_TRAIN_SHM_BYTES = 128 * 1024**2


def gpu_state():
    def query(fields):
        output = subprocess.check_output(
            ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=12
        )
        return csv.reader(output.splitlines(), skipinitialspace=True)

    apps = Counter(uuid for uuid, _ in query("--query-compute-apps=gpu_uuid,pid"))
    devices = {}
    for index, uuid, used, util in query("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        devices[index] = (apps[uuid], int(used), int(util))
    return devices


def is_idle(entry):
    apps, used, utilization = entry
    return apps == 0 and used < 100 and utilization == 0


def status(record):
    path = RUN / "launch" / f"{record}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))[-1]
    except (FileNotFoundError, json.JSONDecodeError, IndexError):
        return {}


def pending(record):
    return (not (RUN / ".claims" / record).exists()
            and not (STATE / f"{record}.failed").exists()
            and status(record).get("status") != "ok")


def pick(phase, cards):
    if phase == "train" and len(cards) >= 4:
        for method in METHODS:
            if pending(method):
                return method, cards[:4]
    if phase == "eval" and cards:
        for method in METHODS:
            complete = (RUN / "ckpt" / method / "train.done").is_file()
            if complete and status(method).get("status") == "ok" and pending(f"{method}_eval"):
                return method, cards[:1]
    return None


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=15)
    except ProcessLookupError:
        proc.wait(timeout=15)


def dispatch(host, phase, method, cards):
    record = method if phase == "train" else f"{method}_eval"
    lock = STATE / f"{record}.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        return
    reservations = []
    try:
        (RUN / "ckpt").mkdir(exist_ok=True)
        reservations_dir = ROOT / f".gpu-reservations-{host}"
        reservations_dir.mkdir(exist_ok=True)
        logfile = RUN / "ckpt" / f"{record}_{host}_queue.log"
        with (ROOT / f".gpu-launch-{host}.lock").open("a") as gpu_lock, logfile.open("a") as log:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            paths = [reservations_dir / card for card in cards]
            current = gpu_state()
            if (not pending(record) or any(path.exists() for path in paths)
                    or any(not is_idle(current[card]) for card in cards)):
                return

            # Per-rank IPC on 160 maps /dev/shm onto this experiment's local directory.
            local_ipc = os.getenv("E71_LOCAL_IPC") if host == "160" and phase == "train" else None
            shm_path = Path(local_ipc) / "shm" if local_ipc else Path("/dev/shm")
            shm = shutil.disk_usage(shm_path)
            if phase == "train" and shm.free < MIN_TRAIN_SHM_BYTES:
                print(f"{time.strftime('%F %T %z')} {host} {record} waiting for /dev/shm "
                      f"({shm.free // 1024**2} MiB available)", flush=True)
                return
            # Preserve the DataLoader settings when moving batches through the pipe.
            transport = "pipe" if host == "160" or shm.free < 1024**3 else "shared_memory"
            env = {
                **os.environ, "GPU": ",".join(cards), "MOON_GIT_TIMEOUT": "180",
                "MOON_BATCH_TRANSPORT": transport,
            }
            driver = ["-m", "runs.E71.code.train_local_ipc"] if local_ipc else ["scripts/finetune/run.py"]
            cmd = [sys.executable, *driver, "runs/E71", "--method", method, f"--{phase}-only"]
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                for path in paths:
                    with path.open("x") as reservation:
                        reservations.append(path)
                        reservation.write(f"{proc.pid} E71/{record}\n")
            except OSError:
                stop(proc)
                raise
            finally:
                fcntl.flock(gpu_lock, fcntl.LOCK_UN)

            print(f"{host} {record} GPU={env['GPU']} PID={proc.pid} transport={transport}", flush=True)
            reason = ""
            while proc.poll() is None:
                time.sleep(POLL_SECONDS)
                if proc.poll() is not None:
                    break
                try:
                    current = gpu_state()
                    collisions = [card for card in cards if current[card][0] > 1]
                    if collisions:
                        reason = f"shared GPU: {','.join(collisions)}"
                except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
                    reason = f"GPU monitoring failed: {error}"
                if reason:
                    stop(proc)
                    break

        last = status(record)
        if last and not last.get("end"):
            launch.end(RUN, record, "fail", queue_stop=reason or f"process {proc.returncode}")
        if proc.returncode or last.get("status") != "ok":
            (STATE / f"{record}.failed").write_text(f"{host} {proc.returncode} {reason}\n", encoding="utf-8")
        print(f"{host} {record} rc={proc.returncode} {reason}", flush=True)
    finally:
        for path in reservations:
            path.unlink()
        lock.rmdir()


def main(host, phase):
    launch.require_clean(REPO)
    idle_since = {}
    suffix = "_eval" if phase == "eval" else ""
    print(f"{host} waiting for idle GPUs to {phase} E71", flush=True)
    while not all(status(f"{method}{suffix}").get("status") == "ok" for method in METHODS):
        try:
            state = gpu_state()
            now = time.monotonic()
            idle_since = {card: idle_since.get(card, now) for card, reading in state.items()
                          if is_idle(reading)}
            cards = sorted(card for card, since in idle_since.items() if now - since >= IDLE_SECONDS)
            selected = pick(phase, cards)
            if selected:
                dispatch(host, phase, *selected)
                idle_since.clear()
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"{host} {phase}: {error}", flush=True)
            idle_since.clear()
        time.sleep(POLL_SECONDS)
    print(f"{host}: E71 {phase} complete", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
