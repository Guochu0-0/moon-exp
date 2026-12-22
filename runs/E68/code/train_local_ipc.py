"""Run E68's torchrun natively, giving each training rank its own PRoot tracer."""

import os
from pathlib import Path
import sys

from scripts.finetune import run as driver


ENTRY = "runs/E68/code/train_local_ipc.py"
native_run = driver.run


def run_with_private_ipc(cmd, logfile, env, gpu=None):
    args = list(map(str, cmd))
    if args[1:3] != ["-m", "torch.distributed.run"]:
        return native_run(cmd, logfile, env, gpu)

    target = args.index("finetune.train") - 1
    if args[target] != "-m":
        raise ValueError("expected torchrun -m finetune.train")
    ipc = Path(os.environ["E68_LOCAL_IPC"])
    prefix = [str(ipc / "tools/usr/bin/proot"), "-b", f"{ipc / 'shm'}:/dev/shm"]
    wrapped = args[:target] + ["--no-python", *prefix, args[0], *args[target:]]
    rank_env = {
        **env,
        "LD_LIBRARY_PATH": os.pathsep.join(filter(None, (
            str(ipc / "tools/usr/lib/x86_64-linux-gnu"), os.getenv("LD_LIBRARY_PATH"),
        ))),
        "PROOT_TMP_DIR": str(ipc / "tmp"),
        "PATH": os.pathsep.join((os.environ["E68_NATIVE_GIT_PATH"], os.environ["PATH"])),
    }
    return native_run(wrapped, logfile, rank_env, gpu)


if __name__ == "__main__":
    driver.ENTRY = ENTRY
    driver.run = run_with_private_ipc
    driver.main()
