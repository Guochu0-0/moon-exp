"""Release the old single-GPU process once a specified validation is durable."""

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
sys.path.insert(0, str(REPO))
from workbench import launch


def verify_process(proc, method):
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    expected = [b"/opt/envs/loftr/bin/python", b"-u", b"runs/E72/code/train.py", method.encode()]
    if argv != expected or (proc / "cwd").resolve() != REPO:
        raise RuntimeError(f"PID {proc.name} is not the E72 {method} training process")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cmrw", "dcflow"))
    parser.add_argument("pid", type=int)
    parser.add_argument("validated_step", type=int)
    args = parser.parse_args()
    method, pid = args.method, args.pid
    proc = Path(f"/proc/{pid}")
    claim = RUN / ".claims" / f"handoff-{method}"
    claim.mkdir()
    try:
        curve = RUN / "extra" / "data" / f"{method}-validation.json"
        for _ in range(1500):
            verify_process(proc, method)
            history = json.loads(curve.read_text())["history"]
            if history[-1]["step"] >= args.validated_step:
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"Timed out waiting for Val {args.validated_step}")
        os.kill(pid, signal.SIGSTOP)
        try:
            verify_process(proc, method)
            record = json.loads((RUN / "launch" / f"{method}.json").read_text())[-1]
            if record["end"] is not None or record["host"] != socket.gethostname():
                raise RuntimeError("The open launch record does not belong to this server")
            checkpoint = torch.load(str(RUN / "ckpt" / method / "resume.pt"), map_location="cpu", mmap=True)
            state = checkpoint["state"]
            if state["history"][-1]["step"] != history[-1]["step"] or state["step"] < history[-1]["step"]:
                raise RuntimeError("The latest validation is missing from the resumable checkpoint")
            launch.end(RUN, method, "paused", step=state["step"], stage=state["stage"], complete=False,
                       reason="Restart from the validated checkpoint under the shorter E72 plan")
            os.kill(pid, signal.SIGTERM)
            print(f"Released {method} from its verified checkpoint at step {state['step']}", flush=True)
        finally:
            os.kill(pid, signal.SIGCONT)
    finally:
        claim.rmdir()


if __name__ == "__main__":
    main()
