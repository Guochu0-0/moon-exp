"""Keep E65's four training GPUs through the handoff between methods."""

import argparse
import os
import socket
import time

from eval_queue import CLAIMS, R, gpu_query, run

GPUS = "0,1,2,3"


def gpu_processes():
    return set(gpu_query(GPUS, "--query-compute-apps=gpu_uuid,pid").splitlines())


def reserve(torch, previous):
    contexts = []
    holder = set()
    for device in range(4):
        before = gpu_processes()
        if before - previous - holder:
            raise RuntimeError("Another job started on the four GPUs")
        with torch.cuda.device(device):
            contexts.append(torch.zeros(1, device=f"cuda:{device}"))
            torch.cuda.synchronize()
        added = gpu_processes() - before
        if len(added) != 1:
            raise RuntimeError(f"Cannot verify reservation on GPU {device}: {added}")
        holder.update(added)
    if len({row.rsplit(",", 1)[-1].strip() for row in holder}) != 1:
        raise RuntimeError("GPU reservations do not belong to a single process")
    return contexts, holder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after", required=True, choices=run.methods(R))
    parser.add_argument("--previous-pids", required=True, type=int, nargs=4)
    args = parser.parse_args()
    os.environ.update(GPU=GPUS, CUDA_VISIBLE_DEVICES=GPUS, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    import torch

    previous = {row for row in gpu_processes() if int(row.rsplit(",", 1)[-1]) in args.previous_pids}
    lock = CLAIMS / f"continuous_train_{socket.gethostname()}"
    lock.mkdir()
    try:
        contexts, holder = reserve(torch, previous)
        run.log(f"Reserved GPU {GPUS} across E65 training runs")
        while not (R / "ckpt" / args.after / "train.done").is_file() or gpu_processes() & previous:
            if gpu_processes() - previous - holder:
                raise RuntimeError("Another job started during the E65 handoff")
            time.sleep(5)

        def check_reservation():
            if gpu_processes() != holder:
                raise run.EvaluationError("E65 does not have exclusive use of the four GPUs")

        class ReservedJob(run.Job):
            def sh(self, cmd, logname, gpu=True):
                if gpu:
                    check_reservation()
                super().sh(cmd, logname, gpu=gpu)

        run.Job = ReservedJob
        run.ENTRY = "runs/E65/code/continuous_train.py"
        while True:
            remaining = [m for m in run.methods(R) if not (R / "ckpt" / m / "train.done").is_file()]
            if not remaining:
                break
            check_reservation()
            ready = [m for m in remaining if not (CLAIMS / m).is_dir()]
            if ready:
                run.main([str(R), "--method", ready[0], "--train-only"])
            else:
                time.sleep(5)
        del contexts
        run.log("E65 training complete; releasing all four GPUs")
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
