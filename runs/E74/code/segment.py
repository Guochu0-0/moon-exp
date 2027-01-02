"""E74 的四卡分段入口。每卡独立保存，推理存档仍由训练入口照常写。"""
import argparse
from pathlib import Path

import torch

from finetune import train
from finetune.trace import rng_state, set_rng_state


class Segment:
    def __init__(self, out, begin):
        self.out, self.begin = Path(out), begin

    def path(self, step):
        return self.out / f"state_{step}_{self.rank}.pt"

    def start(self, cfg, rank, model, optim, loader, rng, terms, halt):
        assert cfg["run"]["ddp"] == 4 and cfg["run"]["workers"] == 4
        self.cfg, self.rank = cfg, rank
        self.model, self.optim, self.loader = model, optim, loader
        self.rng, self.term, self.halt = rng, dict(terms)["rloo"], halt
        if self.begin:
            state = torch.load(self.path(self.begin), map_location="cpu")
            assert (state["cfg"], state["rank"], state["step"]) == (cfg, rank, self.begin)
            model.load_state_dict(state["model"])
            optim.load_state_dict(state["optim"])
            self.term.load_state_dict(state["rloo"])
            halt.buf, halt.calls = state["halt"]
            restore_cursor(loader, state["cursor"])
            set_rng_state(state["rng"], rng)
        return self.begin

    def save(self, step, final):
        if not final and step != 12 and step not in (250, 1000, 3000, 6000):
            return
        path = self.path(step)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(cfg=self.cfg, step=step, rank=self.rank, model=self.model.state_dict(),
                        optim=self.optim.state_dict(), rloo=self.term.state_dict(),
                        halt=(self.halt.buf, self.halt.calls), cursor=self.loader.state(),
                        rng=rng_state(self.rng)), tmp)
        tmp.replace(path)


def restore_cursor(loader, cursor):
    # persistent_workers 只在首次迭代用初始 generator 分配 worker seed。
    # PairSet 只用该 seed 和索引做增强，DistributedSampler 由 epoch 定序。
    # 用全新的初始 generator 启动相同 worker，重放本 epoch 前缀，保持轮转位置。
    loader.epoch = cursor["epoch"]
    loader.skip = cursor["batch"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--begin", type=int, required=True)
    parser.add_argument("--out", required=True)
    args, rest = parser.parse_known_args()
    train.main(["--out", args.out, *rest], segment=Segment(args.out, args.begin))
