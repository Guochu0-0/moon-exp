"""四卡分段恢复数据游标。另见 E74 的 probe 对训练入口做四卡集成对照。"""
import unittest

import torch
from torch.utils.data import DataLoader, DistributedSampler

from finetune.trace import Loader
from runs.E74.code.segment import restore_cursor


class Samples:
    def __len__(self):
        return 36

    def __getitem__(self, i):
        return i, torch.initial_seed() % 2**32


def fresh(rank):
    ds = Samples()
    g = torch.Generator().manual_seed(rank * 1000)
    sampler = DistributedSampler(ds, num_replicas=4, rank=rank)
    return Loader(DataLoader(ds, sampler=sampler, generator=g, num_workers=4, persistent_workers=True), g)


class CursorTest(unittest.TestCase):
    def test_resume_inside_second_epoch_and_at_boundary(self):
        for rank, count in enumerate([11, 13, 17, 18]):
            first = fresh(rank)
            continuous = iter(first)
            for _ in range(count):
                next(continuous)
            second = fresh(rank)
            restore_cursor(second, first.state())
            resumed = iter(second)
            for _ in range(14):
                torch.testing.assert_close(next(continuous), next(resumed))
