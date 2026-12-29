"""Check real RoMa tensor sizes, loss gradients and the sparse coarse allocator peak."""

import json
import os
from pathlib import Path

import torch

from finetune import config
from finetune.data import PairSet
from finetune.models.roma import Model
from finetune.parts.consistency import SCALES, coarse_cycle, data_kw, fine_cycle, normalized_transform
from workbench.dataset import Dataset
from workbench.launch import require_clean


def main():
    require_clean()
    weights = os.environ["MOON_WEIGHTS"]
    data = Path(os.environ["MOON_DATA_V2"])
    run = Path("runs/E73")
    val = Dataset(data)
    assert len(val.pairs("val")) == 980 and not val.labelled("val")
    assert len(val.labelled("test")) == 1605
    cfg = config.load(run / "configs/cmrw.toml")
    torch.manual_seed(0)
    model = Model(cfg, weights, device="cuda")
    train = PairSet(data, "train", model.resize, **model.input, **data_kw(cfg["consistency"]))
    assert len(train) == 6909
    example = train[0]
    opt, sar, transformed = (example[name][None].cuda() for name in ("image0", "image1", "image0_warped"))
    transform = normalized_transform(example["T"][None].float().cuda())
    with torch.no_grad():
        first, second = model.forward(opt, sar), model.forward(sar, transformed)
    out, inbound = (hop[16]["gm_cls"].requires_grad_() for hop in (first, second))
    assert out.shape == inbound.shape == (1, 4096, 40, 40)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss = coarse_cycle(out, inbound, transform)
    gradients = torch.autograd.grad(loss, (out, inbound))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert all(grad.isfinite().all() and grad.count_nonzero() > 0 for grad in gradients)
    rows = {"gm": {"shape": list(out.shape), "sparse_peak_increment_bytes": peak,
                   "loss": float(loss), "gradient_norms": [float(grad.norm()) for grad in gradients]}}
    for scale, size in zip(SCALES, (40, 70, 140, 280, 560)):
        out, inbound = (hop[scale]["flow"].requires_grad_() for hop in (first, second))
        assert out.shape == inbound.shape == (1, 2, size, size)
        loss = fine_cycle(out, inbound, transform, scale)
        gradients = torch.autograd.grad(loss, (out, inbound))
        assert all(grad.isfinite().all() and grad.count_nonzero() > 0 for grad in gradients)
        rows[str(scale)] = {"shape": list(out.shape), "loss": float(loss),
                            "gradient_norms": [float(grad.norm()) for grad in gradients]}
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
