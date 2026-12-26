"""RoMa cross-modal cycles and affine equivariance on the native output grids."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..augment import HW
from ..config import ConfigError
from .pseudo import affine_gt, robust
from .rloo import anchor_flow

PARAMS = {"method": "", "shift": 128.0, "rot": 20.0, "scale": 0.2}
MODELS = {"roma": {}}
SCALES = (16, 8, 4, 2, 1)


def fill(p):
    return p


def check(cfg):
    if cfg["consistency"]["method"] not in ("cmrw", "dcflow"):
        raise ConfigError('[consistency] method must be "cmrw" or "dcflow"')
    if any(name in cfg for name in ("aug", "common")) or cfg["model"]["train_res"] != "560":
        raise ConfigError("[consistency] requires unaugmented 560 input")


def data_kw(p):
    return dict(affine_views=True, aug_shift=p["shift"], aug_rot=p["rot"], aug_scale=p["scale"], aug_disk=True)


def normalized_transform(transform):
    linear = transform[..., :2]
    offset = linear.sum(-1) - 1 + transform[..., 2] * (2 / HW)
    return torch.cat((linear, offset[..., None]), dim=-1)


def inside(points):
    return (points.abs() < 1).all(-1)


def sparse_log_probability(outbound, inbound, labels):
    columns = inbound[:, labels].permute(1, 2, 0)
    probability = torch.bmm(columns, outbound.unsqueeze(-1)).squeeze(-1)
    return probability.clamp_min(1e-30).log()


def coarse_cycle(out_logits, in_logits, transform, chunk_size=128):
    _, channels, height, width = out_logits.shape
    side = int(channels ** 0.5)
    target, valid = affine_gt(transform, height, width)
    valid = valid[0].bool().flatten()
    outbound = out_logits[0].float().softmax(0).flatten(1).T[valid]
    in_prob = in_logits.float().softmax(1)
    inbound = F.interpolate(in_prob, (side, side), mode="bilinear", align_corners=False)[0].flatten(1).T.contiguous()
    if not valid.any():
        return (outbound.sum() + inbound.sum()) * 0

    coords = ((target.reshape(-1, 2)[valid] + 1) * (side / 2) - 0.5).clamp(0, side - 1)
    low = coords.floor().clamp_max(side - 2)
    fraction = coords - low
    x, y = low.long().unbind(-1)
    fx, fy = fraction.unbind(-1)
    labels = torch.stack((y * side + x, y * side + x + 1, (y + 1) * side + x, (y + 1) * side + x + 1), -1)
    weights = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), -1)
    # Only evaluate return probabilities for corners with a positive label.
    rows, corners = torch.where(weights > 0)
    losses = []
    for row, corner in zip(rows.split(chunk_size), corners.split(chunk_size)):
        log_prob = checkpoint(sparse_log_probability, outbound[row], inbound, labels[row, corner, None],
                              use_reentrant=False)
        losses.append(-(log_prob[:, 0] * weights[row, corner]).sum())
    return torch.stack(losses).sum() / len(outbound)


def sample_field(field, query):
    return F.grid_sample(field.float(), query, mode="bilinear", padding_mode="border",
                         align_corners=False).permute(0, 2, 3, 1)


def fine_cycle(first, second, transform, scale):
    query = first.float().permute(0, 2, 3, 1)
    target, valid = affine_gt(transform, *first.shape[-2:])
    h, w = second.shape[-2:]
    limit = query.new_tensor((1 - 1 / w, 1 - 1 / h))
    valid = valid.bool() & (query.abs() <= limit).all(-1)
    projected = sample_field(second, query)
    return robust((projected - target).norm(dim=-1)[valid], scale, projected)


def equivariance_loss(prediction, baseline, transform, inverse):
    with torch.no_grad():
        query, valid = affine_gt(inverse, *prediction.shape[-2:])
        matched = sample_field(baseline, query)
        target = matched @ transform[0, :, :2].T + transform[0, :, 2]
        valid = valid.bool() & inside(matched) & inside(target)
    errors = (prediction.float().permute(0, 2, 3, 1) - target).abs().sum(-1)[valid] * (HW / 2)
    if not errors.numel():
        return errors.sum()
    keep = errors.numel() - errors.numel() // 5
    return errors.topk(keep, largest=False, sorted=False).values.mean()


def cycle_losses(predict, source, pivot, warped, transform):
    first = checkpoint(predict, source, pivot, use_reentrant=False)
    second = checkpoint(predict, pivot, warped, use_reentrant=False)
    return [coarse_cycle(first[16]["gm_cls"], second[16]["gm_cls"], transform),
            *(fine_cycle(first[s]["flow"], second[s]["flow"], transform, s) for s in SCALES)]


def equivariance_losses(predict, sar, opt, warped_sar, warped_opt, transform):
    with torch.no_grad():
        baseline = predict(sar, opt)[1]["flow"]
        linear = torch.linalg.inv(transform[:, :, :2])
        inverse = torch.cat((linear, -linear @ transform[:, :, 2:]), dim=-1)
    outputs = predict(warped_sar, warped_opt)
    logits = outputs[16]["gm_cls"].float()
    coarse = anchor_flow(logits.softmax(1), logits.argmax(1))
    return [equivariance_loss(level, baseline, transform, inverse)
            for level in (coarse, *(outputs[s]["flow"] for s in SCALES))]


class Term:
    def __init__(self, p, model, ds):
        self.cmrw = p["method"] == "cmrw"
        self.predict = model.forward

    def __call__(self, step):
        opt, sar = step.images()
        opt_warped = step.batch["image0_warped"].to(step.device)
        sar_warped = step.batch["image1_warped"].to(step.device)
        transforms = normalized_transform(step.batch["T"].to(device=step.device, dtype=torch.float32))
        stats = []
        directions = 2 if self.cmrw else 1
        # Accumulate one sample and one direction at a time to bound peak memory.
        for i in range(step.B):
            sample = slice(i, i + 1)
            a, b = opt[sample], sar[sample]
            at, bt, transform = opt_warped[sample], sar_warped[sample], transforms[sample]
            pairs = ((a, b, at), (b, a, bt)) if self.cmrw else ((b, a, bt, at),)
            compute = cycle_losses if self.cmrw else equivariance_losses
            for inputs in pairs:
                levels = torch.stack(compute(self.predict, *inputs, transform))
                step.optim.backward(levels.mean() / (step.B * directions))
                stats.append(levels.detach())
        average = torch.stack(stats).mean(0)
        names = ("gm", *(f"s{s}" for s in SCALES))
        return average.mean(), {f"consistency_{name}": float(loss) for name, loss in zip(names, average)}, False
