"""Two-hop CMRW cycles using AnyMatch-RoMa's bidirectional probabilities."""

import torch
from torch.nn import functional as F

from geometry import grid, inside, project, resized_crop, warp


def common_probability(logits, side):
    batch, anchors, height, width = logits.shape
    anchor_side = int(anchors ** 0.5)
    if anchors != anchor_side ** 2 or anchor_side % side:
        raise ValueError(f"Cannot aggregate {anchors} RoMa anchors on a {side}² target grid")
    factor = anchor_side // side
    probabilities = logits.float().softmax(dim=1)
    probabilities = probabilities.reshape(batch, side, factor, side, factor, height, width).sum((2, 4))
    probabilities = F.interpolate(probabilities.flatten(1, 2), (side, side), mode="bilinear", align_corners=False)
    return probabilities.flatten(2).transpose(1, 2)


def move_probability(probabilities, displacement, side):
    """Splat native anchor mass into the displaced target cells using bilinear weights."""
    axis = torch.arange(side, device=probabilities.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    x = (x.flatten() + displacement[..., 0, None] * (side / 2)).clamp(0, side - 1)
    y = (y.flatten() + displacement[..., 1, None] * (side / 2)).clamp(0, side - 1)
    x0, y0 = x.floor(), y.floor()
    dx, dy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp_max(side - 1), (y0 + 1).clamp_max(side - 1)
    out = torch.zeros_like(probabilities)
    for xi, wx in ((x0, 1 - dx), (x1, dx)):
        for yi, wy in ((y0, 1 - dy), (y1, dy)):
            out = out.scatter_add(-1, yi * side + xi, probabilities * wx * wy)
    return out


def transition(predict, source, target, side):
    outputs = predict(source, target)
    probabilities = common_probability(outputs[16]["gm_cls"], side)
    # Native RoMa detaches between levels. Sum the five local corrections so
    # the walk can train every refinement level and the original anchor head.
    displacement = sum(F.interpolate((layer["flow"] - layer["flow_pre_delta"]).float(),
                                     size=(side, side), mode="bilinear", align_corners=False)
                       for layer in outputs.values())
    return move_probability(probabilities, displacement.flatten(2).transpose(1, 2), side)


def crop_views(opt, sar, side, rng):
    xy = grid(side, side, opt).reshape(-1, 2)
    while True:
        forward = resized_crop(rng, opt)
        back = resized_crop(rng, opt)
        target_xy = project(torch.linalg.solve(back, forward), xy)
        valid = inside(target_xy)
        if valid.any():
            break
    coords = ((target_xy + 1) * (side / 2)).long().clamp(0, side - 1)
    labels = coords[:, 1] * side + coords[:, 0]
    return (warp(opt, forward), warp(sar, forward), warp(opt, back), warp(sar, back),
            target_xy, valid, labels, xy)


def cycle_nll(outbound, inbound, labels, valid):
    columns = inbound.index_select(-1, labels).transpose(1, 2)
    return -(outbound * columns).sum(dim=-1)[:, valid].clamp_min(1e-7).log().mean()


def smoothness(probabilities, xy, optical, side, edge_sensitivity):
    displacement = (probabilities.float() @ xy - xy).transpose(1, 2).reshape(-1, 2, side, side)
    height, width = optical.shape[-2:]
    flow = F.interpolate(displacement, (height, width), mode="bilinear", align_corners=False) * 256
    grad_x = (optical[..., 2:] - optical[..., :-2]).abs()
    grad_y = (optical[..., 2:, :] - optical[..., :-2, :]).abs()
    flow_x = (flow[..., 2:] - 2 * flow[..., 1:-1] + flow[..., :-2]).abs()
    flow_y = (flow[..., 2:, :] - 2 * flow[..., 1:-1, :] + flow[..., :-2, :]).abs()
    return (torch.exp(-edge_sensitivity * grad_x) * flow_x).mean() + (
        torch.exp(-edge_sensitivity * grad_y) * flow_y).mean()


def losses(predict, optical, sar, rng, stage, smooth_weight, settings):
    side = settings["node_side"]
    intra_weight = settings.get("intra_weight", 1.0)
    cross_weight = settings.get("cross_weight", 0.5)
    opt_f, sar_f, opt_b, sar_b, _, valid, labels, xy = crop_views(optical, sar, side, rng)

    def match(source, target):
        return transition(predict, source, target, side)

    for name, image, forward, back in (("opt", optical, opt_f, opt_b), ("sar", sar, sar_f, sar_b)):
        pivot = warp(image, resized_crop(rng, image))
        loss = cycle_nll(match(forward, pivot), match(pivot, back), labels, valid)
        yield loss if intra_weight == 1.0 else loss * intra_weight, {"intra_" + name: loss.detach()}

    if stage >= 2:
        opt_sar = match(opt_f, sar_f)
        cycle = cycle_nll(opt_sar, match(sar_f, opt_b), labels, valid)
        edge = smoothness(opt_sar, xy, opt_f, side, settings["edge_sensitivity"]) if smooth_weight else cycle.new_zeros(())
        yield cycle * cross_weight + edge * smooth_weight, {"cross_opt": cycle.detach(), "smooth": edge.detach()}
        cycle = cycle_nll(match(sar_f, opt_f), match(opt_f, sar_b), labels, valid)
        yield cycle * cross_weight, {"cross_sar": cycle.detach()}


def validation(predict, optical, sar, rng, settings):
    side = settings["node_side"]
    opt_f, sar_f, opt_b, sar_b, target, valid, _, xy = crop_views(optical, sar, side, rng)
    errors = {}
    for name, source, dest in (("opt", opt_f, opt_b), ("sar", sar_f, sar_b)):
        match = transition(predict, source, dest, side)
        errors[f"epe_{name}"] = ((match @ xy - target).norm(dim=-1)[:, valid].mean() * 256).item()
    return errors
