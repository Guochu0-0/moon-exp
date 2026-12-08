"""Use the pinned SSHNet-IHN with the training losses from its public loop."""
import subprocess
import sys
from types import ModuleType

import torch
from kornia.geometry import get_perspective_transform, warp_perspective

from geometry import corners_to_homography


def load_upstream(path, expected_commit):
    commit = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"], text=True
    ).splitlines()
    if commit != [str(path), expected_commit]:
        raise RuntimeError(f"Initialize SSHNet submodule at {expected_commit}")
    if subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", "HEAD"]):
        raise RuntimeError("SSHNet submodule has tracked changes")
    sys.path.insert(0, str(path))

    # torchgeometry's DLT calls torch.gesv, removed from current PyTorch.
    # Kornia solves the same equations and expects contiguous corner tensors.
    geometry = ModuleType("torchgeometry")
    geometry.get_perspective_transform = lambda source, target: get_perspective_transform(
        source.contiguous(), target.contiguous()
    )
    sys.modules["torchgeometry"] = geometry
    # Upstream imports this extension unconditionally, but only RHWF calls it.
    sys.modules.setdefault("at_cuda", ModuleType("at_cuda"))


def image_batch(image):
    return image.to("cuda", non_blocking=True)[:, None].expand(-1, 3, -1, -1).contiguous()


def native_images(batch):
    return image_batch(batch[:, 0]), image_batch(batch[:, 1])


def same_images(batch):
    warped, clean, offsets = batch
    return image_batch(warped), image_batch(clean), offsets.to("cuda", non_blocking=True)


def same_predictions(model, optical, sar, iters):
    optical_warped, optical_clean, gt_optical = same_images(optical)
    sar_warped, sar_clean, gt_sar = same_images(sar)
    with torch.no_grad():
        optical_warped = model.modal_trans(optical_warped)
        optical_clean = model.modal_trans(optical_clean)
    return (
        (model.homo_estimator(optical_warped, optical_clean, iters=iters), gt_optical),
        (model.homo_estimator(sar_warped, sar_clean, iters=iters), gt_sar),
    )


def update(model, optimizer, scheduler, lpips, correlation, batch, cfg):
    from utils.homo_utils import sequence_loss

    _, native, optical_same, sar_same = batch
    optimizer.zero_grad()
    same = same_predictions(model, optical_same, sar_same, cfg["iters"])
    opt_loss, sar_loss = (sequence_loss(pred, gt) for pred, gt in same)
    optical, sar = native_images(native)
    translated = model.modal_trans(optical)
    size = cfg["image_size"]
    with torch.no_grad():
        offsets = model.homo_estimator(translated.detach(), sar, iters=cfg["iters"])[-1]
        matrix = corners_to_homography(offsets, size)
        mask = warp_perspective(torch.ones_like(sar), matrix, (size, size))
    aligned = warp_perspective(translated, matrix, (size, size))
    target = sar * mask
    trans_loss = lpips(aligned, target).mean()
    features = model.homo_estimator.fnet
    feature_loss = correlation(features(aligned), features(target)).mean()
    losses = {"optical": opt_loss, "sar": sar_loss, "perceptual": trans_loss, "correlation": feature_loss}
    total = opt_loss + sar_loss + trans_loss + feature_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite SSHNet loss")
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return {key: float(value.detach()) for key, value in losses.items()}
