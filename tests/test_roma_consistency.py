from pathlib import Path

import numpy as np
import pytest
import torch

from finetune import augment, config, data

from finetune.parts.consistency import coarse_cycle, equivariance_loss, fine_cycle, normalized_transform
from finetune.parts.pseudo import grid


IDENTITY = torch.eye(2, 3).unsqueeze(0)


@pytest.mark.parametrize("method", ("cmrw", "dcflow"))
def test_experiment_config_loads_one_training_signal(method):
    repo = Path(__file__).resolve().parents[1]
    cfg = config.load(repo / "runs" / "E73" / "configs" / f"{method}.toml")
    assert config.parts_of(cfg) == ["consistency"]
    assert cfg["consistency"]["method"] == method
    assert cfg["optim"]["batch"] == 4 and cfg["optim"]["steps"] == 8000


def test_dataset_keeps_originals_and_applies_one_affine_before_resize(monkeypatch):
    original = np.arange(64, dtype=np.float32).reshape(8, 8)
    transform = np.array([[1, 0, 2], [0, 1, 0]], dtype=float)

    class Images:
        def pairs(self, split, labelled_only):
            return ["R/p"]

        def optical(self, split, pair):
            return original

        def sar(self, split, pair):
            return original + 100

    monkeypatch.setattr(data, "Data", lambda root: Images())
    monkeypatch.setattr(data.inputs, "get", lambda *_: lambda image: image)
    monkeypatch.setattr(augment, "sample_T", lambda rng, **kw: transform)
    sample = data.PairSet(".", "train", lambda x: x[::2, ::2], affine_views=True)[0]
    torch.testing.assert_close(sample["T"], torch.from_numpy(transform))
    for i, image in enumerate((original, original + 100)):
        torch.testing.assert_close(sample[f"image{i}"], torch.from_numpy(image[::2, ::2])[None])
        torch.testing.assert_close(sample[f"image{i}_warped"], torch.from_numpy(augment.warp(image, transform)[::2, ::2])[None])


def test_sparse_cycle_matches_dense_value_and_both_gradients():
    torch.manual_seed(12)
    first = torch.randn(1, 9, 2, 2, requires_grad=True)
    second = torch.randn_like(first, requires_grad=True)
    transform = IDENTITY.clone()
    transform[0, 0, 2] = 0.2
    from torch.nn.functional import interpolate
    from finetune.parts.pseudo import affine_gt, soft_anchor_target

    target, valid = affine_gt(transform, 2, 2)
    labels = soft_anchor_target(target, 3).flatten(2).transpose(1, 2)
    outbound = first.softmax(1).flatten(2).transpose(1, 2)
    inbound = interpolate(second.softmax(1), (3, 3), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)
    expected = -(labels * (outbound @ inbound).log()).sum(-1)[valid.flatten(1).bool()].mean()
    actual = coarse_cycle(first, second, transform, chunk_size=3)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(torch.autograd.grad(actual, (first, second)),
                                          torch.autograd.grad(expected, (first, second))):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_fine_cycle_trains_both_hops_and_masks_the_sampling_boundary():
    xy = grid(4, 4, "cpu").permute(2, 0, 1)[None]
    first = (xy + 0.1).requires_grad_()
    second = (xy + 0.2).requires_grad_()
    loss = fine_cycle(first, second, IDENTITY, 4)
    first_grad, second_grad = torch.autograd.grad(loss, (first, second))
    assert first_grad[..., :3, :3].count_nonzero() == 18
    assert first_grad[..., -1, :].count_nonzero() == 0
    assert first_grad[..., :, -1].count_nonzero() == 0
    assert second_grad.count_nonzero() > 0


def test_dcflow_trims_exactly_and_does_not_backpropagate_teacher():
    xy = grid(1, 5, "cpu").permute(2, 0, 1)[None]
    baseline = xy.clone().requires_grad_()
    pred = (xy + torch.tensor([1, 2, 3, 4, 20]) / 256).requires_grad_()
    loss = equivariance_loss(pred, baseline, IDENTITY, IDENTITY)
    torch.testing.assert_close(loss, torch.tensor(5.0))
    loss.backward()
    assert baseline.grad is None
    assert pred.grad[..., -1].count_nonzero() == 0
    transform = normalized_transform(torch.tensor([[[1., 0., 128.], [0., 1., -64.]]]))
    torch.testing.assert_close(transform[0, :, 2], torch.tensor([0.5, -0.25]))
