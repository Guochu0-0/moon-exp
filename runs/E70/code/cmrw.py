"""Shared ViT-S/14 and shifted-window matching Transformer for PSC6K."""

import math
import os
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from psc6k import GRID_SIZE, INPUT_SIZE, grid_xy


WIDTH = 128


def load_backbone(source, revision, weights):
    source = Path(source).resolve()
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=30).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True, timeout=30)
    if head != revision or dirty:
        raise ValueError(f"Expected clean DINOv2 revision {revision} at {source}, got {head}")
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(source))
    from dinov2.models.vision_transformer import vit_small

    backbone = vit_small(img_size=518, patch_size=14, init_values=1.0, block_chunks=0)
    backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return backbone


def windows(tokens, side):
    batch, _, _, channels = tokens.shape
    tiles = GRID_SIZE // side
    return (tokens.reshape(batch, tiles, side, tiles, side, channels)
            .permute(0, 1, 3, 2, 4, 5).reshape(batch, tiles**2, side**2, channels))


def merge_windows(tokens, side):
    batch, _, _, channels = tokens.shape
    tiles = GRID_SIZE // side
    return (tokens.reshape(batch, tiles, tiles, side, side, channels)
            .permute(0, 1, 3, 2, 4, 5).reshape(batch, GRID_SIZE, GRID_SIZE, channels))


class WindowAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, source, target, mask):
        # The window axis is the attention head axis for SDPA, with separate sequences per window.
        message = F.scaled_dot_product_attention(self.query(source), self.key(target), self.value(target), mask)
        return self.norm(self.output(message))


class MatchingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = WindowAttention()
        self.cross_attention = WindowAttention()
        self.ffn = nn.Sequential(nn.Linear(2 * WIDTH, 4 * WIDTH, bias=False), nn.GELU(),
                                 nn.Linear(4 * WIDTH, WIDTH, bias=False), nn.LayerNorm(WIDTH))

    def forward(self, pair, mask):
        source = pair + self.self_attention(pair, pair, mask)
        left, right = pair.chunk(2, dim=0)
        opposite = torch.cat((right, left), dim=0)
        message = self.cross_attention(source, opposite, mask)
        return source + self.ffn(torch.cat((source, message), dim=-1))


class CMRW(nn.Module):
    def __init__(self, backbone, side):
        super().__init__()
        if side < 2 or side % 2 != 0 or GRID_SIZE % side != 0:
            raise ValueError("Matching window side must tile the patch grid and support a half-window shift")
        self.backbone, self.side = backbone, side
        self.projection = nn.Linear(384, WIDTH)
        self.blocks = nn.ModuleList(MatchingBlock() for _ in range(6))
        for module in self.blocks.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

        axis = (torch.arange(GRID_SIZE) % side + 1) * (2 * math.pi / side)
        frequency = 10000 ** (2 * (torch.arange(WIDTH // 2) // 2) / (WIDTH // 2))
        phase = axis[:, None] / frequency
        pos = torch.stack((phase[:, 0::2].sin(), phase[:, 1::2].cos()), dim=-1).flatten(1)
        position = torch.cat((pos[:, None, :].expand(-1, GRID_SIZE, -1),
                              pos[None, :, :].expand(GRID_SIZE, -1, -1)), dim=-1)
        self.register_buffer("position", position, persistent=False)

        region = torch.zeros((1, GRID_SIZE, GRID_SIZE, 1), dtype=torch.int64)
        segments = (slice(0, -side), slice(-side, -side // 2), slice(-side // 2, None))
        for y, row in enumerate(segments):
            for x, column in enumerate(segments):
                region[:, row, column, :] = 3 * y + x
        win = windows(region, side).squeeze(-1)
        self.register_buffer("shift_mask", win[..., :, None] == win[..., None, :], persistent=False)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)
        self.register_buffer("xy", grid_xy(GRID_SIZE).reshape(-1, 2), persistent=False)

    def encode(self, images):
        batch, views = images.shape[:2]
        images = (images.reshape(-1, 3, INPUT_SIZE, INPUT_SIZE).float() / 255 - self.mean) / self.std
        features = self.backbone.forward_features(images)["x_norm_patchtokens"]
        features = self.projection(features).reshape(batch, views, GRID_SIZE, GRID_SIZE, WIDTH)
        return features + self.position.to(features.dtype)

    def match(self, source, target):
        pair = torch.cat((source, target), dim=0)
        for index, block in enumerate(self.blocks):
            shift = self.side // 2 if index % 2 else 0
            if shift:
                pair = pair.roll((-shift, -shift), dims=(1, 2))
            pair = block(windows(pair, self.side), self.shift_mask if shift else None)
            pair = merge_windows(pair, self.side)
            if shift:
                pair = pair.roll((shift, shift), dims=(1, 2))
        left, right = pair.flatten(1, 2).chunk(2, dim=0)
        score = (left @ right.transpose(-2, -1)).float() / math.sqrt(WIDTH)
        return score.softmax(dim=-1), score.transpose(-2, -1).softmax(dim=-1)


def cycle_nll(outbound, inbound, labels, valid):
    # Read only the labelled return column of the matrix product, one per source token.
    columns = inbound.gather(2, labels[:, None, :].expand(-1, inbound.shape[1], -1))
    probability = (outbound.float() * columns.float().transpose(-2, -1)).sum(-1)
    return ((-(probability + 1e-7).log() * valid).sum(-1) / valid.sum(-1)).mean()


def photo_smoothness(outbound, xy, photo, edge_sensitivity):
    with torch.autocast(device_type=outbound.device.type, enabled=False):
        flow = (outbound.float() @ xy - xy).transpose(1, 2).reshape(-1, 2, GRID_SIZE, GRID_SIZE)
        flow = F.interpolate(flow, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=True)
        flow = flow * ((INPUT_SIZE - 1) / (GRID_SIZE - 1))
        image = photo.float() / 255
        gradient_x = (image[..., 2:] - image[..., :-2]).abs().mean(dim=1, keepdim=True)
        gradient_y = (image[..., 2:, :] - image[..., :-2, :]).abs().mean(dim=1, keepdim=True)
        second_x = (flow[..., 2:] - 2 * flow[..., 1:-1] + flow[..., :-2]).abs()
        second_y = (flow[..., 2:, :] - 2 * flow[..., 1:-1, :] + flow[..., :-2, :]).abs()
        return ((-edge_sensitivity * gradient_x).exp() * second_x).mean() + (
            (-edge_sensitivity * gradient_y).exp() * second_y).mean()


def training_loss(model, images, labels, valid, use_cross, smooth_weight, edge_sensitivity):
    photo_f, sketch_f, photo_b, sketch_b, photo_aug, sketch_aug = model.encode(images).unbind(1)
    sources = [photo_f, photo_aug, sketch_f, sketch_aug]
    targets = [photo_aug, photo_b, sketch_aug, sketch_b]
    if use_cross:
        sources += [photo_f, sketch_f, photo_f]
        targets += [sketch_f, photo_b, sketch_b]
    forward, backward = model.match(torch.cat(sources), torch.cat(targets))
    photo_out, photo_in, sketch_out, sketch_in, *cross_hops = forward.split(len(images))
    intra = cycle_nll(photo_out, photo_in, labels, valid) + cycle_nll(sketch_out, sketch_in, labels, valid)
    cross = intra.new_zeros(())
    smooth = intra.new_zeros(())
    if use_cross:
        photo_out, sketch_in, photo_in = cross_hops
        sketch_out = backward.split(len(images))[4]
        # Both crops are shared across modalities within each leg. The pivot remains in the forward crop.
        cross = (cycle_nll(photo_out, sketch_in, labels, valid)
                 + cycle_nll(sketch_out, photo_in, labels, valid)) / 2
        if smooth_weight:
            smooth = photo_smoothness(photo_out, model.xy, images[:, 0], edge_sensitivity)
    return torch.stack((intra + cross + smooth_weight * smooth, intra, cross, smooth))


def prediction_grid(probability, xy):
    normalized = xy * (2 / (GRID_SIZE - 1)) - 1
    return (probability.float() @ normalized).transpose(1, 2).reshape(-1, 2, GRID_SIZE, GRID_SIZE)
