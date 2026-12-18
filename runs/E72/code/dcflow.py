"""DCFlow's translator, decoupled losses and affine consistency on RoMa."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from finetune.models.roma import _norm
from finetune.parts.rloo import anchor_flow
from geometry import grid, inside, project, sample, synthetic_affine, warp


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU())


class Translator(nn.Module):
    def __init__(self, width):
        super().__init__()
        widths = [width * 2 ** i for i in range(4)]
        self.down = nn.ModuleList(conv_block(i, o) for i, o in zip([1, *widths], widths))
        self.up = nn.ModuleList(conv_block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1]))
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        skips = []
        for block in self.down[:-1]:
            image = block(image)
            skips.append(image)
            image = F.max_pool2d(image, 2)
        image = self.down[-1](image)
        for block, skip in zip(self.up, reversed(skips)):
            image = F.interpolate(image, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            image = block(torch.cat((image, skip), dim=1))
        return self.output(image).sigmoid()


class Perceptual(nn.Module):
    def __init__(self, layers):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        self.layers = tuple(layers)
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:max(layers) + 1]
        self.requires_grad_(False)

    def forward(self, prediction, target, valid):
        both = _norm(torch.cat((prediction, target)))
        terms = []
        for index, layer in enumerate(self.features):
            both = layer(both)
            if index in self.layers:
                first, second = both.chunk(2)
                weights = F.interpolate(valid.float(), size=first.shape[-2:], mode="area")
                error = (first.float() - second.float()).square().mean(dim=1, keepdim=True)
                terms.append((error * weights).sum() / weights.sum().clamp_min(1))
        return torch.stack(terms).mean()


@contextmanager
def frozen(params):
    for parameter in params:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter in params:
            parameter.requires_grad_(True)


def geometry_error(output, target, trim):
    height, width = output.shape[-2:]
    xy = grid(height, width, output)
    coordinates, valid = target(xy)
    residual = (output.float().permute(0, 2, 3, 1) - coordinates) * 256
    valid_pixels = residual.abs().sum(-1)[0][valid]
    if not valid_pixels.numel():
        if trim:
            return residual.sum() * 0
        raise ValueError("No valid pixels for synthetic Val transform")
    if trim:
        count = max(1, int((1 - trim) * valid_pixels.numel()))
        return valid_pixels.topk(count, largest=False, sorted=False).values.mean()
    return residual.norm(dim=-1)[0][valid].mean()


def sequence_loss(outputs, target, settings):
    logits = outputs[16]["gm_cls"].float()
    anchors = anchor_flow(logits.softmax(dim=1), logits.argmax(dim=1))
    predictions = [anchors, *(layer["flow"] for layer in outputs.values())]
    weights = [settings["sequence_decay"] ** i for i in reversed(range(len(predictions)))]
    return sum(weight * geometry_error(prediction, target, settings["trim_fraction"])
               for prediction, weight in zip(predictions, weights)) / sum(weights)


def synthetic_target(transform):
    def target(xy):
        coordinates = project(transform, xy)
        return coordinates, inside(coordinates)
    return target


def consistency_target(baseline, transform, inverse):
    def target(xy):
        original = project(inverse, xy)
        matched = sample(baseline, original[None], padding="border")[0].permute(1, 2, 0)
        transformed = project(transform, matched)
        return transformed, inside(original) & inside(matched) & inside(transformed)
    return target


def appearance_error(predict, perceptual, translated, sar):
    correspondence = predict(sar, translated)[1]["flow"].float().permute(0, 2, 3, 1)
    aligned = sample(translated, correspondence)
    return perceptual(aligned, sar, inside(correspondence)[:, None])


def losses(predict, params, translate, perceptual, opt, sar, rng, stage, settings):
    for name, source in (("synthetic_opt", opt), ("synthetic_sar", sar)):
        transform = synthetic_affine(rng, source, settings)
        dest = warp(source, torch.linalg.inv(transform))
        if name == "synthetic_opt":
            with torch.no_grad():
                source, dest = translate(source), translate(dest)
        loss = sequence_loss(predict(source, dest), synthetic_target(transform), settings)
        yield loss, {name: loss.detach()}

    translated = translate(opt)
    with frozen(params):
        appearance = appearance_error(predict, perceptual, translated, sar)
        yield settings["perceptual_weight"] * appearance, {"perceptual": appearance.detach()}

    if stage >= 2:
        with torch.no_grad():
            baseline = predict(sar, translated.detach())[1]["flow"].float()
        transform = synthetic_affine(rng, sar, settings)
        inverse = torch.linalg.inv(transform)
        consistency = sequence_loss(predict(warp(sar, inverse), translate(warp(opt, inverse))),
                                    consistency_target(baseline, transform, inverse), settings)
        yield settings["consistency_weight"] * consistency, {"consistency": consistency.detach()}


def validation(predict, translate, perceptual, opt, sar, rng, settings):
    errors = {}
    for name, source in (("opt", opt), ("sar", sar)):
        transform = synthetic_affine(rng, source, settings)
        dest = warp(source, torch.linalg.inv(transform))
        if name == "opt":
            source, dest = translate(source), translate(dest)
        errors[f"epe_{name}"] = geometry_error(predict(source, dest)[1]["flow"], synthetic_target(transform), 0).item()
    errors["perceptual"] = appearance_error(predict, perceptual, translate(opt), sar).item()
    return errors
