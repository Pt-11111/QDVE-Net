"""Minibatch operations for the four combinations of grouped quality and RFA."""
import math

import numpy as np
import torch

from inputs import CFG, encode_environment
from qdve_net import objective
from rfa import sample_rows


def training_batch(images, views, bank, scaler, *, rng, generator, rfa=True, quality=True):
    """Inputs on CPU, except that images and views may share another torch device.

    bank is a [4,B,340] array indexed in exactly the same order as images. RFA selects
    a recomputed history per pair. Generic masking is applied subsequently in every arm.
    """
    data = sample_rows(bank, rng, rfa)
    if len(data) != len(images) or len(views) != len(images):
        raise ValueError("Sample counts do not match")
    device = images.device

    def uniform(*shape):
        return torch.rand(shape, device=device, generator=generator)

    n, width = data.shape
    missing = ((uniform(n, width) < CFG["feature_mask_probability"]) |
               (uniform(n, 1) < CFG["environment_mask_probability"]))
    data[missing.cpu().numpy()] = np.nan
    encoded, _ = encode_environment(data, scaler, quality=quality)
    views = views.bool() & (uniform(n, 2) >= CFG["view_mask_probability"])
    pixels = images.float() / 255
    flip = uniform(n) < CFG["horizontal_flip_probability"]
    pixels[flip] = pixels[flip].flip(-2)
    low, high = CFG["brightness_range"]
    factor = low + (high - low) * uniform(n, 1, 1, 1, 1)
    pixels = (pixels * factor).clamp(0, 1) * 255
    return pixels, torch.from_numpy(encoded).to(device), views


def optimizer_and_schedule(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                                  weight_decay=CFG["weight_decay"])
    warmup = CFG["warmup_epochs"]
    minimum = CFG["minimum_lr_ratio"]

    def rate(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, CFG["max_epochs"] - warmup)
        return minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def train_step(model, optimizer, batch, targets):
    """One full-precision step. Call scheduler.step() after the last batch of an epoch."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = objective(model(*batch), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite classification loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["gradient_clip_norm"])
    optimizer.step()
    return loss.detach().item()
