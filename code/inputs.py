"""Prepare the two ordered RGB views and the environmental input to QDVE-Net."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text(encoding="utf-8"))


CFG = config("qdve_net")
SCHEMA = config("environment")
COLUMNS = SCHEMA["columns"]
NUMERIC = SCHEMA["numeric_indices"]


def prepare_image(image):
    """Resize first, then cover the timestamp and camera label with half-open boxes."""
    h, w, _ = CFG["image_shape_hwc"]
    im = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    for rect in CFG["mask_rectangles_xyxy"]:
        im.paste(tuple(CFG["mask_value_rgb"]), tuple(rect))
    return np.asarray(im)


def load_views(upper, lower):
    """Return [2,H,W,3] uint8 pixels and [2] availability. Pass None for a missing view."""
    pixels = np.zeros((2, *CFG["image_shape_hwc"]), dtype=np.uint8)
    available = np.zeros(2, dtype=bool)
    for i, path in enumerate((upper, lower)):
        if path is not None:
            with Image.open(path) as image:
                pixels[i] = prepare_image(image)
            available[i] = True
    return pixels, available


def matrix(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected an [N,{len(COLUMNS)}] matrix in environment.json order")
    return np.where(np.isfinite(x), x, np.nan)


def fit_scaler(training_rows):
    """Fit only on normally processed training records from the current split."""
    x = matrix(training_rows)
    if not len(x):
        raise ValueError("Empty training set")
    n = np.maximum(np.isfinite(x).sum(0), 1)
    mean = np.nansum(x, axis=0) / n
    sd = np.sqrt(np.nansum((x - mean) ** 2, axis=0) / n)
    return {"mean": mean.tolist(), "std": np.where(sd > 1e-6, sd, 1).tolist()}


def grouped_quality(raw):
    """Construct [N,40,7] in group order. Unknown and measured zero remain distinct."""
    raw = matrix(raw)
    q = np.zeros((len(raw), 40, 7), dtype=np.float32)
    for g, group in enumerate(SCHEMA["groups"]):
        for k, key in enumerate(("coverage_indices", "observed_indices", "fill_indices")):
            fields = raw[:, group[key]]
            count = np.isfinite(fields).sum(1)
            q[:, g, k] = np.nansum(fields.clip(0, 1), axis=1) / np.maximum(count, 1)
            q[:, g, k + 3] = count > 0
        q[:, g, 6] = np.isfinite(raw[:, group["numeric_indices"]]).mean(1)
    return q


def encode_environment(raw, scaler, quality=True):
    """Build [standardized numerical values | missing indicators | grouped quality]."""
    x = matrix(raw)
    mean, std = (np.asarray(scaler[key], dtype=float) for key in ("mean", "std"))
    if mean.shape != (len(COLUMNS),) or std.shape != mean.shape or not (std > 0).all():
        raise ValueError("Invalid column order or scale")
    values = x[:, NUMERIC]
    missing = ~np.isfinite(values)
    z = ((values - mean[NUMERIC]) / std[NUMERIC]).clip(-10, 10)
    z[missing] = 0
    q = grouped_quality(x).reshape(len(x), 280) if quality else np.zeros((len(x), 280))
    encoded = np.concatenate([z, missing, q], axis=1).astype(np.float32)
    return encoded, (~missing).any(axis=1)
