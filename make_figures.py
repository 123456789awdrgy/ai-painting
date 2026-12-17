# -*- coding: utf-8 -*-
"""Build the small comparison crops and the relu3_1 Gram-matrix plates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from style_transfer import VGG19Features, gram_matrix, pil_to_tensor, prepare_image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
GALLERY = ROOT / "assets" / "img" / "results" / "gallery"
OUT = ROOT / "assets" / "img" / "results" / "crops"
FIG = ROOT / "assets" / "img" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def make_crops() -> None:
    specs = [
        ("cat", "cat_mosaic", (60, 0, 220, 160)),
        ("pearl", "pearl_rain", (125, 0, 345, 220)),
    ]
    for content_id, stylized_name, box in specs:
        content_path = SOURCE / f"{content_id}.jpg"
        original = prepare_image(content_path, (480, 360), crop=True)
        stylized = Image.open(GALLERY / f"{stylized_name}.jpg").convert("RGB")
        suffix = stylized_name.split("_")[1]
        original.crop(box).save(OUT / f"{content_id}_original.jpg", quality=94)
        stylized.crop(box).save(OUT / f"{content_id}_{suffix}.jpg", quality=94)
        print("crop", content_id, suffix, box)


def colormap(values: np.ndarray, vmax: float) -> np.ndarray:
    stops = [
        (0.0, (244, 241, 234)),
        (0.25, (216, 201, 166)),
        (0.55, (189, 139, 49)),
        (0.8, (163, 74, 42)),
        (1.0, (28, 34, 41)),
    ]
    x = np.clip(values / vmax, 0, 1)
    out = np.zeros((*x.shape, 3), dtype=np.uint8)
    for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
        mask = (x >= x0) & (x <= x1)
        t = (x[mask] - x0) / (x1 - x0)
        for channel in range(3):
            out[..., channel][mask] = (c0[channel] + t * (c1[channel] - c0[channel])).astype(np.uint8)
    return out


def make_gram() -> None:
    style = pil_to_tensor(prepare_image(SOURCE / "candy.jpg", (480, 360), crop=False))
    output = pil_to_tensor(Image.open(GALLERY / "tuebingen_candy.jpg").convert("RGB"))
    net = VGG19Features(["relu3_1"]).eval()
    device = next(net.parameters()).device
    with torch.no_grad():
        g_style = gram_matrix(net(style.to(device))["relu3_1"])[0].cpu().numpy()
        g_output = gram_matrix(net(output.to(device))["relu3_1"])[0].cpu().numpy()

    vmax = float(np.percentile(np.concatenate([g_style.ravel(), g_output.ravel()]), 99.5))
    for name, matrix in [("gram_target", g_style), ("gram_output", g_output)]:
        image = Image.fromarray(colormap(np.maximum(matrix, 0), vmax))
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
        image.save(FIG / f"{name}.jpg", quality=92)
    mse = float(np.mean((g_style - g_output) ** 2))
    print("gram saved; relu3_1 MSE:", f"{mse:.3e}", "matrix", g_style.shape)


if __name__ == "__main__":
    make_crops()
    make_gram()
