# -*- coding: utf-8 -*-
"""Reproducible web-image pipeline for the report page.

The experiments and make_figures.py write JPG files. This script creates the
WebP/AVIF derivatives used by index.html, using only Pillow. It is deliberately
separate from the experiments so the reported timings stay clean.

    python make_web.py
    python make_web.py --no-avif
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
IMG = ROOT / "assets" / "img"

# The page displays result images at their 480x360 experiment size. Source
# images are kept at the sizes used by the page and the hero comparison.
SOURCE_SIZES = {
    "content_tuebingen.jpg": (720, 540),
    "content_cat.jpg": (640, 480),
    "content_pearl.jpg": (640, 480),
    "content_earthrise.jpg": (640, 480),
    "style_candy.jpg": (480, 360),
    "style_mosaic.jpg": (480, 360),
    "style_udnie.jpg": (480, 360),
    "style_rain.jpg": (480, 360),
}


def open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_exact(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Match the experiment's exact resize, which is a stretch for style images."""
    return image.resize(size, Image.Resampling.LANCZOS)


def save_webp(source: Path, target: Path, size: tuple[int, int] | None = None) -> int:
    image = open_rgb(source)
    if size is not None:
        image = resize_exact(image, size)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "WEBP", quality=86, method=6)
    return target.stat().st_size


def save_avif(source: Path, target: Path, size: tuple[int, int], quality: int = 50) -> int:
    image = open_rgb(source)
    image = resize_exact(image, size)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "AVIF", quality=quality, speed=6)
    return target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-avif", action="store_true", help="skip AVIF derivatives")
    args = parser.parse_args()

    written = 0
    total = 0

    # Result JPGs are already at their final size (480x360 for the main
    # figures; crops keep their crop size). Keep every result at native size.
    for jpg in sorted((IMG / "results").rglob("*.jpg")):
        total += save_webp(jpg, jpg.with_suffix(".webp"))
        written += 1

    # Source thumbnails and the hero pair.
    for jpg in sorted((IMG / "source").glob("*.jpg")):
        size = SOURCE_SIZES.get(jpg.name)
        total += save_webp(jpg, jpg.with_suffix(".webp"), size)
        written += 1

    hero = IMG / "hero_tuebingen_candy.jpg"
    if hero.exists():
        total += save_webp(hero, hero.with_suffix(".webp"), (720, 540))
        written += 1

    for jpg in sorted((IMG / "figures").glob("*.jpg")):
        total += save_webp(jpg, jpg.with_suffix(".webp"), (384, 384))
        written += 1

    if not args.no_avif:
        for source_name, target_name in (
            ("hero_tuebingen_candy.jpg", "hero_tuebingen_candy.avif"),
            ("source/content_tuebingen.jpg", "source/content_tuebingen.avif"),
        ):
            source = IMG / source_name
            if source.exists():
                total += save_avif(source, IMG / target_name, (720, 540))
                written += 1

    print(f"wrote {written} web images, {total / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
