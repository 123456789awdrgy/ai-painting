# -*- coding: utf-8 -*-
"""Run the complete set of experiments used by the website.

Examples:
    python experiments.py --stage gallery
    python experiments.py --stage trace
    python experiments.py --stage all
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

from style_transfer import NSTConfig, prepare_image, run_transfer

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
RESULTS = ROOT / "assets" / "img" / "results"
META = ROOT / "run_meta"
RESULTS.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

CONTENTS = [
    {"id": "tuebingen", "name": "图宾根内卡河畔", "short": "图宾根", "file": "tuebingen.jpg"},
    {"id": "cat", "name": "雪地里的猫", "short": "雪地猫", "file": "cat.jpg"},
    {"id": "pearl", "name": "戴珍珠耳环的少女", "short": "少女", "file": "pearl.jpg"},
    {"id": "earthrise", "name": "地球升起", "short": "地球升起", "file": "earthrise.jpg"},
]
STYLES = [
    {"id": "candy", "name": "Candy", "short": "Candy", "file": "candy.jpg"},
    {"id": "mosaic", "name": "Mosaic", "short": "Mosaic", "file": "mosaic.jpg"},
    {"id": "udnie", "name": "Udnie", "short": "Udnie", "file": "udnie.jpg"},
    {"id": "rain", "name": "Rain Princess", "short": "Rain Princess", "file": "rain-princess.jpg"},
]
CONTENT_BY_ID = {x["id"]: x for x in CONTENTS}
STYLE_BY_ID = {x["id"]: x for x in STYLES}


def web_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def make_cfg(**overrides) -> NSTConfig:
    cfg = NSTConfig(
        content_layer="relu4_2",
        style_layers=("relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"),
        content_weight=1.0,
        style_weight=5.0e5,
        iterations=300,
        optimizer="lbfgs",
        seed=0,
        init="content",
        image_size=(480, 360),
        print_every=50,
        device="auto",
    )
    return dataclasses.replace(cfg, **overrides)


def run_and_save(
    *,
    stage: str,
    label: str,
    content_id: str,
    style_id: str,
    out_path: Path,
    cfg: NSTConfig,
    resume: bool = True,
    extra_style_id: str | None = None,
    mix_lambda: float | None = None,
    capture_at: tuple[int, ...] = (),
    capture_dir: Path | None = None,
) -> dict:
    meta_path = META / f"{stage}__{label}.json"
    if resume and meta_path.exists() and out_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames_ok = all((ROOT / f).exists() for f in meta.get("frames_web", []))
        if frames_ok:
            print(f"[skip] {stage}/{label}", flush=True)
            return meta

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if capture_dir is not None:
        capture_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run ] {stage}/{label}", flush=True)
    result = run_transfer(
        SOURCE / CONTENT_BY_ID[content_id]["file"],
        SOURCE / STYLE_BY_ID[style_id]["file"],
        out_path,
        cfg,
        capture_at=capture_at,
        capture_dir=capture_dir,
        extra_style_path=(SOURCE / STYLE_BY_ID[extra_style_id]["file"]) if extra_style_id else None,
        mix_lambda=mix_lambda if mix_lambda is not None else 0.5,
    )
    meta = {
        "stage": stage,
        "label": label,
        "content_id": content_id,
        "style_id": style_id,
        "extra_style_id": extra_style_id,
        "mix_lambda": mix_lambda,
        "out": web_path(out_path),
        "config": result["config"],
        "final": result["final"],
        "loss_history": result["loss_history"],
        "seconds": result["seconds"],
        "device": result["device"],
        "gpu_name": result["gpu_name"],
        "peak_gpu_mb": result["peak_gpu_mb"],
        "frames_web": [web_path(ROOT / f) for f in result["frames"]],
        "content_name": CONTENT_BY_ID[content_id]["name"],
        "style_name": STYLE_BY_ID[style_id]["name"],
        "extra_style_name": STYLE_BY_ID[extra_style_id]["name"] if extra_style_id else None,
    }
    if capture_dir is not None:
        meta["capture_dir"] = web_path(capture_dir)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"       {result['seconds']:.1f}s  content={result['final']['content']:.4f}  "
        f"style={result['final']['style']:.2e}  peak={result['peak_gpu_mb'] or 0:.0f}MB",
        flush=True,
    )
    return meta


def prepare_sources() -> None:
    """Create smaller copies of the eight source images for the website."""
    out_dir = ROOT / "assets" / "img" / "source"
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in CONTENTS:
        image = prepare_image(SOURCE / item["file"], (800, 600), crop=True)
        image.save(out_dir / f"content_{item['id']}.jpg", quality=88)
    for item in STYLES:
        image = Image.open(SOURCE / item["file"]).convert("RGB")
        image.thumbnail((900, 900), Image.Resampling.LANCZOS)
        image.save(out_dir / f"style_{item['id']}.jpg", quality=88)
    print("sources prepared", flush=True)


def stage_gallery(resume: bool) -> None:
    for content in CONTENTS:
        for style in STYLES:
            out = RESULTS / "gallery" / f"{content['id']}_{style['id']}.jpg"
            run_and_save(
                stage="gallery",
                label=f"{content['id']}_{style['id']}",
                content_id=content["id"],
                style_id=style["id"],
                out_path=out,
                cfg=make_cfg(image_size=(480, 360), style_weight=5.0e5),
                resume=resume,
            )


def stage_hero(resume: bool) -> None:
    run_and_save(
        stage="hero",
        label="tuebingen_candy",
        content_id="tuebingen",
        style_id="candy",
        out_path=ROOT / "assets" / "img" / "hero_tuebingen_candy.jpg",
        cfg=make_cfg(image_size=(720, 540), style_weight=5.0e5),
        resume=resume,
    )


def stage_trace(resume: bool) -> None:
    out = RESULTS / "trace" / "tuebingen_candy_300.jpg"
    run_and_save(
        stage="trace",
        label="tuebingen_candy",
        content_id="tuebingen",
        style_id="candy",
        out_path=out,
        cfg=make_cfg(image_size=(480, 360), style_weight=5.0e5, print_every=5),
        resume=resume,
        capture_at=(1, 5, 20, 50, 100, 200, 300),
        capture_dir=RESULTS / "trace" / "frames",
    )


def stage_weights(resume: bool) -> None:
    for label, beta in [("1e4", 1.0e4), ("1e5", 1.0e5), ("5e5", 5.0e5), ("2e6", 2.0e6)]:
        run_and_save(
            stage="weights",
            label=label,
            content_id="tuebingen",
            style_id="candy",
            out_path=RESULTS / "weights" / f"beta_{label}.jpg",
            cfg=make_cfg(image_size=(480, 360), style_weight=beta),
            resume=resume,
        )


def stage_content_layers(resume: bool) -> None:
    for layer in ["relu2_2", "relu3_2", "relu4_2", "relu5_2"]:
        run_and_save(
            stage="content_layers",
            label=layer,
            content_id="tuebingen",
            style_id="candy",
            out_path=RESULTS / "content_layers" / f"{layer}.jpg",
            cfg=make_cfg(image_size=(480, 360), content_layer=layer),
            resume=resume,
        )


def stage_style_layers(resume: bool) -> None:
    sets = {
        "shallow": ("relu1_1", "relu2_1"),
        "all": ("relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"),
        "deep": ("relu4_1", "relu5_1"),
    }
    for name, layers in sets.items():
        run_and_save(
            stage="style_layers",
            label=name,
            content_id="tuebingen",
            style_id="candy",
            out_path=RESULTS / "style_layers" / f"{name}.jpg",
            # Keep the per-layer style weight fixed at 1e5 so changing the set
            # of layers is the only variable. Total beta therefore scales with
            # the number of layers (5e5 for five, 2e5 for two). L-BFGS line
            # search diverges on the deep-only Gram terms, so all three arms
            # use Adam (lr=0.02) to keep the comparison stable and controlled.
            cfg=make_cfg(image_size=(480, 360), style_layers=layers,
                         style_weight=1.0e5 * len(layers), optimizer="adam"),
            resume=resume,
        )


def stage_mix(resume: bool) -> None:
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
        label = f"{int(round(lam * 100)):03d}"
        run_and_save(
            stage="mix",
            label=label,
            content_id="tuebingen",
            style_id="candy",
            out_path=RESULTS / "mix" / f"mix_{label}.jpg",
            cfg=make_cfg(image_size=(480, 360)),
            resume=resume,
            extra_style_id="mosaic",
            mix_lambda=lam,
        )


def aggregate() -> None:
    metas = []
    for path in sorted(META.glob("*__*.json")):
        metas.append(json.loads(path.read_text(encoding="utf-8")))
    order = {
        "hero": 0, "gallery": 1, "trace": 2, "weights": 3,
        "content_layers": 4, "style_layers": 5, "mix": 6,
    }
    metas.sort(key=lambda m: (order.get(m["stage"], 99), m["label"]))
    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
        },
        "sources": {"contents": CONTENTS, "styles": STYLES},
        "runs": metas,
    }
    (ROOT / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"results.json written: {len(metas)} runs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "sources", "gallery", "hero", "trace", "weights",
                 "content_layers", "style_layers", "mix", "aggregate"],
    )
    parser.add_argument("--force", action="store_true", help="re-run even when outputs exist")
    args = parser.parse_args()
    resume = not args.force

    stages = {
        "sources": lambda: prepare_sources(),
        "gallery": lambda: stage_gallery(resume),
        "hero": lambda: stage_hero(resume),
        "trace": lambda: stage_trace(resume),
        "weights": lambda: stage_weights(resume),
        "content_layers": lambda: stage_content_layers(resume),
        "style_layers": lambda: stage_style_layers(resume),
        "mix": lambda: stage_mix(resume),
        "aggregate": aggregate,
    }
    if args.stage == "all":
        prepare_sources()
        for name in ["hero", "gallery", "trace", "weights", "content_layers", "style_layers", "mix"]:
            stages[name]()
        aggregate()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
