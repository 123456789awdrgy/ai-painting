# -*- coding: utf-8 -*-
"""Neural style transfer, implemented from scratch in PyTorch.

This follows the optimization formulation of Gatys, Ecker & Bethge (2015):
a pretrained VGG-19 supplies content activations and Gram-matrix style targets,
and the generated image itself is optimized (no style-specific network is trained).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# torchvision vgg19.features indices. Names follow the usual relu<block>_<n> notation.
LAYERS = {
    "relu1_1": 1,
    "relu1_2": 3,
    "relu2_1": 6,
    "relu2_2": 8,
    "relu3_1": 11,
    "relu3_2": 13,
    "relu3_3": 15,
    "relu3_4": 17,
    "relu4_1": 20,
    "relu4_2": 22,
    "relu4_3": 24,
    "relu4_4": 26,
    "relu5_1": 29,
    "relu5_2": 31,
    "relu5_3": 33,
    "relu5_4": 35,
}
DEFAULT_CONTENT_LAYERS = ["relu4_2"]
DEFAULT_STYLE_LAYERS = ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"]


@dataclass
class NSTConfig:
    content_layer: str = "relu4_2"
    style_layers: tuple[str, ...] = tuple(DEFAULT_STYLE_LAYERS)
    content_weight: float = 1.0
    style_weight: float = 5.0e5
    iterations: int = 300
    optimizer: str = "lbfgs"
    learning_rate: float = 0.02
    seed: int = 0
    init: str = "content"  # "content" or "noise"
    image_size: tuple[int, int] = (480, 360)  # width, height
    style_size: tuple[int, int] | None = None
    print_every: int = 50
    preserve_color: bool = False
    device: str = "auto"


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    return TF.to_tensor(image).unsqueeze(0)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    x = x.detach().clamp(0, 1).squeeze(0).mul(255).add_(0.5).clamp_(0, 255)
    return TF.to_pil_image(x.to(torch.uint8))


def prepare_image(path: str | Path, size: tuple[int, int], *, crop: bool) -> Image.Image:
    """Resize to (width, height); for content, center-crop to the target ratio first."""
    image = Image.open(path).convert("RGB")
    width, height = size
    if crop:
        scale = max(width / image.width, height / image.height)
        new_size = (max(width, round(image.width * scale)), max(height, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        image = TF.center_crop(image, (height, width))
    else:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def resize_exact(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return image.resize(size, Image.Resampling.LANCZOS)


class VGG19Features(torch.nn.Module):
    """VGG-19 up to relu5_4, returning selected activations from one forward pass."""

    def __init__(self, layers: list[str] | tuple[str, ...]):
        super().__init__()
        self.layers = list(dict.fromkeys(layers))
        self.idx_to_name = {LAYERS[name]: name for name in self.layers}
        self.last_index = max(self.idx_to_name)
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.features = vgg[: self.last_index + 1].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", IMAGENET_MEAN)
        self.register_buffer("std", IMAGENET_STD)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = (x - self.mean) / self.std
        out: dict[str, torch.Tensor] = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.idx_to_name:
                out[self.idx_to_name[i]] = x
        return out


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    """Channel Gram matrix, normalized by C*H*W (as in Gatys et al.)."""
    b, c, h, w = features.shape
    flat = features.view(b, c, h * w)
    return torch.bmm(flat, flat.transpose(1, 2)) / (c * h * w)


def content_loss(generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.mse_loss(generated, target)


def style_loss(generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.mse_loss(gram_matrix(generated), target)


def luminance(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def color_match(content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """Reinhard-style luminance/color moment matching, used only when requested."""
    mean_c = content.mean(dim=(2, 3), keepdim=True)
    std_c = content.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    mean_s = style.mean(dim=(2, 3), keepdim=True)
    std_s = style.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return ((content - mean_c) / std_c * std_s + mean_s).clamp(0, 1)


def run_transfer(
    content_path: str | Path,
    style_path: str | Path,
    out_path: str | Path,
    cfg: NSTConfig,
    *,
    content_tensor: torch.Tensor | None = None,
    style_tensor: torch.Tensor | None = None,
    capture_at: tuple[int, ...] = (),
    capture_dir: str | Path | None = None,
    initial_image: torch.Tensor | None = None,
    extra_style_path: str | Path | None = None,
    mix_lambda: float = 0.5,
) -> dict:
    """Run one stylization. Returns losses, timings, and paths of captured frames."""
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    csize = cfg.image_size
    ssize = cfg.style_size or csize

    if content_tensor is None:
        content_tensor = pil_to_tensor(prepare_image(content_path, csize, crop=True))
    if style_tensor is None:
        style_tensor = pil_to_tensor(prepare_image(style_path, ssize, crop=False))
    content_tensor = content_tensor.to(device)
    style_tensor = style_tensor.to(device)

    if style_tensor.shape[2:] != content_tensor.shape[2:]:
        style_tensor = torch.nn.functional.interpolate(
            style_tensor, size=content_tensor.shape[2:], mode="bilinear", align_corners=False
        )

    if cfg.preserve_color:
        style_tensor = color_match(style_tensor, content_tensor)

    all_layers = list(dict.fromkeys([cfg.content_layer, *cfg.style_layers]))
    net = VGG19Features(all_layers).to(device).eval()
    t_load = time.perf_counter()

    with torch.no_grad():
        content_feats = net(content_tensor)[cfg.content_layer]
        style_feats = net(style_tensor)
        style_targets = {name: gram_matrix(style_feats[name]) for name in cfg.style_layers}
        if extra_style_path is not None:
            extra = pil_to_tensor(prepare_image(extra_style_path, csize, crop=False)).to(device)
            if extra.shape[2:] != content_tensor.shape[2:]:
                extra = torch.nn.functional.interpolate(
                    extra, size=content_tensor.shape[2:], mode="bilinear", align_corners=False
                )
            extra_feats = net(extra)
            for name in cfg.style_layers:
                style_targets[name] = (
                    (1 - mix_lambda) * style_targets[name]
                    + mix_lambda * gram_matrix(extra_feats[name])
                )
            del extra_feats, extra
        del style_feats

    if initial_image is not None:
        generated = initial_image.clone().detach().to(device)
    elif cfg.init == "noise":
        generated = torch.rand_like(content_tensor)
    else:
        generated = content_tensor.clone() + 0.005 * torch.randn_like(content_tensor)
        generated.clamp_(0, 1)
    generated.requires_grad_(True)

    history: list[dict] = []
    frames: list[str] = []
    capture_dir = Path(capture_dir).resolve() if capture_dir else None
    if capture_dir:
        capture_dir.mkdir(parents=True, exist_ok=True)

    def compute_losses() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        feats = net(generated)
        c_loss = content_loss(feats[cfg.content_layer], content_feats)
        s_losses = {name: style_loss(feats[name], style_targets[name]) for name in cfg.style_layers}
        # Equal weight per style layer, then multiplied by the global style weight.
        s_loss = sum(s_losses.values()) / len(s_losses)
        total = cfg.content_weight * c_loss + cfg.style_weight * s_loss
        return total, {"content": c_loss, "style": s_loss, **{f"style_{k}": v for k, v in s_losses.items()}}

    if cfg.optimizer == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [generated], lr=1.0, max_iter=1, max_eval=5,
            history_size=50, line_search_fn="strong_wolfe",
        )
    else:
        optimizer = torch.optim.Adam([generated], lr=cfg.learning_rate)

    for step in range(1, cfg.iterations + 1):
        if cfg.optimizer == "lbfgs":
            def closure():
                optimizer.zero_grad(set_to_none=True)
                total, _ = compute_losses()
                total.backward()
                return total

            optimizer.step(closure)
        else:
            optimizer.zero_grad(set_to_none=True)
            total, _ = compute_losses()
            total.backward()
            optimizer.step()

        with torch.no_grad():
            generated.clamp_(0, 1)

        log_step = cfg.print_every > 0 and step % cfg.print_every == 0
        if step == 1 or log_step or step in capture_at or step == cfg.iterations:
            with torch.no_grad():
                total, parts = compute_losses()
            entry = {
                "step": step,
                "total": float(total),
                "content": float(parts["content"]),
                "style": float(parts["style"]),
            }
            history.append(entry)
            if step in capture_at and capture_dir:
                frame_path = capture_dir / f"step_{step:04d}.jpg"
                tensor_to_pil(generated).save(frame_path, quality=88)
                frames.append(str(frame_path.relative_to(ROOT)))

    elapsed = time.perf_counter() - t0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(generated).save(out_path, quality=92)

    result = {
        "config": {**asdict(cfg), "style_layers": list(cfg.style_layers)},
        "content": str(content_path),
        "style": str(style_path),
        "extra_style": str(extra_style_path) if extra_style_path else None,
        "mix_lambda": mix_lambda if extra_style_path else None,
        "output": str(out_path),
        "loss_history": history,
        "final": history[-1],
        "frames": frames,
        "seconds": elapsed,
        "vgg_load_seconds": t_load - t0,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "peak_gpu_mb": (
            torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
        ),
        "torch_threads": torch.get_num_threads(),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimization-based neural style transfer (VGG-19).")
    parser.add_argument("--content", required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--out", default="output.jpg")
    parser.add_argument("--content-layer", default="relu4_2")
    parser.add_argument("--style-layers", default="relu1_1,relu2_1,relu3_1,relu4_1,relu5_1")
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=5e5)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    parser.add_argument("--init", choices=["content", "noise"], default="content")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preserve-color", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--capture", default="", help="comma-separated iteration numbers to save")
    parser.add_argument("--save-json", default="")
    args = parser.parse_args()

    capture_at = tuple(int(s) for s in args.capture.split(",") if s.strip())
    cfg = NSTConfig(
        content_layer=args.content_layer,
        style_layers=tuple(s.strip() for s in args.style_layers.split(",") if s.strip()),
        content_weight=args.content_weight,
        style_weight=args.style_weight,
        iterations=args.iterations,
        optimizer=args.optimizer,
        init=args.init,
        seed=args.seed,
        image_size=(args.width, args.height),
        print_every=25,
        preserve_color=args.preserve_color,
        device=args.device,
    )
    capture_dir = Path(args.out).with_suffix("").parent / (Path(args.out).stem + "_frames")
    result = run_transfer(args.content, args.style, args.out, cfg, capture_at=capture_at, capture_dir=capture_dir)
    print(json.dumps({k: v for k, v in result.items() if k not in ("loss_history",)}, ensure_ascii=False, indent=2))
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
