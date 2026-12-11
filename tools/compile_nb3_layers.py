#!/usr/bin/env python3
"""
NB3 Layer Texture Compiler CLI (MIT License).

Compiles chroma-keyed (#00FF00) cloak & gyro back-halo images into spill-free,
distance-field decontaminated RGBA WebP textures, plus procedurally generated
matching swallowtail shoulder streamer ribbons.

Example:
    python3 tools/compile_nb3_layers.py \\
      --cloak raw/backcape.jpg \\
      --halo raw/halo.jpg \\
      --out public/assets/nb3_layers/my_set \\
      --primary 56,52,60 --trim 181,134,72 --core 242,84,27
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def chroma_key_green(img_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Remove solid #00FF00 background with green spill suppression & RGB edge decontamination."""
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_rb = np.maximum(r, b)
    green_excess = g - max_rb

    # Connected-component background flood from border pixels
    seed_bg = (green_excess > 0.14) & (g > 0.42)
    labeled, _ = ndimage.label(seed_bg)
    border_labels = set(
        np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]).tolist()
    )
    border_labels.discard(0)
    is_bg = np.isin(labeled, list(border_labels)) if border_labels else seed_bg

    # Soft anti-aliased edge ramp around outer green contour
    near_bg = ndimage.binary_dilation(is_bg, iterations=3)
    alpha = np.ones_like(g, dtype=np.float32)
    alpha[is_bg] = 0.0
    edge_zone = near_bg & (~is_bg)
    alpha[edge_zone] = np.clip(1.0 - (green_excess[edge_zone] - 0.04) / 0.16, 0.0, 1.0)
    alpha = ndimage.gaussian_filter(alpha, sigma=0.45)
    alpha[is_bg] = 0.0

    # Despill & nearest-opaque RGB extrapolation into semi-transparent boundary pixels
    clean_rgb = rgb.copy()
    clean_rgb[..., 1] = np.minimum(clean_rgb[..., 1], max_rb + 0.04)
    solid = alpha > 0.82
    if np.any(solid):
        _, nearest_idx = ndimage.distance_transform_edt(~solid, return_indices=True)
        semi = (alpha > 0.0) & (~solid)
        for c in range(3):
            clean_rgb[..., c][semi] = clean_rgb[..., c][nearest_idx[0][semi], nearest_idx[1][semi]]

    return clean_rgb, alpha


def crop_and_fit_cloak(rgb: np.ndarray, alpha: np.ndarray, size: tuple[int, int] = (512, 682)) -> Image.Image:
    """Tightly crop non-empty cloak pixels and top-align collar margin for UV row-0 pinning."""
    ys, xs = np.where(alpha > 0.12)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")

    w_out, h_out = size
    pad_x = int(w_out * 0.04)
    pad_top = int(h_out * 0.03)
    pad_bot = int(h_out * 0.04)
    scale = min((w_out - pad_x * 2) / cropped.width, (h_out - pad_top - pad_bot) / cropped.height)
    nw = max(1, int(round(cropped.width * scale)))
    nh = max(1, int(round(cropped.height * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
    canvas.paste(resized, ((w_out - nw) // 2, pad_top), resized)
    return canvas


def crop_and_fit_halo(rgb: np.ndarray, alpha: np.ndarray, size: int = 512) -> Image.Image:
    """Center a hollow 360° back-halo ring inside a square canvas for wobble-free Z rotation."""
    ys, xs = np.where(alpha > 0.12)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")

    pad = int(size * 0.04)
    avail = size - pad * 2
    scale = min(avail / cropped.width, avail / cropped.height)
    nw = max(1, int(round(cropped.width * scale)))
    nh = max(1, int(round(cropped.height * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2), resized)
    return canvas


def generate_ribbon_texture(
    primary: list[int], trim: list[int], core: list[int], w: int = 128, h: int = 512
) -> Image.Image:
    """Generate a stylized swallowtail shoulder streamer ribbon texture matching the set palette."""
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")

    half_w = 0.72 + 0.18 * np.sin(yy * math.pi * 0.85)
    notch_y = 0.82 + 0.18 * np.abs(xx) / np.maximum(half_w, 0.1)
    inside = (np.abs(xx) <= half_w) & (yy <= notch_y)

    dist_edge = half_w - np.abs(xx)
    is_trim = inside & ((dist_edge < 0.14) | (np.abs(yy - notch_y) < 0.032) | (yy < 0.035))
    is_core = inside & (~is_trim) & (np.abs(xx) < 0.16) & (yy > 0.08) & (yy < 0.78)
    shade = 0.86 + 0.16 * np.cos(xx * 2.5) - 0.14 * yy

    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[inside] = np.array(primary, dtype=np.float32) * shade[inside, None]
    rgb[is_core] = np.array(core, dtype=np.float32) * (0.9 + 0.12 * np.sin(yy[is_core] * 28.0))[:, None]
    rgb[is_trim] = np.array(trim, dtype=np.float32) * (0.94 + 0.08 * np.cos(xx[is_trim] * 5.0))[:, None]

    alpha = ndimage.gaussian_filter(inside.astype(np.float32), sigma=0.9)
    alpha = np.clip((alpha - 0.15) / 0.75, 0.0, 1.0)
    arr[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def parse_rgb(val: str) -> list[int]:
    parts = [int(x.strip()) for x in val.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected R,G,B triplet (e.g. 56,52,60)")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile chroma-keyed NB3 cloak & halo layers into WebP assets.")
    parser.add_argument("--cloak", type=Path, required=True, help="Input chroma-keyed (#00FF00) back-view cape image")
    parser.add_argument("--halo", type=Path, required=True, help="Input chroma-keyed (#00FF00) back-halo ring image")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for cloak/halo/ribbon .webp files")
    parser.add_argument("--primary", type=parse_rgb, default=[56, 52, 60], help="Ribbon base RGB (default 56,52,60)")
    parser.add_argument("--trim", type=parse_rgb, default=[181, 134, 72], help="Ribbon trim RGB (default 181,134,72)")
    parser.add_argument("--core", type=parse_rgb, default=[242, 84, 27], help="Ribbon stripe RGB (default 242,84,27)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    c_rgb, c_a = chroma_key_green(args.cloak)
    h_rgb, h_a = chroma_key_green(args.halo)

    cloak_im = crop_and_fit_cloak(c_rgb, c_a)
    halo_im = crop_and_fit_halo(h_rgb, h_a)
    ribbon_im = generate_ribbon_texture(args.primary, args.trim, args.core)

    cloak_im.save(args.out / "cloak.webp", format="WEBP", quality=90, method=5)
    halo_im.save(args.out / "halo.webp", format="WEBP", quality=90, method=5)
    ribbon_im.save(args.out / "ribbon.webp", format="WEBP", quality=90, method=5)
    print(f"Compiled NB3 layers -> {args.out}")


if __name__ == "__main__":
    main()
