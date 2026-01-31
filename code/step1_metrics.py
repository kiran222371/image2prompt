from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image


def compute_basic_metrics(pil_img: Image.Image) -> Dict[str, float]:
    """
    Simple interpretable image metrics:
    - brightness: mean luminance
    - contrast: std luminance
    - saturation: mean (maxRGB-minRGB)
    - warmth: (R+G)/2 - B   (rough warm vs cool)
    """
    img = pil_img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0  # [H,W,3] in [0,1]

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    # Luminance (perceptual)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    brightness = float(luminance.mean())
    contrast = float(luminance.std())

    # Saturation proxy (fast + simple)
    cmax = arr.max(axis=-1)
    cmin = arr.min(axis=-1)
    saturation = float((cmax - cmin).mean())

    # Warmth proxy
    warmth = float(((r.mean() + g.mean()) / 2.0) - b.mean())

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "warmth": warmth,
        "width": float(img.width),
        "height": float(img.height),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--out", default="step1_metrics.json", help="Output JSON filename")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    pil_img = Image.open(image_path).convert("RGB")
    metrics = compute_basic_metrics(pil_img)

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"input_image": str(image_path), "metrics": metrics},
            f,
            indent=2
        )

    print("Saved:", out_path.resolve())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
