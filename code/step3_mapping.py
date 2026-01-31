from __future__ import annotations
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image


# -----------------------------
# 1) Interpretable metrics
# -----------------------------
def compute_basic_metrics(pil_img: Image.Image) -> Dict[str, float]:
    img = pil_img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    # luminance
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    brightness = float(lum.mean())
    contrast = float(lum.std())

    # saturation proxy
    cmax = arr.max(axis=-1)
    cmin = arr.min(axis=-1)
    saturation = float((cmax - cmin).mean())

    # warmth proxy
    warmth = float(((r.mean() + g.mean()) / 2.0) - b.mean())

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "warmth": warmth,
        "width": float(img.width),
        "height": float(img.height),
    }


# -----------------------------
# 2) LO1 Mapping rules
# -----------------------------
@dataclass
class CueWords:
    mood: List[str]
    lighting: List[str]
    color: List[str]
    intensity: List[str]
    composition: List[str]


def _uniq(xs: List[str]) -> List[str]:
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def map_metrics_to_cues(m: Dict[str, float]) -> CueWords:
    """
    LO1 mapping:
    Convert numeric image features -> human-interpretable narrative/aesthetic cues.
    """
    b = m["brightness"]
    c = m["contrast"]
    s = m["saturation"]
    w = m["warmth"]

    mood, lighting, color, intensity, composition = [], [], [], [], []

    # Brightness -> lighting + mood
    if b < 0.35:
        lighting += ["low-key lighting", "deep shadows"]
        mood += ["mysterious", "tense", "cinematic"]
    elif b > 0.65:
        lighting += ["high-key lighting", "soft glow"]
        mood += ["hopeful", "clean", "uplifting"]
    else:
        lighting += ["balanced lighting"]
        mood += ["natural", "grounded"]

    # Saturation -> emotion/intensity
    if s < 0.18:
        color += ["muted palette", "desaturated tones"]
        mood += ["melancholic", "subtle"]
        intensity += ["quiet energy"]
    elif s > 0.35:
        color += ["vibrant palette", "high saturation"]
        mood += ["excited", "expressive"]
        intensity += ["energetic", "bold", "electric"]
    else:
        color += ["harmonious colors", "moderate saturation"]
        intensity += ["steady energy"]

    # Contrast -> drama
    if c > 0.25:
        composition += ["strong silhouettes", "dramatic separation"]
        mood += ["intense", "dramatic"]
    elif c < 0.10:
        composition += ["soft gradients", "gentle tonal range"]
        mood += ["dreamy", "soft"]
    else:
        composition += ["clear midtones", "readable forms"]

    # Warmth -> vibe
    if w > 0.05:
        color += ["warm highlights", "sunset warmth"]
        mood += ["nostalgic", "romantic"]
    elif w < -0.05:
        color += ["cool shadows", "blue-cyan accents"]
        mood += ["futuristic", "cold elegance"]
    else:
        color += ["neutral temperature"]

    return CueWords(
        mood=_uniq(mood),
        lighting=_uniq(lighting),
        color=_uniq(color),
        intensity=_uniq(intensity),
        composition=_uniq(composition),
    )


def build_cue_block(cues: CueWords) -> str:
    """
    Format cue words as an LLM-friendly block.
    """
    lines = [
        "MOOD: " + ", ".join(cues.mood),
        "LIGHTING: " + ", ".join(cues.lighting),
        "COLOR: " + ", ".join(cues.color),
        "INTENSITY: " + ", ".join(cues.intensity) if cues.intensity else "INTENSITY: (none)",
        "COMPOSITION: " + ", ".join(cues.composition),
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--out", default="step3_mapping.json", help="Output JSON")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    pil_img = Image.open(image_path).convert("RGB")

    metrics = compute_basic_metrics(pil_img)
    cues = map_metrics_to_cues(metrics)
    cue_block = build_cue_block(cues)

    result = {
        "input_image": str(image_path),
        "metrics": metrics,
        "cues": asdict(cues),
        "cue_block_for_llm": cue_block,
    }

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Saved:", out_path.resolve())
    print("\n--- Metrics ---")
    print(json.dumps(metrics, indent=2))
    print("\n--- Cue Words (LO1 mapping) ---")
    print(cue_block)


if __name__ == "__main__":
    main()
