from __future__ import annotations
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms


# -----------------------------
# STEP 1: metrics
# -----------------------------
def compute_basic_metrics(pil_img: Image.Image) -> Dict[str, float]:
    img = pil_img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    brightness = float(lum.mean())
    contrast = float(lum.std())

    cmax = arr.max(axis=-1)
    cmin = arr.min(axis=-1)
    saturation = float((cmax - cmin).mean())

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
# STEP 2: ResNet embedding
# -----------------------------
class ResNet50FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)   # [B,2048,1,1]
        return x.flatten(1)    # [B,2048]


def extract_resnet_embedding(pil_img: Image.Image) -> List[float]:
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=models.ResNet50_Weights.DEFAULT.transforms().mean,
            std=models.ResNet50_Weights.DEFAULT.transforms().std,
        ),
    ])

    x = preprocess(pil_img).unsqueeze(0)
    model = ResNet50FeatureExtractor().eval()

    with torch.no_grad():
        emb = model(x)[0].cpu().tolist()
    return emb


# -----------------------------
# STEP 3: LO1 mapping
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
    b = m["brightness"]
    c = m["contrast"]
    s = m["saturation"]
    w = m["warmth"]

    mood, lighting, color, intensity, composition = [], [], [], [], []

    if b < 0.35:
        lighting += ["low-key lighting", "deep shadows"]
        mood += ["mysterious", "tense", "cinematic noir"]
    elif b > 0.65:
        lighting += ["high-key lighting", "soft glow"]
        mood += ["hopeful", "airy", "uplifting"]
    else:
        lighting += ["balanced lighting"]
        mood += ["natural", "grounded"]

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

    if c > 0.25:
        composition += ["strong silhouettes", "dramatic separation"]
        mood += ["intense", "dramatic"]
    elif c < 0.10:
        composition += ["soft gradients", "gentle tonal range"]
        mood += ["dreamy", "soft"]
    else:
        composition += ["clear midtones", "readable forms"]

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


def format_cue_block(cues: CueWords) -> str:
    return "\n".join([
        "MOOD: " + ", ".join(cues.mood),
        "LIGHTING: " + ", ".join(cues.lighting),
        "COLOR: " + ", ".join(cues.color),
        "INTENSITY: " + ", ".join(cues.intensity) if cues.intensity else "INTENSITY: (none)",
        "COMPOSITION: " + ", ".join(cues.composition),
    ])


# -----------------------------
# STEP 4: LO4 style translation
# -----------------------------
STYLE_PRESETS: Dict[str, List[str]] = {
    "concept_art": [
        "professional concept art", "production design", "cinematic framing",
        "high detail", "atmospheric perspective"
    ],
    "cyberpunk": [
        "cyberpunk style", "neon lights", "rainy streets", "holograms",
        "high-tech low-life", "cinematic night"
    ],
    "van_gogh": [
        "Van Gogh style", "thick impasto brushstrokes", "swirling motion",
        "oil paint texture", "expressive color"
    ],
    "ghibli": [
        "Studio Ghibli style", "soft watercolor shading", "hand-drawn look",
        "warm gentle atmosphere", "whimsical details"
    ],
}


def build_style_block(style: str) -> str:
    words = STYLE_PRESETS.get(style, STYLE_PRESETS["concept_art"])
    return "STYLE: " + ", ".join(words)


def generate_prompts(subject_hint: str, combined_block: str, style: str) -> List[str]:
    style_words = ", ".join(STYLE_PRESETS.get(style, STYLE_PRESETS["concept_art"]))

    p1 = (
        f"{subject_hint}, {style_words}. "
        f"{combined_block.replace(chr(10), ' ')}. "
        f"high quality, detailed, concept art."
    )

    p2 = (
        f"{style_words}. {subject_hint}. "
        f"Emphasise: {combined_block.replace(chr(10), ' | ')}. "
        f"wide shot, cinematic composition, strong atmosphere."
    )

    p3 = (
        f"{subject_hint} rendered as {style}. "
        f"Art direction notes: {combined_block.replace(chr(10), ' / ')}. "
        f"clean shapes, strong readability, mood-focused lighting."
    )

    return [p1, p2, p3]


# -----------------------------
# Runner (single or batch)
# -----------------------------
def process_image(image_path: Path, style: str, subject: str, out_dir: Path) -> Path:
    pil_img = Image.open(image_path).convert("RGB")

    metrics = compute_basic_metrics(pil_img)
    embedding = extract_resnet_embedding(pil_img)
    cues = map_metrics_to_cues(metrics)

    cue_block = format_cue_block(cues)
    style_block = build_style_block(style)
    combined_block = style_block + "\n" + cue_block

    prompts = generate_prompts(subject, combined_block, style)

    result = {
        "input_image": str(image_path),
        "style": style,
        "subject_hint": subject,
        "metrics": metrics,
        "cues": asdict(cues),
        "cue_block": cue_block,
        "style_block": style_block,
        "combined_block": combined_block,
        "embedding_dim": len(embedding),
        "embedding_sample": embedding[:10],
        "final_prompts": prompts,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}_{style}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to a single image (optional)")
    parser.add_argument("--dir", default="examples", help="Directory of images (batch mode)")
    parser.add_argument("--style", default="concept_art", choices=list(STYLE_PRESETS.keys()))
    parser.add_argument("--subject", default="main subject of the image", help="Manual subject hint")
    parser.add_argument("--out_dir", default="outputs", help="Where to save JSON results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        out_path = process_image(image_path, args.style, args.subject, out_dir)
        print("Saved:", out_path.resolve())
        return

    # Batch mode
    img_dir = Path(args.dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"Directory not found: {img_dir}")

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = [p for p in img_dir.iterdir() if p.suffix.lower() in exts]
    if not images:
        raise RuntimeError(f"No images found in {img_dir} (jpg/png/webp).")

    print(f"Found {len(images)} images. Processing with style='{args.style}'...")
    for p in images:
        out_path = process_image(p, args.style, args.subject, out_dir)
        print("Saved:", out_path.name)

    print("\nDone. Results saved in:", out_dir.resolve())


if __name__ == "__main__":
    main()
