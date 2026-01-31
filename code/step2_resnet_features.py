from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class ResNet50FeatureExtractor(nn.Module):
    """
    ResNet50 without the final classification layer.
    Outputs a 2048-d feature vector.
    """
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)       # [B, 2048, 1, 1]
        return x.flatten(1)        # [B, 2048]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--out", default="step2_resnet_features.json", help="Output JSON")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load image
    pil_img = Image.open(image_path).convert("RGB")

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

    # Feature extraction
    model = ResNet50FeatureExtractor()
    model.eval()

    with torch.no_grad():
        embedding = model(x)[0].cpu().tolist()

    result = {
        "input_image": str(image_path),
        "embedding_dim": len(embedding),
        "embedding_sample": embedding[:10]  # first 10 values only
    }

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Saved:", out_path.resolve())
    print("Embedding dimension:", len(embedding))
    print("Embedding sample:", embedding[:10])


if __name__ == "__main__":
    main()
