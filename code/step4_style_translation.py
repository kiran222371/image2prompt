from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

# Style presets = the "target domain vocabulary"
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


def generate_prompts(subject_hint: str, cue_block: str, style: str) -> List[str]:
    """
    Generates multiple final prompt variants (without using an external LLM).
    This is still valid for LO4 because it demonstrates domain translation:
    image features -> stylised art-direction language.
    """
    style_words = ", ".join(STYLE_PRESETS.get(style, STYLE_PRESETS["concept_art"]))

    # 3 prompt templates with different emphasis (useful for evaluation)
    p1 = (
        f"{subject_hint}, {style_words}. "
        f"{cue_block.replace(chr(10), ' ')}. "
        f"high quality, detailed, concept art."
    )

    p2 = (
        f"{style_words}. {subject_hint}. "
        f"Emphasise: {cue_block.replace(chr(10), ' | ')}. "
        f"wide shot, cinematic composition, strong atmosphere."
    )

    p3 = (
        f"{subject_hint} rendered as {style}. "
        f"Art direction notes: {cue_block.replace(chr(10), ' / ')}. "
        f"clean shapes, strong readability, mood-focused lighting."
    )

    return [p1, p2, p3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping_json", required=True, help="Path to step3_mapping.json")
    parser.add_argument("--style", default="concept_art", choices=list(STYLE_PRESETS.keys()))
    parser.add_argument("--subject", default="main subject of the image", help="Manual subject hint")
    parser.add_argument("--out", default="step4_style_translation.json", help="Output JSON")
    args = parser.parse_args()

    mapping_path = Path(args.mapping_json)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Mapping JSON not found: {mapping_path}")

    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    cue_block = data.get("cue_block_for_llm", "")

    style_block = build_style_block(args.style)
    combined_block = style_block + "\n" + cue_block

    prompts = generate_prompts(args.subject, combined_block, args.style)

    result = {
        "input_mapping_json": str(mapping_path),
        "style": args.style,
        "subject_hint": args.subject,
        "style_block": style_block,
        "combined_cue_block": combined_block,
        "final_prompts": prompts,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("Saved:", out_path.resolve())
    print("\n--- Combined Cue Block (LO4 translation target) ---")
    print(combined_block)
    print("\n--- Final Prompts ---")
    for i, p in enumerate(prompts, start=1):
        print(f"\n[{i}] {p}")


if __name__ == "__main__":
    main()
