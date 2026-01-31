# Image2Prompt — Image Feature to Concept Art Cue Words (LO1 + LO4)

This project translates an input image into structured concept-art cue words and final art prompts.
It demonstrates:
- **LO1**: image feature extraction (ResNet50 + interpretable metrics) and mapping to narrative/aesthetic elements.
- **LO4**: domain translation by converting visual features into style-specific textual art direction (e.g., cyberpunk, Van Gogh).

## Setup

Install requirements:

```bash
pip install -r requirements.txt


To process all images in the examples directory and generate concept-art prompts in a specific style, run:


python ./code/main.py --dir ./examples --style cyberpunk --subject "a character in a stylised scene"


To generate prompts in the Van Gogh style, run:

python ./code/main.py --dir ./examples --style van_gogh --subject "a portrait in a calm atmosphere"

To process a single image file, use:

python ./code/main.py --image ./examples/takashi.jpg --style ghibli --subject "a calm illustrated scene"
