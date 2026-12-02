"""Build docs/demo.gif + docs/demo.mp4 without a webcam.

Plays test images as a simulated video stream (each image held for a few frames,
upright and slouch blocks alternating) through the same predictor + PostureAlertEngine
used by src/app.py, so the demo shows the N-on / M-off alert behaviour.

    python -m src.make_demo
"""
from __future__ import annotations

import random
import sys

import cv2
import numpy as np
from PIL import Image

from src.app import draw
from src.config import DATASET_DIR, DOCS_DIR, load_slouch_threshold
from src.model import PosturePredictor
from src.posture_logic import PostureAlertEngine

HOLD = 3          # frames per image
BLOCKS = ["upright", "slouch", "upright", "slouch", "upright"]
PER_BLOCK = 3     # images per block
SIZE = 480


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    random.seed(7)
    pools = {c: sorted((DATASET_DIR / "test" / c).glob("*.jpg")) for c in set(BLOCKS)}
    seq = [p for c in BLOCKS for p in random.sample(pools[c], PER_BLOCK)]

    predictor = PosturePredictor()
    thr = load_slouch_threshold()
    engine = PostureAlertEngine(slouch_threshold=thr)
    frames = []
    for path in seq:
        img = cv2.resize(cv2.imread(str(path)), (SIZE, SIZE))
        probs = predictor.predict_bgr(img)
        gt = path.parent.name
        for _ in range(HOLD):
            d = engine.step(probs)
            vis = draw(img.copy(), d, fps=0.0, threshold=thr)
            cv2.putText(vis, f"ground truth: {gt}", (10, SIZE - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2)
            frames.append(vis)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(DOCS_DIR / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (SIZE, SIZE))
    for f in frames:
        writer.write(f)
    writer.release()
    gif = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (360, 360)), cv2.COLOR_BGR2RGB)) for f in frames]
    gif[0].save(DOCS_DIR / "demo.gif", save_all=True, append_images=gif[1:], duration=350, loop=0,
                optimize=True)
    print(f"[OK] {len(frames)} frames -> docs/demo.gif, docs/demo.mp4 (threshold {thr:.2f})")


if __name__ == "__main__":
    main()
