"""Choose the slouch threshold on val, then measure the frozen model once on test.

    python -m src.evaluate --split val    # writes models/conf.txt + docs/val-threshold.txt
    python -m src.evaluate --split test   # writes docs/test-metrics.txt + docs/errors/*.jpg

The test run reads the threshold from models/conf.txt and never changes it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from src.config import (CLASS_NAMES, CONF_THRESHOLD_PATH, DATASET_DIR, DOCS_DIR, TEST_METRICS_PATH,
                        load_slouch_threshold)
from src.model import PosturePredictor
from src.posture_logic import PostureAlertEngine

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_SLOUCH_RECALL = 0.85
ERRORS_DIR = DOCS_DIR / "errors"


def list_split(split: str) -> list[tuple[Path, int]]:
    items = []
    for idx, cls in enumerate(CLASS_NAMES):
        folder = DATASET_DIR / split / cls
        if folder.is_dir():
            items += [(p, idx) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXT]
    if not items:
        raise SystemExit(f"dataset/{split} trống")
    public = [p for p, _ in items if p.name.startswith("pub_")]
    if public:
        raise SystemExit(f"dataset/{split} chứa {len(public)} ảnh public; val/test chỉ dùng ảnh tự chụp")
    return items


def predict_all(pred: PosturePredictor, items) -> tuple[np.ndarray, float]:
    probs, t0 = [], time.perf_counter()
    for path, _ in items:
        p = pred.predict_pil(Image.open(path))
        probs.append([p[c] for c in CLASS_NAMES])
    ms = (time.perf_counter() - t0) * 1000 / len(items)
    return np.array(probs), ms


def decide(probs: np.ndarray, threshold: float) -> np.ndarray:
    eng = PostureAlertEngine(slouch_threshold=threshold)
    return np.array([CLASS_NAMES.index(eng.classify_probabilities(dict(zip(CLASS_NAMES, row)))[0])
                     for row in probs])


def slouch_pr(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    s = CLASS_NAMES.index("slouch")
    tp = int(((pred == s) & (y == s)).sum())
    precision = tp / max(1, int((pred == s).sum()))
    recall = tp / max(1, int((y == s).sum()))
    return precision, recall


def choose_threshold(y: np.ndarray, probs: np.ndarray) -> tuple[float, list[dict]]:
    """Highest-precision threshold that still keeps slouch recall >= target; else best F1."""
    rows = []
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        p, r = slouch_pr(y, decide(probs, float(t)))
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"threshold": float(t), "precision": p, "recall": r, "f1": f1})
    ok = [r for r in rows if r["recall"] >= TARGET_SLOUCH_RECALL]
    best = max(ok, key=lambda r: (r["precision"], r["threshold"])) if ok else max(rows, key=lambda r: r["f1"])
    return best["threshold"], rows


def save_errors(items, y, pred, probs, limit: int = 12) -> list[str]:
    if ERRORS_DIR.exists():
        shutil.rmtree(ERRORS_DIR)
    ERRORS_DIR.mkdir(parents=True)
    lines = []
    wrong = [i for i in range(len(y)) if y[i] != pred[i]]
    # Most confident mistakes first: those are the most informative to analyse.
    wrong.sort(key=lambda i: -probs[i][pred[i]])
    for k, i in enumerate(wrong[:limit], 1):
        path = items[i][0]
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (480, int(img.shape[0] * 480 / img.shape[1])))
        text = f"GT={CLASS_NAMES[y[i]]}  PRED={CLASS_NAMES[pred[i]]}  p={probs[i][pred[i]]:.2f}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        out = ERRORS_DIR / f"err{k:02d}_{CLASS_NAMES[y[i]]}_as_{CLASS_NAMES[pred[i]]}.jpg"
        cv2.imencode(".jpg", img)[1].tofile(str(out))
        lines.append(f"{out.relative_to(DOCS_DIR.parent).as_posix()} <- {path.name}")
    return lines


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()

    items = list_split(args.split)
    y = np.array([lbl for _, lbl in items])
    predictor = PosturePredictor()
    probs, ms = predict_all(predictor, items)

    if args.split == "val":
        thr, rows = choose_threshold(y, probs)
        CONF_THRESHOLD_PATH.write_text(f"{thr:.2f}\n", encoding="utf-8")
        report = [f"val images: {len(y)}", f"target slouch recall >= {TARGET_SLOUCH_RECALL}",
                  f"chosen slouch threshold: {thr:.2f}", "", "threshold sweep:"]
        report += [json.dumps(r) for r in rows]
        (DOCS_DIR / "val-threshold.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
        print("\n".join(report[:3]) + f"\n[OK] -> {CONF_THRESHOLD_PATH}, docs/val-threshold.txt")
        return

    if not CONF_THRESHOLD_PATH.exists():
        raise SystemExit("Chưa có models/conf.txt. Chạy --split val trước.")
    thr = load_slouch_threshold()
    pred = decide(probs, thr)
    acc = float((pred == y).mean())
    p, r = slouch_pr(y, pred)
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASS_NAMES))))
    errors = save_errors(items, y, pred, probs)
    lines = [
        f"test images: {len(y)} (self-captured only, never used for training or threshold choice)",
        f"slouch threshold (from val): {thr:.2f}",
        f"accuracy: {acc:.4f}",
        f"slouch_recall: {r:.4f}",
        f"slouch_precision: {p:.4f}",
        f"latency_ms_per_image_cpu: {ms:.1f}",
        "",
        "confusion matrix (rows=GT, cols=PRED) " + " ".join(CLASS_NAMES),
        *[f"{CLASS_NAMES[i]:>8} " + " ".join(f"{v:4d}" for v in row) for i, row in enumerate(cm)],
        "",
        classification_report(y, pred, labels=list(range(len(CLASS_NAMES))),
                              target_names=list(CLASS_NAMES), digits=4, zero_division=0),
        f"errors: {int((pred != y).sum())} (saved up to 12 in docs/errors/)",
        *errors,
    ]
    TEST_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_METRICS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
