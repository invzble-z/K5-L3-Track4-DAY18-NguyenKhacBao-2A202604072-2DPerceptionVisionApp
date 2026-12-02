"""Curate the Roboflow "Sitting Posture Classification" export into dataset/{train,val,test}.

What this script adds on top of the raw download (all logged to docs/curation-log.txt):
1. Class mapping: good_posture -> upright, bad_posture -> slouch; "Unlabeled" is dropped.
2. Orientation repair. Roboflow augmented every TRAIN image x3 with vertical flips and
   90/180/270 degree rotations, so many train images show people sideways or upside-down.
   A tiny rotation classifier is trained on VALID images only (self-supervised: we rotate
   them ourselves, posture labels are not used), then each train image is rotated back.
   Low-confidence images are discarded.
3. One copy per source photo in train (the copy with the most confident orientation),
   so three augmented copies of one photo do not dominate training.
4. Near-duplicate removal: train images whose perceptual hash is close to any val/test
   image are dropped, so the same photo cannot leak into training.
5. Manual review of val and test (dataset_review.csv): Roboflow also augmented these
   splits, so rotated / mirrored / garbled copies are dropped and wrong labels fixed.
   Val and test then keep one image per source photo.

Val = Roboflow "valid", test = Roboflow "test" (separate source photos from train).

    python -m src.prepare_public --zip "Sitting Posture Classification.v1-1.folder.zip"
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from src.config import DATASET_DIR, DOCS_DIR, ROOT_DIR

CLASS_MAP = {"good_posture": "upright", "bad_posture": "slouch"}
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}
ROTATIONS = (0, 90, 180, 270)  # degrees counter-clockwise applied to an upright image
REVIEW_FILE = ROOT_DIR / "dataset_review.csv"
LOG_FILE = DOCS_DIR / "curation-log.txt"
ORIENT_MIN_CONF = 0.80
DHASH_MAX_DIST = 6


def source_id(name: str) -> str:
    return re.sub(r"\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", "", Path(name).name)


def dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def read_zip(zip_path: Path) -> dict[str, list[tuple[str, str, Image.Image]]]:
    """split -> list of (filename, class, PIL image)."""
    out: dict[str, list] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) != 3 or parts[0] not in SPLIT_MAP or parts[1] not in CLASS_MAP:
                continue
            img = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
            out[SPLIT_MAP[parts[0]]].append((parts[2], CLASS_MAP[parts[1]], img))
    return out


class RotationSet(torch.utils.data.Dataset):
    def __init__(self, images: list[Image.Image], tf) -> None:
        self.items = [(im, r) for im in images for r in range(len(ROTATIONS))]
        self.tf = tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        im, r = self.items[i]
        if random.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return self.tf(im.rotate(ROTATIONS[r], expand=True)), r


def train_orientation_model(images: list[Image.Image], epochs: int = 4) -> nn.Module:
    tf = transforms.Compose([
        transforms.RandomResizedCrop(160, scale=(0.75, 1.0)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(ROTATIONS))
    dl = torch.utils.data.DataLoader(RotationSet(images, tf), batch_size=32, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        correct = seen = 0
        for x, y in dl:
            opt.zero_grad()
            out = model(x)
            loss_fn(out, y).backward()
            opt.step()
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        print(f"  orientation epoch {ep + 1}/{epochs} train_acc={correct / seen:.3f}")
    return model.eval()


@torch.inference_mode()
def predict_rotation(model: nn.Module, img: Image.Image) -> tuple[int, float]:
    tf = transforms.Compose([
        transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    p = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0]
    k = int(p.argmax())
    return k, float(p[k])


def load_review() -> dict[tuple[str, str], str]:
    """(split, filename) -> 'drop' | 'slouch' | 'upright'. Split uses our names (val/test)."""
    if not REVIEW_FILE.exists():
        return {}
    with REVIEW_FILE.open(encoding="utf-8") as fh:
        return {(SPLIT_MAP[row["split"]], row["file"]): row["action"] for row in csv.DictReader(fh)}


def apply_review(split: str, items, review) -> tuple[list, int, int]:
    kept, dropped, relabeled, seen = [], 0, 0, set()
    for name, cls, img in items:
        action = review.get((split, name))
        if action == "drop":
            dropped += 1
            continue
        if action in ("slouch", "upright") and action != cls:
            cls, relabeled = action, relabeled + 1
        sid = source_id(name)
        if sid in seen:  # one image per source photo
            continue
        seen.add(sid)
        kept.append((name, cls, img))
    return kept, dropped, relabeled


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = read_zip(args.zip)
    log = [f"source zip: {args.zip.name}", "raw counts: " + ", ".join(f"{k}={len(v)}" for k, v in data.items())]

    # 5. manual review of val / test
    review = load_review()
    val, vd, vr = apply_review("val", data["val"], review)
    test, td, tr = apply_review("test", data["test"], review)
    log.append(f"review ({REVIEW_FILE.name}): val dropped {vd}, relabeled {vr}, kept {len(val)} (1/source); "
               f"test dropped {td}, relabeled {tr}, kept {len(test)} (1/source)")

    # 2. orientation repair (model trained on reviewed val images only, no posture labels)
    print("Training orientation model on val images ...")
    orient = train_orientation_model([img for _, _, img in val])
    best_per_source: dict[str, tuple[float, str, str, Image.Image]] = {}
    rejected = 0
    rot_hist = defaultdict(int)
    for i, (name, cls, img) in enumerate(data["train"]):
        k, conf = predict_rotation(orient, img)
        if conf < ORIENT_MIN_CONF:
            rejected += 1
            continue
        rot_hist[ROTATIONS[k]] += 1
        fixed = img.rotate(-ROTATIONS[k], expand=True)  # undo the detected rotation
        sid = source_id(name)
        if sid not in best_per_source or conf > best_per_source[sid][0]:  # 3. one copy per source
            best_per_source[sid] = (conf, name, cls, fixed)
        if (i + 1) % 500 == 0:
            print(f"  oriented {i + 1}/{len(data['train'])}")
    log.append(f"orientation: detected rotations {dict(rot_hist)}, rejected (conf<{ORIENT_MIN_CONF}) {rejected}")
    log.append(f"train after one-copy-per-source: {len(best_per_source)}")

    # 4. near-duplicate removal against val/test
    held = [dhash(img) for _, _, img in val + test]
    train, dups = [], 0
    for conf, name, cls, img in best_per_source.values():
        h = dhash(img)
        if min(hamming(h, o) for o in held) <= DHASH_MAX_DIST:
            dups += 1
            continue
        train.append((name, cls, img))
    log.append(f"near-duplicates of val/test removed from train (dHash<={DHASH_MAX_DIST}): {dups}")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split, items in (("train", train), ("val", val), ("test", test)):
        counts = defaultdict(int)
        for name, cls, img in items:
            out = DATASET_DIR / split / cls / name
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, quality=92)
            counts[cls] += 1
        log.append(f"final {split}: {dict(sorted(counts.items()))}")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
