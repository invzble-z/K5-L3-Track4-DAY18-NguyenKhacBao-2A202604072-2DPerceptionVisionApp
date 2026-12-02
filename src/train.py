"""Fine-tune a light CNN on dataset/train, pick the best epoch on dataset/val.

Test is never read here. Log goes to docs/train-log.csv, weights to models/final.pt.

Usage:
    python -m src.train --epochs 15
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.config import CLASS_NAMES, DATASET_DIR, TRAIN_LOG_PATH
from src.model import IMG_SIZE, build_model, eval_transform, save_checkpoint, train_transform


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split: str, tf) -> ImageFolder:
    ds = ImageFolder(DATASET_DIR / split, transform=tf)
    if tuple(ds.classes) != CLASS_NAMES:
        raise SystemExit(f"dataset/{split} classes {ds.classes} != {CLASS_NAMES}")
    return ds


@torch.inference_mode()
def run_eval(model: nn.Module, loader: DataLoader, loss_fn) -> tuple[float, float, float]:
    model.eval()
    ys, ps, total = [], [], 0.0
    for x, y in loader:
        out = model(x)
        total += loss_fn(out, y).item() * len(y)
        ys.extend(y.tolist())
        ps.extend(out.argmax(1).tolist())
    acc = float(np.mean(np.array(ys) == np.array(ps)))
    f1 = f1_score(ys, ps, average="macro", labels=list(range(len(CLASS_NAMES))), zero_division=0)
    return total / len(ys), acc, float(f1)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet weights (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train_ds = load_split("train", train_transform(args.img_size))
    val_ds = load_split("val", eval_transform(args.img_size))
    counts = Counter(train_ds.targets)
    print(f"train={len(train_ds)} {dict((CLASS_NAMES[k], v) for k, v in counts.items())} · val={len(val_ds)}")

    # Class-weighted loss: public data adds many upright/slouch but no "away" images.
    weights = torch.tensor([len(train_ds) / (len(CLASS_NAMES) * max(1, counts[i]))
                            for i in range(len(CLASS_NAMES))], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    eval_loss_fn = nn.CrossEntropyLoss()

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_model(args.arch, pretrained=not args.no_pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    TRAIN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch = -1.0, -1
    with TRAIN_LOG_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1",
                         "lr", "seconds", "saved"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, total, correct, seen = time.time(), 0.0, 0, 0
            for x, y in train_dl:
                opt.zero_grad()
                out = model(x)
                loss = loss_fn(out, y)
                loss.backward()
                opt.step()
                total += loss.item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                seen += len(y)
            lr = opt.param_groups[0]["lr"]
            sched.step()
            val_loss, val_acc, val_f1 = run_eval(model, val_dl, eval_loss_fn)
            saved = val_f1 > best_f1
            if saved:
                best_f1, best_epoch = val_f1, epoch
                save_checkpoint(model, args.arch, args.img_size)
            secs = time.time() - t0
            writer.writerow([epoch, f"{total / seen:.4f}", f"{correct / seen:.4f}", f"{val_loss:.4f}",
                             f"{val_acc:.4f}", f"{val_f1:.4f}", f"{lr:.6f}", f"{secs:.1f}", int(saved)])
            fh.flush()
            print(f"epoch {epoch:02d} loss={total / seen:.3f} val_acc={val_acc:.3f} "
                  f"val_f1={val_f1:.3f} {secs:.0f}s{' *' if saved else ''}")

    print(f"[OK] best val macro-F1={best_f1:.4f} at epoch {best_epoch} -> models/final.pt · log {TRAIN_LOG_PATH}")


if __name__ == "__main__":
    main()
