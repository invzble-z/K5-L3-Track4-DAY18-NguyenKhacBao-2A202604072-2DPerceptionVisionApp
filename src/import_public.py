"""Import a public sitting-posture classification dataset into the TRAIN split only.

Public images come from a different camera / people / scene than the user's own
webcam, so they are used to enrich training. Val and test stay 100% self-captured
so threshold selection and the final measurement reflect the real deployment.

Expected input: a ZIP or folder exported in "folder" (ImageFolder) layout, e.g. a
Roboflow classification export:  <root>/{train,valid,test}/<class>/*.jpg
Every split in the archive is merged into dataset/train because none of it is our test.

Usage:
    python -m src.import_public --src path/to/export.zip \
        --name roboflow-khaldas --url https://universe.roboflow.com/... --license "CC BY 4.0"
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from src.config import CLASS_NAMES, DATASET_DIR

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCES_FILE = DATASET_DIR / "SOURCES.md"

# Lower-cased folder name -> our class. Anything not matched is skipped and reported.
DEFAULT_CLASS_MAP = {
    "good": "upright", "good_posture": "upright", "goodposture": "upright", "upright": "upright",
    "correct": "upright", "straight": "upright",
    "bad": "slouch", "bad_posture": "slouch", "badposture": "slouch", "slouch": "slouch",
    "slouching": "slouch", "hunched": "slouch", "leaning_forward": "slouch", "forward": "slouch",
    "away": "away", "empty": "away", "no_person": "away",
}


def parse_map(pairs: list[str]) -> dict[str, str]:
    mapping = dict(DEFAULT_CLASS_MAP)
    for pair in pairs:
        src, _, dst = pair.partition("=")
        if dst not in CLASS_NAMES:
            raise SystemExit(f"--map target must be one of {CLASS_NAMES}: {pair}")
        mapping[src.strip().lower()] = dst
    return mapping


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMG_EXT:
            yield path


def import_folder(root: Path, name: str, mapping: dict[str, str], max_per_class: int | None) -> Counter:
    counts: Counter = Counter()
    skipped: Counter = Counter()
    for img in iter_images(root):
        folder = img.parent.name.strip().lower().replace(" ", "_").replace("-", "_")
        target = mapping.get(folder)
        if target is None:
            skipped[img.parent.name] += 1
            continue
        if max_per_class and counts[target] >= max_per_class:
            continue
        digest = hashlib.sha1(img.read_bytes()).hexdigest()[:12]
        out_dir = DATASET_DIR / "train" / target
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"pub_{name}_{digest}{img.suffix.lower()}"
        if out.exists():  # exact duplicate already imported
            continue
        shutil.copy2(img, out)
        counts[target] += 1
    if skipped:
        print("[SKIP] Folders without a class mapping (use --map folder=class):", dict(skipped))
    return counts


def append_source(name: str, url: str, license_: str, counts: Counter) -> None:
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCES_FILE.exists():
        SOURCES_FILE.write_text(
            "# Nguồn dữ liệu tải về\n\n| Tên | URL | License | Ảnh đã nhập (train) |\n|---|---|---|---|\n",
            encoding="utf-8",
        )
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    with SOURCES_FILE.open("a", encoding="utf-8") as fh:
        fh.write(f"| {name} | {url} | {license_} | {summary} |\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="ZIP file or extracted folder")
    ap.add_argument("--name", required=True, help="Short source tag, e.g. roboflow-khaldas")
    ap.add_argument("--url", required=True, help="Dataset page URL (for attribution)")
    ap.add_argument("--license", required=True, dest="license_", help='e.g. "CC BY 4.0"')
    ap.add_argument("--map", nargs="*", default=[], help="Extra folder=class mappings")
    ap.add_argument("--max-per-class", type=int, default=None)
    args = ap.parse_args()

    mapping = parse_map(args.map)
    if args.src.is_file() and args.src.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(args.src) as zf:
                zf.extractall(tmp)
            counts = import_folder(Path(tmp), args.name, mapping, args.max_per_class)
    elif args.src.is_dir():
        counts = import_folder(args.src, args.name, mapping, args.max_per_class)
    else:
        raise SystemExit(f"--src must be a .zip or a folder: {args.src}")

    if not counts:
        raise SystemExit("Không nhập được ảnh nào. Kiểm tra tên thư mục lớp và dùng --map.")
    append_source(args.name, args.url, args.license_, counts)
    print(f"[OK] Đã nhập vào dataset/train: {dict(counts)} · ghi nguồn ở {SOURCES_FILE}")


if __name__ == "__main__":
    main()
