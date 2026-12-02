"""Central configuration for PostureGuard ergonomic sitting monitor.

Author: Nguyễn Khắc Bào
Student ID: 2A202604072
Course: K5 - L3 - Track 4 - Day 18
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

FINAL_WEIGHTS_PATH = MODELS_DIR / "final.pt"
CONF_THRESHOLD_PATH = MODELS_DIR / "conf.txt"
TRAIN_LOG_PATH = DOCS_DIR / "train-log.csv"
TEST_METRICS_PATH = DOCS_DIR / "test-metrics.txt"

AUTHOR_NAME = "Nguyễn Khắc Bào"
STUDENT_ID = "2A202604072"
APP_NAME = "PostureGuard"

# Canonical class order matching torchvision ImageFolder alphabetical sorting:
# 0: away       -> rời ghế / không có người trước màn hình
# 1: slouch     -> cúi sát màn hình / gù lưng / nghiêng lệch vai mạnh
# 2: upright    -> ngồi thẳng lưng, khoảng cách mắt - màn hình hợp lý
CLASS_NAMES: tuple[str, ...] = ("away", "slouch", "upright")
CLASS_LABELS_VI: dict[str, str] = {
    "away": "Rời ghế / Vắng mặt",
    "slouch": "Sai tư thế (Cúi sát / Gù lưng)",
    "upright": "Ngồi chuẩn tư thế",
}


@dataclass(frozen=True)
class AlertPolicyConfig:
    """Temporal hysteresis and confidence policy to prevent per-frame flicker."""

    default_slouch_threshold: float = 0.50
    trigger_frames_n: int = 4       # Bật cảnh báo sau N frame sai tư thế liên tiếp
    recover_frames_m: int = 3       # Tắt cảnh báo sau M frame ngồi đúng / rời ghế liên tiếp
    rolling_window_size: int = 30   # Cửa sổ tính tỷ lệ ngồi đúng tư thế gần nhất


DEFAULT_POLICY = AlertPolicyConfig()


def load_slouch_threshold(path: Path = CONF_THRESHOLD_PATH) -> float:
    """Read calibrated slouch probability threshold from models/conf.txt if available."""
    if not path.exists():
        return DEFAULT_POLICY.default_slouch_threshold
    raw = path.read_text(encoding="utf-8").strip()
    value = float(raw)
    if not (0.05 <= value <= 0.95):
        raise ValueError(f"Threshold out of valid range [0.05, 0.95]: {value}")
    return value
