"""Pure decision logic layer converting raw posture probabilities into ergonomic alerts.

Separates model inference from decision rules so hysteresis, session tracking,
and threshold behavior can be verified deterministically without a webcam.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping

from src.config import AlertPolicyConfig, CLASS_NAMES, DEFAULT_POLICY


@dataclass(frozen=True)
class PostureDecision:
    """Decision output produced for each processed frame or image."""

    predicted_class: str
    slouch_prob: float
    confidence: float
    is_slouch_frame: bool
    alert_active: bool
    slouch_streak: int
    clear_streak: int
    good_posture_ratio: float
    recommendation: str


class PostureAlertEngine:
    """Stateful N-on / M-off anti-flicker posture monitor."""

    def __init__(
        self,
        slouch_threshold: float | None = None,
        policy: AlertPolicyConfig = DEFAULT_POLICY,
    ) -> None:
        self.policy = policy
        self.slouch_threshold = (
            policy.default_slouch_threshold if slouch_threshold is None else slouch_threshold
        )
        if not (0.05 <= self.slouch_threshold <= 0.95):
            raise ValueError(f"Invalid slouch_threshold: {self.slouch_threshold}")

        self.slouch_streak = 0
        self.clear_streak = 0
        self.alert_active = False
        self.history: deque[str] = deque(maxlen=policy.rolling_window_size)
        self.total_active_frames = 0
        self.total_upright_frames = 0

    def reset(self) -> None:
        self.slouch_streak = 0
        self.clear_streak = 0
        self.alert_active = False
        self.history.clear()
        self.total_active_frames = 0
        self.total_upright_frames = 0

    def classify_probabilities(self, probs: Mapping[str, float]) -> tuple[str, float, float, bool]:
        """Apply calibrated slouch operating threshold before argmax fallback."""
        for cls_name in CLASS_NAMES:
            if cls_name not in probs:
                raise KeyError(f"Missing probability for class '{cls_name}'")

        slouch_p = float(probs["slouch"])
        away_p = float(probs.get("away", 0.0))  # optional class; the public dataset has none
        upright_p = float(probs["upright"])

        # Safety-oriented operating point: trigger slouch when P(slouch) >= calibrated threshold
        # and user is not predominantly away from desk.
        if slouch_p >= self.slouch_threshold and slouch_p >= away_p:
            return "slouch", slouch_p, slouch_p, True

        best_cls = "away" if away_p >= upright_p else "upright"
        best_conf = away_p if best_cls == "away" else upright_p
        return best_cls, slouch_p, best_conf, False

    def step(self, probs: Mapping[str, float]) -> PostureDecision:
        """Update temporal state with one frame's class probability distribution."""
        pred_cls, slouch_p, conf, is_slouch = self.classify_probabilities(probs)
        self.history.append(pred_cls)

        if pred_cls != "away":
            self.total_active_frames += 1
            if pred_cls == "upright":
                self.total_upright_frames += 1

        if is_slouch:
            self.slouch_streak += 1
            self.clear_streak = 0
            if self.slouch_streak >= self.policy.trigger_frames_n:
                self.alert_active = True
        else:
            self.clear_streak += 1
            self.slouch_streak = 0
            if self.clear_streak >= self.policy.recover_frames_m:
                self.alert_active = False

        good_ratio = (
            self.total_upright_frames / self.total_active_frames
            if self.total_active_frames > 0
            else 1.0
        )

        recommendation = self._build_recommendation(pred_cls, is_slouch, good_ratio)
        return PostureDecision(
            predicted_class=pred_cls,
            slouch_prob=slouch_p,
            confidence=conf,
            is_slouch_frame=is_slouch,
            alert_active=self.alert_active,
            slouch_streak=self.slouch_streak,
            clear_streak=self.clear_streak,
            good_posture_ratio=good_ratio,
            recommendation=recommendation,
        )

    def _build_recommendation(self, pred_cls: str, is_slouch: bool, good_ratio: float) -> str:
        if self.alert_active:
            return (
                f"CẢNH BÁO: Ngồi cúi sát / gù lưng liên tục! Hãy thẳng lưng và lùi xa màn hình 50-60cm "
                f"(Tỷ lệ ngồi chuẩn phiên này: {good_ratio * 100:.0f}%)."
            )
        if is_slouch:
            return (
                f"Nhắc nhẹ ({self.slouch_streak}/{self.policy.trigger_frames_n}): "
                "Phát hiện dấu hiệu hơi cúi, đang theo dõi chống nhiễu..."
            )
        if pred_cls == "away":
            return "Tạm nghỉ / Rời bàn học — đồng hồ tư thế đang tạm dừng."
        return f"Tư thế tốt! Duy trì thẳng lưng (Tỷ lệ ngồi chuẩn: {good_ratio * 100:.0f}%)."
