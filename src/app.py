"""PostureGuard live app: webcam -> posture probabilities -> anti-flicker alert.

    python -m src.app                          # webcam 0, press q to quit
    python -m src.app --record docs/demo.mp4   # also save a face-blurred demo video
    python -m src.app --source some_video.mp4  # run on a recorded video instead

The model only sees each frame; the decision (N-on / M-off hysteresis, session
good-posture ratio, beep) lives in src/posture_logic.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from src.capture_dataset import anonymize_faces, load_face_detector
from src.config import APP_NAME, load_slouch_threshold
from src.model import PosturePredictor
from src.posture_logic import PostureAlertEngine

COLORS = {"upright": (60, 180, 60), "slouch": (0, 140, 255), "away": (160, 160, 160)}


def beep() -> None:
    try:
        import winsound
        winsound.Beep(880, 150)
    except Exception:
        print("\a", end="", flush=True)


def draw(frame, d, fps: float, threshold: float):
    h, w = frame.shape[:2]
    color = (0, 0, 255) if d.alert_active else COLORS[d.predicted_class]
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"{APP_NAME}: {d.predicted_class.upper()}  p_slouch={d.slouch_prob:.2f} (thr {threshold:.2f})",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"good posture {d.good_posture_ratio * 100:.0f}%  streak {d.slouch_streak}  {fps:.0f} fps",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if d.alert_active:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(frame, "SIT UP STRAIGHT!", (w // 2 - 150, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    return frame


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="Webcam index or video path")
    ap.add_argument("--record", type=Path, default=None, help="Save annotated, face-blurred video")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    predictor = PosturePredictor()
    threshold = load_slouch_threshold()
    engine = PostureAlertEngine(slouch_threshold=threshold)
    detector = load_face_detector()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {args.source}")
    writer = None
    start, last, fps, was_alert = time.time(), time.time(), 0.0, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            d = engine.step(predictor.predict_bgr(frame))
            if d.alert_active and not was_alert:
                beep()
                print(time.strftime("%H:%M:%S"), d.recommendation)
            was_alert = d.alert_active
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - last) if fps else 1 / max(1e-3, now - last)
            last = now
            vis = draw(anonymize_faces(frame, detector), d, fps, threshold)
            if args.record:
                if writer is None:
                    args.record.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not args.no_window:
                cv2.imshow(APP_NAME, vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if args.max_seconds and now - start > args.max_seconds:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Tỷ lệ ngồi đúng tư thế cả phiên: {engine.total_upright_frames}/{engine.total_active_frames} frame")


if __name__ == "__main__":
    main()
