"""Privacy-preserving multi-source webcam capture tool for PostureGuard.

Captures distinct recording sessions mapped strictly to train / val / test splits
so adjacent frames from the same session never leak across splits.
Automatically detects and Gaussian-blurs faces before saving to disk.

Usage:
    python -m src.capture_dataset --auto-guided
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import CLASS_NAMES, DATASET_DIR


YUNET_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet.onnx"


def load_face_detector():
    """Return a face detector, or None when this OpenCV build ships none.

    OpenCV 5.x removed ``CascadeClassifier``; we then try YuNet if its ONNX file
    exists under ``models/``. With no detector, ``anonymize_faces`` falls back to
    blurring the upper-centre band where the face usually sits at a desk.
    """
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(str(cascade_path))
        if not detector.empty():
            return ("haar", detector)
    if hasattr(cv2, "FaceDetectorYN") and YUNET_MODEL.exists():
        return ("yunet", cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 320), 0.7))
    print("[WARN] No face detector available; using fixed upper-band blur fallback.")
    return None


def _detect_faces(frame_bgr: np.ndarray, detector) -> list[tuple[int, int, int, int]]:
    if detector is None:
        return []
    kind, det = detector
    if kind == "haar":
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = det.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40))
        return [tuple(int(v) for v in f) for f in faces]
    h, w = frame_bgr.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(frame_bgr)
    if faces is None:
        return []
    return [tuple(int(v) for v in f[:4]) for f in faces]


def _blur_box(out: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    pad_x = int(w * 0.15)
    pad_y = int(h * 0.15)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(out.shape[1], x + w + pad_x)
    y2 = min(out.shape[0], y + h + pad_y)
    roi = out[y1:y2, x1:x2]
    if roi.size > 0:
        ksize = max(31, (min(w, h) // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 25)


def anonymize_faces(frame_bgr: np.ndarray, detector) -> np.ndarray:
    """Blur face regions so raw identifiable faces never touch disk."""
    out = frame_bgr.copy()
    faces = _detect_faces(out, detector)
    if detector is None:
        h, w = out.shape[:2]
        # Fallback: blur the band where a seated user's face usually is.
        faces = [(w // 4, 0, w // 2, int(h * 0.55))]
    for (x, y, w, h) in faces:
        _blur_box(out, x, y, w, h)
    return out


def run_guided_capture(camera_index: int = 0, frames_per_session: int = 20, interval_sec: float = 0.35) -> None:
    """Guided quick capture separating sources cleanly across train / val / test."""
    detector = load_face_detector()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    plan = [
        ("train", "src01_desk_front", frames_per_session),
        ("train", "src02_angle_shift", frames_per_session),
        ("val", "src03_val_lighting", max(10, frames_per_session // 2)),
        ("test", "src04_test_heldout", max(10, frames_per_session // 2)),
    ]

    try:
        for split, source_tag, count in plan:
            for cls_name in CLASS_NAMES:
                out_dir = DATASET_DIR / split / cls_name
                out_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n[CHUẨN BỊ] Split={split.upper()} | Nguồn={source_tag} | Nhãn={cls_name} ({count} ảnh)")
                for countdown in range(4, 0, -1):
                    ret, frame = cap.read()
                    if ret:
                        preview = anonymize_faces(frame, detector)
                        cv2.putText(
                            preview,
                            f"Chuan bi [{split}] {cls_name} sau {countdown}s...",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 165, 255),
                            2,
                        )
                        cv2.imshow("PostureGuard Capture (Auto Face-Blur)", preview)
                        cv2.waitKey(1000)

                saved = 0
                while saved < count:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    safe_frame = anonymize_faces(frame, detector)
                    ts_ms = int(time.time() * 1000)
                    img_path = out_dir / f"{source_tag}_{cls_name}_{saved:03d}_{ts_ms}.jpg"
                    cv2.imwrite(str(img_path), safe_frame)
                    saved += 1

                    vis = safe_frame.copy()
                    cv2.putText(
                        vis,
                        f"Dang chup [{split}] {cls_name}: {saved}/{count}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 200, 0),
                        2,
                    )
                    cv2.imshow("PostureGuard Capture (Auto Face-Blur)", vis)
                    if (cv2.waitKey(int(interval_sec * 1000)) & 0xFF) == ord("q"):
                        print("Đã dừng theo yêu cầu người dùng.")
                        return
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Capture source-separated posture images with face blurring.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--frames", type=int, default=20, help="Frames per train session per class")
    parser.add_argument("--interval", type=float, default=0.35, help="Seconds between frames")
    args = parser.parse_args()
    run_guided_capture(camera_index=args.camera, frames_per_session=args.frames, interval_sec=args.interval)


if __name__ == "__main__":
    main()
