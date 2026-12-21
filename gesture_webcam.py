"""Recognize built-in and user-taught static hand gestures from a webcam."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-GestureRecognizer/resolve/main/"
    "gesture_recognizer.task"
)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--max-hands", type=int, default=2, help="maximum hands to recognize")
    parser.add_argument("--threshold", type=float, default=0.65, help="minimum built-in gesture score, 0 to 1")
    parser.add_argument("--stable-frames", type=int, default=3, help="matching frames required before showing a gesture")
    parser.add_argument(
        "--delegate",
        choices=("gpu", "cpu", "auto"),
        default="gpu",
        help="MediaPipe delegate (default: GPU; auto falls back to CPU)",
    )
    parser.add_argument("--teach", metavar="NAME", help="collect examples for a custom static gesture")
    parser.add_argument(
        "--custom-distance",
        type=float,
        default=0.16,
        help="maximum normalized landmark distance for a custom-gesture match",
    )
    args = parser.parse_args()
    if args.max_hands < 1:
        parser.error("--max-hands must be positive")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.stable_frames < 1:
        parser.error("--stable-frames must be positive")
    if args.custom_distance <= 0:
        parser.error("--custom-distance must be positive")
    if args.teach is not None and not args.teach.strip():
        parser.error("--teach requires a non-empty gesture name")
    return args


def cache_dir() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    return root / "RealTimeObjectDetector"


def ensure_model() -> Path:
    path = cache_dir() / "models" / "gesture_recognizer.task"
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".download")
    print("Downloading MediaPipe's gesture model (first run only)...")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, temporary_path.open("wb") as model_file:
            while chunk := response.read(1024 * 1024):
                model_file.write(chunk)
        if temporary_path.stat().st_size <= 1_000_000:
            raise RuntimeError("Downloaded model file is unexpectedly small.")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def custom_data_path() -> Path:
    return cache_dir() / "custom_gestures.json"


def load_custom_gestures() -> dict[str, list[list[float]]]:
    path = custom_data_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as data_file:
        payload = json.load(data_file)
    if payload.get("version") != 1 or not isinstance(payload.get("gestures"), dict):
        raise ValueError(f"Unsupported custom gesture data format: {path}")
    return payload["gestures"]


def save_custom_gestures(gestures: dict[str, list[list[float]]]) -> None:
    path = custom_data_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as data_file:
        json.dump({"version": 1, "gestures": gestures}, data_file, indent=2)
    temporary_path.replace(path)


def landmark_feature(landmarks, handedness: str) -> list[float] | None:
    points = np.asarray([[point.x, point.y] for point in landmarks], dtype=np.float32)
    points -= points[0]
    if handedness.lower() == "left":
        points[:, 0] *= -1
    scale = float(np.linalg.norm(points, axis=1).max())
    if scale < 1e-6:
        return None
    points /= scale
    return points.reshape(-1).tolist()


def match_custom_gesture(
    feature: list[float] | None,
    gestures: dict[str, list[list[float]]],
    max_distance: float,
) -> tuple[str | None, float]:
    if feature is None:
        return None, 0.0
    query = np.asarray(feature, dtype=np.float32)
    ranked: list[tuple[float, str]] = []
    for name, examples in gestures.items():
        if not examples:
            continue
        vectors = np.asarray(examples, dtype=np.float32)
        distances = np.sqrt(np.mean(np.square(vectors - query), axis=1))
        nearest = np.sort(distances)[: min(3, len(distances))]
        ranked.append((float(nearest.mean()), name))
    if not ranked:
        return None, 0.0
    ranked.sort()
    best_distance, best_name = ranked[0]
    if best_distance > max_distance:
        return None, 0.0
    # Avoid a custom label when two taught gestures are almost equally close.
    if len(ranked) > 1 and ranked[1][0] - best_distance < 0.025:
        return None, 0.0
    similarity = max(0.0, 1.0 - best_distance / max_distance)
    return best_name, similarity


def create_recognizer(path: Path, args: argparse.Namespace):
    tasks = mp.tasks
    vision = tasks.vision
    options_type = vision.GestureRecognizerOptions

    def create(delegate):
        options = options_type(
            base_options=tasks.BaseOptions(model_asset_path=str(path), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=args.max_hands,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        return vision.GestureRecognizer.create_from_options(options)

    if args.delegate == "cpu":
        return create(tasks.BaseOptions.Delegate.CPU), "CPU"
    if args.delegate == "gpu":
        return create(tasks.BaseOptions.Delegate.GPU), "GPU"
    try:
        return create(tasks.BaseOptions.Delegate.GPU), "GPU"
    except (RuntimeError, ValueError) as exc:
        print(f"MediaPipe GPU delegate unavailable; using CPU instead ({exc})", file=sys.stderr)
        return create(tasks.BaseOptions.Delegate.CPU), "CPU"


def run_recognition(recognizer, frame, timestamp_ms: int):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return recognizer.recognize_for_video(mp_image, timestamp_ms)


def hand_name(result, index: int) -> str:
    if index < len(result.handedness) and result.handedness[index]:
        return result.handedness[index][0].category_name
    return f"Hand {index + 1}"


def draw_hand(frame, landmarks, label: str, score: float, stable: bool) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(max(0, min(1, point.x)) * width), int(max(0, min(1, point.y)) * height))
        for point in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (90, 220, 100), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (40, 100, 255), -1, cv2.LINE_AA)

    x_values, y_values = zip(*points)
    left, top = max(0, min(x_values) - 12), max(24, min(y_values) - 32)
    right, bottom = min(width - 1, max(x_values) + 12), min(height - 1, max(y_values) + 12)
    cv2.rectangle(frame, (left, top), (right, bottom), (90, 220, 100), 2)
    shown_label = label.replace("_", " ") if stable else "Hold gesture..."
    text = f"{shown_label} {score:.2f}" if stable else shown_label
    cv2.putText(
        frame,
        text,
        (left, max(22, top - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> int:
    args = parse_args()
    try:
        recognizer, delegate_name = create_recognizer(ensure_model(), args)
    except Exception as exc:
        print(f"Could not prepare the MediaPipe Gesture Recognizer: {exc}", file=sys.stderr)
        if args.delegate == "gpu":
            print("GPU was requested and no CPU fallback was used. Try --delegate auto to allow fallback.", file=sys.stderr)
        else:
            print("Check the first-run model download and GPU driver, then try --delegate cpu.", file=sys.stderr)
        return 1

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        recognizer.close()
        print(f"Could not open camera {args.camera}. Check permissions or try another --camera index.", file=sys.stderr)
        return 1

    try:
        if args.teach:
            return teach_gesture(camera, recognizer, args, delegate_name)
        return recognize_gestures(camera, recognizer, args, delegate_name)
    finally:
        camera.release()
        recognizer.close()
        cv2.destroyAllWindows()


def teach_gesture(camera, recognizer, args: argparse.Namespace, delegate_name: str) -> int:
    name = args.teach.strip()
    gestures = load_custom_gestures()
    examples = gestures.setdefault(name, [])
    print(f"Teaching custom gesture '{name}'. Hold the pose and press C to save each example; vary hand angle slightly.")
    print("Capture at least 20 examples. Press q or Esc when finished.")
    timestamp = -1
    saved = 0
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read a frame from the webcam.", file=sys.stderr)
            return 1
        timestamp = max(time.monotonic_ns() // 1_000_000, timestamp + 1)
        result = run_recognition(recognizer, frame, timestamp)
        for landmarks in result.hand_landmarks:
            draw_hand(frame, landmarks, name, 1.0, True)
        cv2.putText(
            frame,
            f"TEACH: {name} | saved this run: {saved} | total: {len(examples)} | C capture, Q finish",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Teach Custom Gesture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            if not result.hand_landmarks:
                print("No hand detected; show your hand clearly before capturing.")
                continue
            feature = landmark_feature(result.hand_landmarks[0], hand_name(result, 0))
            if feature is None:
                print("Could not normalize that hand sample; try again.")
                continue
            examples.append(feature)
            save_custom_gestures(gestures)
            saved += 1
            print(f"Saved example {saved}; this gesture now has {len(examples)} examples.")
    if len(examples) < 5:
        print("Saved, but add more examples before relying on recognition (20 varied captures recommended).")
    else:
        print(f"Saved custom gesture '{name}' with {len(examples)} examples to {custom_data_path()}.")
    return 0


def recognize_gestures(camera, recognizer, args: argparse.Namespace, delegate_name: str) -> int:
    gestures = load_custom_gestures()
    histories: dict[str, deque[str | None]] = defaultdict(lambda: deque(maxlen=args.stable_frames))
    last_timestamp = -1
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    print(f"Gesture recognition running with MediaPipe {delegate_name}. Press q or Esc to quit.")
    print("Built-in: Open Palm, Closed Fist, Pointing Up, Thumb Down, Thumb Up, Victory, I Love You.")
    print(f"Custom gestures loaded: {len(gestures)}. Teach one with --teach NAME.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read a frame from the webcam.", file=sys.stderr)
            return 1
        last_timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
        result = run_recognition(recognizer, frame, last_timestamp)
        current_hands: set[str] = set()

        for index, landmarks in enumerate(result.hand_landmarks):
            key = hand_name(result, index)
            current_hands.add(key)
            feature = landmark_feature(landmarks, key)
            custom_name, custom_similarity = match_custom_gesture(feature, gestures, args.custom_distance)

            gesture = ""
            score = 0.0
            if custom_name is not None:
                gesture = f"Custom: {custom_name}"
                score = custom_similarity
            elif index < len(result.gestures) and result.gestures[index]:
                category = result.gestures[index][0]
                if category.category_name != "None" and category.score >= args.threshold:
                    gesture = category.category_name
                    score = category.score

            candidate = gesture or None
            histories[key].append(candidate)
            recent = list(histories[key])
            stable = (
                candidate is not None
                and len(recent) == args.stable_frames
                and all(item == candidate for item in recent)
            )
            draw_hand(frame, landmarks, candidate or "", score, stable)

        for key, history in histories.items():
            if key not in current_hands and history:
                history.append(None)

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - previous_time, 1e-9)
        previous_time = now
        smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps
        cv2.putText(
            frame,
            f"FPS: {smoothed_fps:.1f} | Delegate: {delegate_name}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Hand Gesture Recognition (q/Esc to quit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
