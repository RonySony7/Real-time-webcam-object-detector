"""Run pretrained YOLO object detection on a webcam in real time."""

from __future__ import annotations

import argparse
import sys
import time

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path/name (default: yolo11n.pt)")
    parser.add_argument("--confidence", type=float, default=0.35, help="minimum confidence from 0 to 1")
    parser.add_argument("--width", type=int, default=640, help="requested webcam width")
    parser.add_argument("--height", type=int, default=480, help="requested webcam height")
    parser.add_argument("--device", default="0", help="inference device (default: first NVIDIA GPU; use cpu to force CPU)")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (default: 640; lower can be faster)")
    parser.add_argument("--full-precision", action="store_true", help="disable FP16 inference on supported GPUs")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.width < 1 or args.height < 1:
        parser.error("--width and --height must be positive")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")
    return args


def main() -> int:
    args = parse_args()
    try:
        model = YOLO(args.model)
    except Exception as exc:
        print(f"Could not load model {args.model!r}: {exc}", file=sys.stderr)
        return 1

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        print(
            f"Could not open camera {args.camera}. Check camera permissions or try another --camera index.",
            file=sys.stderr,
        )
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    window_name = "Real-Time Object Detection (q/Esc to quit)"
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    print("Webcam detection running. Press q or Esc in the video window to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            predict_options = {
                "source": frame,
                "conf": args.confidence,
                "verbose": False,
                "device": args.device,
                "imgsz": args.imgsz,
            }
            if not args.full_precision:
                predict_options["quantize"] = 16
            result = model.predict(**predict_options)[0]
            annotated = result.plot()

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-9)
            previous_time = now
            smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps
            cv2.putText(
                annotated,
                f"FPS: {smoothed_fps:.1f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

