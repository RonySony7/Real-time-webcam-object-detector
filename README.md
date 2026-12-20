# Real-Time Webcam Object Detection

A beginner-friendly computer vision project that runs object detection on a live webcam using a pretrained YOLO model. It draws labeled bounding boxes and reports the current FPS.

## Requirements

- Python 3.10 or newer (use the Python version already installed on your computer)
- A webcam
- Internet access on the first run so Ultralytics can download the model weights

## Setup (Windows PowerShell)

Open PowerShell in this project folder, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe detect_webcam.py
```

These commands use the virtual environment's Python directly, so activation is optional. If you prefer activation, run `.\.venv\Scripts\Activate.ps1` first, then use `python` for the remaining commands. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` in that terminal and activate again.

The first launch downloads `yolo11n.pt` (a small COCO model). If the webcam does not open, try another camera index with `--camera 1`. Press **q** or **Esc** in the video window to quit.

## Options

```powershell
.\.venv\Scripts\python.exe detect_webcam.py --camera 0 --model yolo11n.pt --confidence 0.35 --width 960 --height 540
```

- `--camera`: webcam index (usually 0)
- `--model`: Ultralytics model weights path or model name
- `--confidence`: minimum detection confidence, from 0 to 1
- `--width`, `--height`: requested camera resolution
- `--device`: inference device, e.g. `cpu`, `0` (first NVIDIA GPU), or `mps`

## What the project demonstrates

1. Capturing frames from a webcam with OpenCV.
2. Passing frames to a pretrained object-detection model.
3. Visualizing classes, confidence scores, and bounding boxes.
4. Measuring live inference/display FPS.

This is **inference**, not model training. The included model recognizes the 80 common COCO classes. For a machine-learning extension, collect and label images for your own classes, train a YOLO model, then pass the resulting `.pt` file with `--model path/to/best.pt`. Ultralytics' dataset and training documentation is at https://docs.ultralytics.com/modes/train/.

## Troubleshooting

- **No camera found:** close other apps using the camera, check OS camera permissions, and try `--camera 1`.
- **Slow video:** use the nano model `yolo11n.pt`, lower the camera resolution, or use a supported GPU with `--device 0`.
- **Model download issue:** check network access and try again; the model is cached after its first download.
- **Linux camera permissions:** ensure your user can access the video device (often the `video` group).

## Project structure

```text
detect_webcam.py   # webcam capture and real-time inference loop
requirements.txt   # Python dependencies
```

