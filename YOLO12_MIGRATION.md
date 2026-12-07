# YOLO12 migration

## Structure

- data/ — optional dataset storage; keep data.yaml in the repository root
- models/ — trained best_yolo12.pt checkpoint
- src/train.py — YOLO12s training
- src/inference_video.py — video tracking and annotation
- outputs/ — result.mp4

## Install

Use Python 3.10–3.12 in a virtual environment. On Windows PowerShell:

    python -m venv .venv
    .venv\\Scripts\\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

For NVIDIA, install a PyTorch build matching your CUDA environment using the official PyTorch installation selector. FlashAttention is optional, not required, and must be installed only when its GPU/CUDA/PyTorch compatibility requirements are met.

## Check data.yaml

Your existing root data.yaml must point to YOLO-format train and validation images (and optional test images). Confirm the class mapping exactly matches:

    names:
      0: Pothole
      1: Speed Bump

Do not overwrite your dataset paths with example paths.

## Train

    python src/train.py

The script starts from yolo12s.pt, trains at 640 pixels with cos_lr=True and patience=25, applies road-suitable augmentation (flipud=0.0), and copies the best checkpoint to models/best_yolo12.pt.

## Video inference

    python src/inference_video.py --source path/to/road_video.mp4

Optional:

    python src/inference_video.py --source path/to/road_video.mp4 --conf 0.30 --output outputs/result.mp4

ByteTrack persistent IDs provide cumulative unique-object estimates. Track fragmentation or ID reassignment can affect counts; objects without an ID are drawn but not included in the unique totals. Press Q to stop early.

## API compatibility

The scripts use the current Ultralytics Python API: YOLO(), model.train(), and model.track(persist=True, tracker=...). No deprecated YOLOv8 CLI arguments or legacy API calls are used. YOLO12 models are loaded via the Ultralytics package.
