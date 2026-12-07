"""Train YOLO12s for Pothole and Speed Bump detection."""
from pathlib import Path
import shutil
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data.yaml"
DESTINATION = ROOT / "models" / "best_yolo12.pt"


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)

    model = YOLO("yolo12s.pt")
    model.train(
        data=str(DATA_YAML),
        imgsz=640,
        epochs=100,
        batch=16,
        cos_lr=True,
        patience=25,
        # Road-surface augmentations
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        degrees=2.0,
        translate=0.1,
        shear=0.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        project=str(ROOT / "runs"),
        name="yolo12s_pothole_speedbump",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
    )

    # Ultralytics exposes the trainer's actual output directory here.
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training completed but best.pt is missing: {best}")

    shutil.copy2(best, DESTINATION)
    print(f"Best weights saved to: {DESTINATION}")


if __name__ == "__main__":
    main()
