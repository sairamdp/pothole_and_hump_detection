"""Track road defects in an MP4 and export an annotated video."""
import argparse
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "best_yolo12.pt"
DEFAULT_OUTPUT = ROOT / "outputs" / "result.mp4"
COLORS = {"pothole": (40, 80, 240), "speed bump": (40, 200, 80)}

def get_name(names, class_id):
    return str(names.get(class_id, class_id)) if isinstance(names, dict) else str(names[class_id])

def main():
    parser = argparse.ArgumentParser(description="YOLO12 road video tracking")
    parser.add_argument("--source", required=True, help="Input .mp4 video")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--tracker", default="bytetrack.yaml")
    args = parser.parse_args()
    source, weights, output = (Path(p).expanduser().resolve() for p in (args.source, args.model, args.output))
    if not source.is_file(): raise FileNotFoundError(f"Video not found: {source}")
    if source.suffix.lower() != ".mp4": raise ValueError("Input must be an .mp4 file")
    if not weights.is_file(): raise FileNotFoundError(f"Model not found: {weights}; run src/train.py first")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read video dimensions")
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output}")
    seen = defaultdict(set)
    names = model.names
    ids = {str(v).strip().lower(): int(k) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    pothole_id, bump_id = ids.get("pothole"), ids.get("speed bump")
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            result = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, imgsz=640, verbose=False)[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().numpy().astype(int)
                classes = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()
                track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                for i, (xyxy, cls, confidence) in enumerate(zip(coords, classes, confidences)):
                    label = get_name(names, int(cls))
                    color = COLORS.get(label.strip().lower(), (255, 180, 0))
                    x1, y1, x2, y2 = map(int, xyxy)
                    tid = int(track_ids[i]) if track_ids is not None else None
                    tag = f"{label} {confidence:.2f}" + (f" | ID {tid}" if tid is not None else " | ID pending")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, tag, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                    if tid is not None:
                        if int(cls) == pothole_id: seen["Pothole"].add(tid)
                        elif int(cls) == bump_id: seen["Speed Bump"].add(tid)
            shade = frame.copy()
            cv2.rectangle(shade, (8, 8), (390, 82), (15, 15, 15), -1)
            cv2.addWeighted(shade, 0.65, frame, 0.35, 0, frame)
            cv2.putText(frame, f"Unique potholes: {len(seen['Pothole'])}", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 140, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Unique speed bumps: {len(seen['Speed Bump'])}", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 230, 120), 2, cv2.LINE_AA)
            writer.write(frame)
            cv2.imshow("YOLO12 Road Detection - press Q to stop", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    finally:
        cap.release(); writer.release(); cv2.destroyAllWindows()
    print(f"Unique potholes: {len(seen['Pothole'])}")
    print(f"Unique speed bumps: {len(seen['Speed Bump'])}")
    print(f"Annotated video: {output}")
    print("Counts use tracker IDs; objects without an ID are displayed but not counted.")

if __name__ == "__main__": main()
