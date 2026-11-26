# Calibrated vehicle speed tracking for a fixed camera using Ultralytics YOLO tracking.
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASS_IDS = None  # None means all model classes; set to selected integer IDs if desired.

def point_side(point, line):
    (x1, y1), (x2, y2) = line
    return (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)

def crossing_time(prev_point, point, prev_t, t, line):
    a, b = point_side(prev_point, line), point_side(point, line)
    if a == b or a * b > 0:
        return None
    fraction = abs(a) / (abs(a) + abs(b))
    return prev_t + fraction * (t - prev_t)

def process_video(model_path, video_path, output_video, csv_path, line_a, line_b,
                  distance_m=None, homography=None, confidence=0.25, tracker="bytetrack.yaml"):
    if homography is None and (distance_m is None or distance_m <= 0):
        raise ValueError("Provide positive distance_m between line_a and line_b, or a calibrated 3x3 homography.")
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 25, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create video: {output_video}")
    states, events = defaultdict(dict), []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Prefer container timestamp; fall back to frame/FPS when unavailable.
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(ts) or ts <= 0:
                ts = frame_idx / (fps if fps > 0 else 25.0)
            result = model.track(frame, persist=True, tracker=tracker, conf=confidence, verbose=False)[0]
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()
                for box, track_id, cls in zip(boxes, ids, classes):
                    if VEHICLE_CLASS_IDS is not None and cls not in VEHICLE_CLASS_IDS:
                        continue
                    x1, y1, x2, y2 = box
                    point = ((x1 + x2) / 2.0, y2)
                    prev = states[track_id].get("last")
                    if prev is not None:
                        if homography is not None:
                            pts = cv2.perspectiveTransform(np.array([[prev[0], prev[1]], [point[0], point[1]]], dtype=np.float32).reshape(-1, 1, 2), np.asarray(homography, dtype=np.float32)).reshape(-1, 2)
                            speed = float(np.linalg.norm(pts[1] - pts[0]) / max(ts - prev[2], 1e-6) * 3.6)
                            label = f"ID {track_id} {speed:.1f} km/h"
                            events.append({"track_id": track_id, "class_id": cls, "timestamp_s": ts, "speed_kmh": speed, "method": "homography"})
                        else:
                            label = f"ID {track_id}"
                    else:
                        label = f"ID {track_id}"
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 80), 2)
                    cv2.putText(frame, label, (int(x1), max(20, int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,80), 2)
                    if prev is not None and homography is None:
                        ta = crossing_time((prev[0], prev[1]), point, prev[2], ts, line_a)
                        tb = crossing_time((prev[0], prev[1]), point, prev[2], ts, line_b)
                        if ta is not None:
                            states[track_id]["line_a"] = ta
                        if tb is not None:
                            states[track_id]["line_b"] = tb
                        if "line_a" in states[track_id] and "line_b" in states[track_id] and not states[track_id].get("written"):
                            elapsed = abs(states[track_id]["line_b"] - states[track_id]["line_a"])
                            if elapsed > 0:
                                kmh = 3.6 * float(distance_m) / elapsed
                                events.append({"track_id": track_id, "class_id": cls, "line_a_s": states[track_id]["line_a"], "line_b_s": states[track_id]["line_b"], "distance_m": distance_m, "speed_kmh": kmh})
                                states[track_id]["written"] = True
                                cv2.putText(frame, f"{kmh:.1f} km/h", (int(x1), int(y2)+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,80), 2)
                    states[track_id]["last"] = (point[0], point[1], ts)
            if homography is None:
                cv2.line(frame, tuple(map(int, line_a[0])), tuple(map(int, line_a[1])), (255, 180, 0), 2)
                cv2.line(frame, tuple(map(int, line_b[0])), tuple(map(int, line_b[1])), (0, 120, 255), 2)
            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        fields = ["track_id", "class_id", "line_a_s", "line_b_s", "timestamp_s", "distance_m", "speed_kmh", "method"]
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader(); out.writerows(events)
    return events

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True); parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="annotated.mp4"); parser.add_argument("--csv", default="speeds.csv")
    parser.add_argument("--line-a", nargs=4, type=float, required=True, metavar=("X1","Y1","X2","Y2"))
    parser.add_argument("--line-b", nargs=4, type=float, required=True, metavar=("X1","Y1","X2","Y2"))
    parser.add_argument("--distance-m", type=float, required=True, help="Measured road distance between lines")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    rows = process_video(args.model, args.video, args.output, args.csv,
                         (args.line_a[:2], args.line_a[2:]), (args.line_b[:2], args.line_b[2:]), args.distance_m)
    print(f"Wrote {len(rows)} speed records to {args.csv}")

if __name__ == "__main__":
    main()
