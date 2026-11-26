import argparse
import ast
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import cv2
import numpy as np
import onnxruntime as ort

from video_inference import infer


COLORS = {
    "car": (78, 204, 255),
    "motorcycle": (83, 156, 255),
    "bus": (114, 224, 150),
    "truck": (217, 117, 237),
    "van": (89, 190, 255),
    "three_wheeler": (104, 220, 232),
}
BG = (40, 27, 18)
PANEL = (55, 39, 27)
CARD = (67, 49, 35)
WHITE = (238, 244, 247)
MUTED = (146, 164, 182)
LIME = (96, 236, 174)
CYAN = (255, 206, 104)


def text(image, value, point, scale, color, thickness=1):
    cv2.putText(
        image,
        value,
        point,
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_boxes(frame, detections, names):
    for class_id, score, box in detections:
        name = names[class_id]
        color = COLORS.get(name, WHITE)
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        label = f"{name.replace('_', ' ').upper()} {score:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 2
        )
        y = max(text_height + 10, y1)
        cv2.rectangle(frame, (x1, y - text_height - 10),
                      (x1 + text_width + 12, y + 2), color, -1)
        text(frame, label, (x1 + 6, y - 4), 0.65, BG, 2)
    return frame


def render_dashboard(frame, detections, names, time_s, duration_s, fps, sample_hz, location):
    canvas = np.full((900, 1600, 3), BG, dtype=np.uint8)
    cv2.rectangle(canvas, (24, 22), (1576, 105), (51, 36, 24), -1)
    cv2.rectangle(canvas, (24, 22), (32, 105), LIME, -1)
    text(canvas, "TRAFFIC VISION", (52, 60), 0.92, WHITE, 2)
    text(canvas, "YOLO26s  /  ONNX  /  FRAME-LEVEL VEHICLE COUNTS",
         (54, 87), 0.42, MUTED, 1)
    text(canvas, location.upper(), (1190, 57), 0.55, WHITE, 1)
    text(canvas, "RTX 4050  |  DIRECTML", (1220, 84), 0.43, LIME, 1)

    video_x, video_y, video_w, video_h = 24, 128, 1152, 648
    resized = cv2.resize(frame, (video_w, video_h), interpolation=cv2.INTER_AREA)
    canvas[video_y : video_y + video_h, video_x : video_x + video_w] = resized
    cv2.rectangle(canvas, (video_x, video_y),
                  (video_x + video_w - 1, video_y + video_h - 1),
                  (84, 105, 125), 2)

    counts = Counter(names[class_id] for class_id, _, _ in detections)
    total = sum(counts.values())
    px, py, pw, ph = 1200, 128, 376, 648
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), PANEL, -1)
    text(canvas, "LIVE VEHICLE COUNT", (px + 22, py + 37), 0.53, MUTED, 1)

    cv2.rectangle(canvas, (px + 18, py + 56), (px + pw - 18, py + 190), CARD, -1)
    text(canvas, f"{total:02d}", (px + 32, py + 145), 2.85, LIME, 3)
    text(canvas, "VISIBLE", (px + 169, py + 112), 0.56, WHITE, 1)
    text(canvas, "in sampled frame", (px + 169, py + 140), 0.42, MUTED, 1)

    text(canvas, "BY VEHICLE CLASS", (px + 22, py + 226), 0.43, MUTED, 1)
    max_count = max(1, max(counts.values(), default=0))
    class_order = ["car", "motorcycle", "three_wheeler", "bus", "truck", "van"]
    for row, name in enumerate(class_order):
        y = py + 246 + row * 49
        color = COLORS[name]
        cv2.rectangle(canvas, (px + 18, y), (px + pw - 18, y + 40), CARD, -1)
        cv2.rectangle(canvas, (px + 18, y), (px + 22, y + 40), color, -1)
        label = name.replace("_", " ").upper()
        text(canvas, label, (px + 34, y + 26), 0.40, WHITE, 1)
        amount = counts.get(name, 0)
        bar_x, bar_y, bar_w = px + 199, y + 17, 94
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 7),
                      (57, 73, 92), -1)
        fill = int(bar_w * amount / max_count) if amount else 0
        if fill:
            cv2.rectangle(canvas, (bar_x, bar_y),
                          (bar_x + fill, bar_y + 7), color, -1)
        text(canvas, str(amount), (px + 322, y + 28), 0.63, color, 2)

    cv2.line(canvas, (px + 20, py + 558), (px + pw - 20, py + 558),
             (65, 82, 101), 1)
    text(canvas, f"INFERENCE  {fps:.1f} FPS", (px + 22, py + 590),
         0.42, CYAN, 1)
    text(canvas, f"SAMPLED  {sample_hz:.0f} FPS  /  {time_s:04.1f}s",
         (px + 22, py + 617), 0.36, MUTED, 1)

    footer_y = 814
    cv2.rectangle(canvas, (24, footer_y), (1576, footer_y + 48),
                  (51, 36, 24), -1)
    text(canvas, "FRAME COUNTS  |  NO TRACKING OR UNIQUE-VEHICLE CLAIM",
         (42, footer_y + 30), 0.39, MUTED, 1)
    text(canvas, f"{time_s:04.1f}s / {duration_s:04.1f}s",
         (1434, footer_y + 30), 0.39, WHITE, 1)
    cv2.rectangle(canvas, (24, 873), (1576, 879), (46, 62, 81), -1)
    progress = min(1.0, time_s / max(duration_s, 1e-6))
    cv2.rectangle(canvas, (24, 873), (24 + int(1552 * progress), 879), LIME, -1)
    return canvas, counts


def main():
    parser = argparse.ArgumentParser(
        description="Render Sri Lankan traffic detection with a live count dashboard."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "models" / "yolo26s_uvh26.onnx")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "vehicle_count_dashboard.mp4")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--device-id", type=int, default=1)
    parser.add_argument("--location", default="SRI LANKA")
    parser.add_argument("--source-page", default=None)
    parser.add_argument("--source-credit", default=None)
    parser.add_argument("--source-license", default=None)
    args = parser.parse_args()

    session = ort.InferenceSession(
        str(args.model),
        providers=[("DmlExecutionProvider", {"device_id": str(args.device_id)}),
                   "CPUExecutionProvider"],
    )
    if session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError(f"DirectML was not selected: {session.get_providers()}")
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    input_meta = session.get_inputs()[0]
    _, _, input_h, input_w = input_meta.shape

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / source_fps if frame_count else 0.0
    stride = max(1, round(source_fps / args.sample_fps))
    sampled_fps = source_fps / stride

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             source_fps, (1600, 900))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {args.output}")

    latest = []
    totals = Counter()
    maximum = Counter()
    sampled_frames = 0
    inference_seconds = 0.0
    frame_index = 0
    preview = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = frame_index / source_fps
            if frame_index % stride == 0:
                start = time.perf_counter()
                latest = infer(frame, session, input_meta, names,
                               input_w, input_h, args.confidence)
                inference_seconds += time.perf_counter() - start
                sampled_frames += 1
                current = Counter(names[class_id] for class_id, _, _ in latest)
                totals.update(current)
                for label, amount in current.items():
                    maximum[label] = max(maximum[label], amount)
            boxed = draw_boxes(frame.copy(), latest, names)
            canvas, _ = render_dashboard(
                boxed, latest, names, seconds, duration,
                sampled_frames / inference_seconds if inference_seconds else 0,
                sampled_fps, args.location,
            )
            if preview is None and seconds >= min(2.0, duration / 3):
                preview = canvas.copy()
            writer.write(canvas)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    metadata = {
        "source_video": str(args.video),
        "source_page": args.source_page,
        "source_creator": args.source_credit,
        "source_license": args.source_license,
        "model": str(args.model),
        "provider": session.get_providers()[0],
        "device_id": args.device_id,
        "gpu": f"DirectML adapter {args.device_id}",
        "video_seconds": round(frame_index / source_fps, 3),
        "video_fps": source_fps,
        "sampled_frames": sampled_frames,
        "sampled_fps": round(sampled_fps, 2),
        "mean_inference_pipeline_fps": round(sampled_frames / inference_seconds, 2),
        "confidence_threshold": args.confidence,
        "detections_across_sampled_frames": dict(totals),
        "max_visible_detections_in_a_sampled_frame": dict(maximum),
        "count_semantics": "Per-frame visible detections only; boxes are held between samples. No object tracking or unique vehicle totals.",
        "output_video": str(args.output),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if preview is not None:
        cv2.imwrite(str(args.output.with_name(f"{args.output.stem}_preview.png")), preview)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
