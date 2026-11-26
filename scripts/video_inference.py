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


def nms(boxes, scores, threshold=0.45):
    order = np.argsort(-scores)
    areas = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    while len(order):
        index = order[0]
        yield int(index)
        others = order[1:]
        if not len(others):
            break
        size = np.maximum(
            0,
            np.minimum(boxes[index, 2:], boxes[others, 2:])
            - np.maximum(boxes[index, :2], boxes[others, :2]),
        )
        overlap = np.prod(size, axis=1)
        union = areas[index] + areas[others] - overlap
        order = others[overlap / np.maximum(union, 1e-9) <= threshold]


def infer(frame, session, input_layer, names, width, height, confidence):
    image_height, image_width = frame.shape[:2]
    scale = min(width / image_width, height / image_height)
    resized_width = round(image_width * scale)
    resized_height = round(image_height * scale)
    resized = cv2.resize(frame, (resized_width, resized_height))
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas = np.full((height, width, 3), 114, dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized
    tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = tensor.astype(np.float32).transpose(2, 0, 1)[None] / 255.0

    raw = session.run(None, {input_layer.name: tensor})[0]
    if raw.ndim != 3 or raw.shape[:2] != (1, 4 + len(names)):
        raise RuntimeError(f"Unexpected model output shape {raw.shape}")
    if not np.isfinite(raw).all():
        raise RuntimeError("The model returned non-finite values")

    rows = raw[0].T
    class_ids = rows[:, 4:].argmax(axis=1)
    scores = rows[:, 4:].max(axis=1)
    keep = scores >= confidence
    rows, class_ids, scores = rows[keep], class_ids[keep], scores[keep]
    if not len(rows):
        return []

    centers = rows[:, :2]
    half_sizes = rows[:, 2:4] / 2
    boxes = np.concatenate((centers - half_sizes, centers + half_sizes), axis=1)
    boxes = (boxes - [left, top, left, top]) / scale
    boxes = np.clip(boxes, 0, [image_width - 1, image_height - 1] * 2)

    selected = []
    for class_id in np.unique(class_ids):
        group = np.flatnonzero(class_ids == class_id)
        selected.extend(
            group[index] for index in nms(boxes[group], scores[group])
        )
    selected.sort(key=lambda index: -scores[index])
    return [
        (int(class_ids[i]), float(scores[i]), boxes[i].astype(int).tolist())
        for i in selected[:300]
    ]


def draw_detections(frame, detections, names):
    colors = [
        (80, 224, 255),
        (56, 185, 255),
        (160, 111, 248),
        (133, 250, 149),
        (255, 165, 212),
        (93, 233, 255),
    ]
    for class_id, score, box in detections:
        x1, y1, x2, y2 = box
        color = colors[class_id % len(colors)]
        label = f"{names[class_id].replace('_', ' ')} {score:.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_y = max(18, y1 - 5)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def main():
    parser = argparse.ArgumentParser(description="Run YOLO26 ONNX on a short video.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolo26s_uvh26.onnx")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "vehicle_detections.mp4")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--provider", choices=("dml", "cpu"), default="dml")
    parser.add_argument("--device-id", type=int, default=1)
    args = parser.parse_args()

    if not args.video.is_file() or not args.model.is_file():
        raise FileNotFoundError("Video or ONNX model file does not exist")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    providers = (
        [("DmlExecutionProvider", {"device_id": str(args.device_id)}), "CPUExecutionProvider"]
        if args.provider == "dml"
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(args.model), sess_options=session_options, providers=providers)
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    input_layer = session.get_inputs()[0]
    _, _, input_height, input_width = input_layer.shape
    if not isinstance(input_height, int) or not isinstance(input_width, int):
        raise RuntimeError(f"Expected fixed input size, got {input_layer.shape}")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not width or not height:
        raise RuntimeError("Video reports invalid frame dimensions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video {args.output}")

    max_frames = frame_count if args.seconds <= 0 else min(frame_count, int(args.seconds * fps))
    stride = max(1, round(fps / args.sample_fps))
    frame_index = 0
    sampled_frames = 0
    detection_totals = Counter()
    detections = []
    inference_seconds = 0.0
    try:
        while frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                start = time.perf_counter()
                detections = infer(
                    frame, session, input_layer, names,
                    input_width, input_height, args.confidence,
                )
                inference_seconds += time.perf_counter() - start
                sampled_frames += 1
                for class_id, _, _ in detections:
                    detection_totals[names[class_id]] += 1
            frame = draw_detections(frame, detections, names)
            cv2.putText(
                frame,
                f"YOLO26 UVH-26 | sampled {sampled_frames} frames at {fps / stride:.1f} fps",
                (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    result = {
        "source_video": str(args.video),
        "model": str(args.model),
        "provider": session.get_providers()[0],
        "device_id": args.device_id if args.provider == "dml" else None,
        "processed_seconds": round(frame_index / fps, 3),
        "source_fps": fps,
        "frames_written": frame_index,
        "frames_inferred": sampled_frames,
        "inference_fps": round(sampled_frames / inference_seconds, 2) if inference_seconds else 0,
        "confidence_threshold": args.confidence,
        "detections_across_sampled_frames": dict(detection_totals),
        "annotated_video": str(args.output),
        "note": "Detections are repeated between sampled frames for display; no tracking or calibrated km/h is estimated.",
    }
    sidecar = args.output.with_suffix(".json")
    sidecar.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
