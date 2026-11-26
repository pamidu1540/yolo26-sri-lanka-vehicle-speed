"""Prepare IISc UVH-26 and train a six-class YOLO26 detector on Colab."""

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

ROOT = Path(os.environ.get("UVH_ROOT", "/content/uvh26_yolo"))
DATA = ROOT / "dataset"
REPO = "iisc-aim/UVH-26"
SEED = 42
CLASSES = ["car", "motorcycle", "bus", "truck", "van", "three_wheeler"]
MAPPING = {
    "hatchback": "car", "sedan": "car", "suv": "car", "muv": "car",
    "two wheeler": "motorcycle", "bus": "bus", "mini bus": "bus",
    "minibus": "bus", "truck": "truck", "lcv": "truck",
    "tempo traveller": "van", "van": "van", "three wheeler": "three_wheeler",
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def normalize(name):
    return " ".join(name.lower().replace("-", " ").replace("_", " ").split())


def prepare_split(paths, revision, split, limit):
    folder = f"UVH-26-{split.title()}"
    filenames = {}
    for path in paths:
        if path.startswith(folder + "/data/") and path.lower().endswith(".png"):
            name = Path(path).name
            if name in filenames:
                raise ValueError(f"Duplicate dataset image filename: {name}")
            filenames[name] = path
    ann_path = hf_hub_download(
        REPO, f"{folder}/UVH-26-MV-{split.title()}.json", repo_type="dataset",
        revision=revision, token=False,
    )
    coco = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    target_ids = {}
    for category in coco["categories"]:
        matched = MAPPING.get(normalize(category["name"]))
        if matched:
            target_ids[category["id"]] = CLASSES.index(matched)
    if set(target_ids.values()) != set(range(len(CLASSES))):
        raise ValueError(f"Could not map all classes: {coco['categories']}")

    objects = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in target_ids and not ann.get("iscrowd"):
            objects[ann["image_id"]].append(
                (target_ids[ann["category_id"]], ann["bbox"])
            )
    items = sorted(coco["images"], key=lambda image: Path(image["file_name"]).name)
    if limit:
        random.Random(SEED).shuffle(items)
        items = items[:limit]
    image_dir = DATA / "images" / split
    label_dir = DATA / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    boxes = Counter()
    print(f"{split}: preparing {len(items)} of {len(coco['images'])} frames")

    def convert(item):
        name = Path(item["file_name"]).name
        if name not in filenames:
            raise ValueError(f"Image absent from repository index: {name}")
        width, height = item["width"], item["height"]
        rows = []
        counts = Counter()
        for index, (x, y, w, h) in objects[item["id"]]:
            if not all(map(math.isfinite, (x, y, w, h))):
                continue
            left, top = max(0, x), max(0, y)
            right, bottom = min(width, x + w), min(height, y + h)
            if right <= left or bottom <= top:
                continue
            rows.append(
                f"{index} {(left + right) / (2 * width):.7f} "
                f"{(top + bottom) / (2 * height):.7f} "
                f"{(right - left) / width:.7f} {(bottom - top) / height:.7f}"
            )
            counts[CLASSES[index]] += 1
        target = image_dir / (Path(name).stem + ".jpg")
        if not target.is_file():
            route = quote(filenames[name], safe="/")
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{route}"
            for attempt in range(7):
                try:
                    result = requests.get(url, timeout=(15, 70))
                    result.raise_for_status()
                    with Image.open(BytesIO(result.content)) as source:
                        if source.size != (width, height):
                            return None, {
                                "image": name,
                                "reason": "annotation dimensions differ from image",
                                "expected": [width, height],
                                "actual": list(source.size),
                            }
                        image = source.convert("RGB")
                        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                        temporary = target.with_suffix(".part")
                        image.save(temporary, format="JPEG", quality=91)
                        temporary.replace(target)
                    break
                except (requests.RequestException, OSError) as exc:
                    if attempt == 6:
                        raise
                    response = getattr(exc, "response", None)
                    if response is not None and response.status_code == 429:
                        retry_after = response.headers.get("Retry-After", "")
                        wait = int(retry_after) if retry_after.isdecimal() else 60
                        time.sleep(min(max(wait, 1), 300))
                    else:
                        time.sleep(2 ** attempt)
        label_dir.joinpath(target.stem + ".txt").write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )
        return target, counts

    output = []
    skipped = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, (target, counts) in enumerate(pool.map(convert, items), start=1):
            if target is None:
                skipped.append(counts)
                print(f"{split}: skipped {counts['image']}: {counts['reason']}")
            else:
                output.append(target.as_posix())
                boxes.update(counts)
            if index % 100 == 0 or index == len(items):
                print(f"{split}: {index}/{len(items)} processed; {len(skipped)} skipped")
    if set(boxes) != set(CLASSES):
        raise ValueError(f"{split} lacks some target classes: {boxes}")
    filelist = DATA / f"{split}.txt"
    filelist.write_text("\n".join(output) + "\n", encoding="utf-8")
    return {"images": len(output), "boxes": dict(boxes), "list": str(filelist),
            "skipped_images": skipped}


def main():
    mode = sys.argv[1]
    if mode not in {"pilot", "full"}:
        raise ValueError("Choose pilot or full.")
    size = sys.argv[2] if len(sys.argv) > 2 else "s"
    if size not in {"s", "m", "l"}:
        raise ValueError("Choose YOLO26 s, m or l.")
    ROOT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable with Torch {torch.__version__}")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU {gpu.name} with {gpu.total_memory / 2**30:.1f} GiB, Torch {torch.__version__}")
    api = HfApi()
    info = api.dataset_info(REPO, token=False)
    revision = info.sha
    if not revision:
        raise RuntimeError("Could not pin the dataset revision.")
    print(f"UVH-26 revision: {revision}")
    paths = api.list_repo_files(REPO, repo_type="dataset", revision=revision, token=False)
    train = prepare_split(paths, revision, "train", 1000 if mode == "pilot" else 0)
    val = prepare_split(paths, revision, "val", 250 if mode == "pilot" else 0)
    if set(train["boxes"]) != set(val["boxes"]):
        raise RuntimeError("Train and validation class coverage differs.")
    config = ROOT / f"uvh26-{mode}.yaml"
    config.write_text(yaml.safe_dump({
        "path": str(DATA), "train": train["list"], "val": val["list"], "names": CLASSES,
    }), encoding="utf-8")
    run_name = f"{mode}-yolo26{size}"
    project = ROOT / "runs"
    checkpoint = project / run_name / "weights" / "last.pt"
    if os.environ.get("UVH_RESUME") == "1" and checkpoint.is_file():
        trainer = YOLO(str(checkpoint))
        trainer.train(resume=True)
    else:
        trainer = YOLO(f"yolo26{size}.pt")
        trainer.train(
            data=str(config), epochs=3 if mode == "pilot" else 25,
            time=None if mode == "pilot" else 5,
            device=0, imgsz=640, batch={"s": 12, "m": 8, "l": 6}[size],
            workers=4, amp=True, patience=7, seed=SEED, deterministic=True,
            project=str(project), name=run_name, exist_ok=True, save_period=1,
        )
    best_path = Path(trainer.trainer.best)
    if not best_path.is_file():
        raise RuntimeError("Training did not produce best.pt.")
    model = YOLO(str(best_path))
    metrics = model.val(
        data=str(config), imgsz=640, batch=8, device=0, workers=2,
        project=str(project), name=f"{run_name}-validation", exist_ok=True,
    )
    artifacts = ROOT / f"artifacts-{run_name}"
    artifacts.mkdir(exist_ok=True)
    model_path = artifacts / "best.pt"
    shutil.copy2(best_path, model_path)
    exported = Path(YOLO(str(model_path)).export(
        format="onnx", imgsz=640, batch=1, dynamic=False, opset=17, device="cpu",
    ))
    graph = onnx.load(exported)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    runtime = ort.InferenceSession(
        str(exported), sess_options=options, providers=["CPUExecutionProvider"]
    )
    name = runtime.get_inputs()[0].name
    ys = runtime.run(None, {name: np.zeros((1, 3, 640, 640), dtype=np.float32)})
    if not ys or any(not np.isfinite(y).all() for y in ys):
        raise RuntimeError("ONNX produced invalid output.")
    real_images = Path(val["list"]).read_text().splitlines()[:8]
    predict_args = {"imgsz": 640, "conf": 0.05, "verbose": False}
    native = model.predict(real_images, device=0, **predict_args)
    onnx_model = YOLO(str(exported), task="detect")
    deployed = [
        onnx_model.predict(path, device="cpu", **predict_args)[0] for path in real_images
    ]
    names = {index: name for index, name in enumerate(CLASSES)}
    if any(result.names != names for result in deployed):
        raise RuntimeError("ONNX class metadata mismatch.")
    metadata = {
        "dataset": REPO, "dataset_revision": revision, "license": "CC BY 4.0",
        "annotation_variant": "Majority Voting", "mode": mode, "model": f"yolo26{size}",
        "gpu": gpu.name, "train": train, "val": val, "class_names": CLASSES,
        "evaluation": "publisher Indian validation split; no Sri Lankan benchmark",
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
        "class_ap50_95": {
            CLASSES[int(c)]: float(ap) for c, ap in
            zip(metrics.box.ap_class_index, metrics.box.ap, strict=True)
        },
        "validation_speed_ms_per_image": metrics.speed,
        "pt_onnx_detection_counts": [[len(a.boxes), len(b.boxes)]
                                    for a, b in zip(native, deployed, strict=True)],
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (model_path, exported)},
    }
    write_json(artifacts / "metadata.json", metadata)
    for path in (config, best_path.parent.parent / "results.csv"):
        if path.is_file():
            shutil.copy2(path, artifacts / path.name)
    print("TRAINING_COMPLETE", json.dumps(metadata, default=str))


if __name__ == "__main__":
    # Preserve Colab's CUDA Torch and install a copy only of the tools we need.
    from importlib.metadata import version

    ROOT.mkdir(parents=True, exist_ok=True)
    constraints = ROOT / "constraints.txt"
    constraints.write_text(
        f"torch=={version('torch')}\ntorchvision=={version('torchvision')}\n",
        encoding="utf-8",
    )
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints),
        "ultralytics==8.4.218", "huggingface_hub>=0.31,<2", "onnx>=1.16,<2",
        "onnxslim", "onnxruntime>=1.18,<2",
    ], check=True)
    import numpy as np
    import onnx
    import onnxruntime as ort
    import requests
    import torch
    import yaml
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    from ultralytics import YOLO

    main()
