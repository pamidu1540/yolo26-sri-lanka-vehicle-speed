# YOLO26 Sri Lankan Vehicle Detection and Speed Toolkit

YOLO26s vehicle detection trained on the IISc AIM UVH-26 dataset, with ONNX inference, Colab/Kaggle training notebooks, and a calibrated video speed-estimation utility.

> **Scope:** The included model was trained and scored on an Indian traffic dataset. It has not been validated for Sri Lankan roads. Sri Lankan footage in the example is a qualitative smoke test, not a speed benchmark.

## Download the ONNX model`n`nThe ONNX detector is available as a versioned model artifact at [GitHub Release v1.0.0](https://github.com/pamidu1540/yolo26-sri-lanka-vehicle-speed/releases/tag/v1.0.0) and as an LFS file in `models/yolo26s_uvh26.onnx`. Download the release asset with GitHub CLI:`n`n```powershell`ngh release download v1.0.0 --repo pamidu1540/yolo26-sri-lanka-vehicle-speed --pattern "*.onnx"`n````n`nFor automated consumers, pin the source repo to commit `39ca5fc98f47314dfe0f5445d85d70e2536b4137` and use `models/yolo26s_uvh26.onnx`. SHA-256: `6d893945424106fb9a51372f2fcee5ccea17ba334f85d2695008c754a1c7ca23`.`n`nGitHub Packages does not provide a generic model or binary package registry. The model is therefore published as a versioned GitHub Release asset and tracked in Git LFS; this keeps direct downloads and versioning without disguising the ONNX file as an unrelated container package.`n`n## Clone with Git LFS

The complete ONNX model, PyTorch checkpoint, and 720p demo video are stored with **Git Large File Storage (LFS)**. Install Git LFS before cloning:

```powershell
git lfs install
git clone https://github.com/pamidu1540/yolo26-sri-lanka-vehicle-speed.git
cd yolo26-sri-lanka-vehicle-speed
git lfs pull
git lfs fsck
```

This repository is public. If cloning with LFS downloads disabled, run `git lfs pull` afterward. A tiny text file beginning `version https://git-lfs.github.com/spec/v1` is an LFS pointer: fetch the real binary before inference. Downloading a source ZIP may leave pointers depending on GitHub's archive settings.

The former model parts and assembly helper have been removed from the current branch. Model paths and SHA-256 hashes remain unchanged. Historical commits retain their earlier files; no history rewrite is required.

## Sri Lankan cumulative counting demo

[Watch or download the 19-second video](examples/Sri_Lanka_Traffic_Count_720p.mp4) · [Run metadata and crossing events](examples/sri_lanka_counting_metadata.json)

![Cumulative vehicle counting dashboard](examples/sri_lanka_counting_preview.png)

The annotated H.264 video is **1280 × 720, 30 FPS, 19 seconds**, with 15 Hz detection/tracking on the local RTX 4050 via ONNX Runtime DirectML. It shows track IDs, motion trails, a counting gate, cumulative per-class totals, direction totals, and the number of currently confirmed tracks.

| Estimated gate crossings | Count |
|---|---:|
| Car | 3 |
| Motorcycle | 7 |
| Van | 2 |
| Three-wheeler / bus / truck | 0 |
| **Total** | **12** |
| Toward camera | 8 |
| Away from camera | 4 |

Each confirmed track contributes at most once when it crosses the displayed gate. Vehicles that never cross it are not included in the cumulative total. These are automated estimates, not manually validated ground truth: missed detections, class errors, ID changes, occlusion, and drone motion can change the result. The demo does not estimate speed.

Footage: **Rudi De Ceuster**, [Drone View of Traffic on a Road by the Beach, Sri Lanka](https://www.pexels.com/video/drone-view-of-traffic-on-a-road-by-the-beach-sri-lanka-13047294/), under the [Pexels license](https://www.pexels.com/license/). The published video is an edited inference demonstration with credit in the video and notices; the unmodified source is not included.

To reproduce this specific example on Windows, install `requirements-inference.txt` and FFmpeg with libx264, then download the original 1920 × 1080 clip:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -L --fail "https://videos.pexels.com/video-files/13047294/13047294-hd_1920_1080_60fps.mp4" -o data/coastal_traffic.mp4
python scripts/cumulative_count_demo.py --video data/coastal_traffic.mp4 --output runs/coastal_counting.mp4 --device-id 1
```

Pass `--ffmpeg` if FFmpeg is not on PATH. DirectML adapter numbering varies by computer. The script uses the source-specific crop and gate coordinates; adapt the geometry and validate the tracker for other footage. It uses motion/size association and class voting; the separate speed estimator uses Ultralytics ByteTrack.

## Contents

- `models/yolo26s_uvh26.onnx` — 640 × 640 ONNX detector, verified with ONNX Runtime.
- `models/yolo26s_uvh26.pt` — Ultralytics checkpoint used for training and the tracking/speed utility.
- `notebooks/kaggle_t4_training.ipynb` — full UVH-26 training notebook used to produce the included weights.
- `notebooks/colab_l4_training.ipynb` — Colab L4 training/export notebook with optional Sri Lankan data sources.
- `scripts/video_inference.py` — ONNX video inference with DirectML or CPU.
- `scripts/vehicle_count_dashboard.py` — original dashboard with visible per-frame detections.
- `scripts/cumulative_count_demo.py` — polished 720p tracked gate-crossing demo.
- `examples/Sri_Lanka_Traffic_Count_720p.mp4` — the annotated 19-second demo, stored with Git LFS.
- `scripts/speed_estimator.py` — ByteTrack-based speed estimation from a fixed, calibrated camera.
- `scripts/train_uvh26_colab.py` — standalone UVH-26 training entry point for Colab.
- `results/uvh26_full_metadata.json` and `results/results.csv` — training provenance and evaluation.

The full training images and unmodified stock footage are not included. The notebook downloads the training dataset when run. The edited coastal-road inference video is included; both video examples are credited in [Third-party notices](THIRD_PARTY_NOTICES.md).

## Model and evaluation

| Metric | UVH-26 validation |
|---|---:|
| Precision | 83.1% |
| Recall | 83.8% |
| mAP@0.50 | 89.0% |
| mAP@0.50:0.95 | 77.0% |

The reported validation split has 5,296 images after excluding one frame whose annotation dimensions did not match. The training split has 21,344 images after excluding five such frames. Per-class AP and source details are in `results/uvh26_full_metadata.json`.

The six classes are `car`, `motorcycle`, `bus`, `truck`, `van`, and `three_wheeler`. These scores measure the Indian UVH-26 validation set only. Test on labeled Sri Lankan footage before relying on the detector locally.

## Local ONNX video inference

Python 3.12 on Windows is the tested local configuration. Install the runtime dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-inference.txt
```

Run the annotated dashboard on a video file:

```powershell
python scripts/vehicle_count_dashboard.py `
  --model models/yolo26s_uvh26.onnx `
  --video path\to\traffic.mp4 `
  --location "Colombo, Sri Lanka" `
  --device-id 1 `
  --output runs\traffic_dashboard.mp4
```

The RTX 4050 laptop used for the included local demonstration selected ONNX Runtime's DirectML adapter 1. DirectML adapter numbering depends on the computer; use `--device-id` to select the NVIDIA adapter on your system. Use `--provider cpu` with `scripts/video_inference.py` to run on CPU.

For a third-party sample, provide its attribution explicitly, for example:

```powershell
python scripts/vehicle_count_dashboard.py `
  --video path\to\traffic.mp4 `
  --location "Colombo, Sri Lanka" `
  --source-page "https://example.org/video" `
  --source-credit "Creator name" `
  --source-license "License name" `
  --output runs\traffic_dashboard.mp4
```

The original `vehicle_count_dashboard.py` displays per-frame detections and holds boxes between samples. Use the cumulative demo above for tracked gate crossings.

## Calibrated speed estimation

Speed needs a fixed camera, stable timestamps, and real-world calibration. With two virtual lines across the road, measure the road distance between them and run:

```powershell
python scripts/speed_estimator.py `
  --model models/yolo26s_uvh26.pt `
  --video path\to\fixed_camera.mp4 `
  --line-a 100 300 900 300 `
  --line-b 100 500 900 500 `
  --distance-m 8.0 `
  --output runs\speed_annotated.mp4 `
  --csv runs\speeds.csv
```

Replace the line coordinates and distance with measurements for the actual camera. The sample values are placeholders. Validate estimates against an independent speed reference before using them. A moving dashcam/POV video or an aerial clip without calibration cannot produce defensible km/h values.

Install the speed/training package set with `python -m pip install -r requirements-training.txt`.

## Training notebooks

### Kaggle T4

Open `notebooks/kaggle_t4_training.ipynb` in Kaggle, enable Internet and a GPU, then run all cells. The full UVH-26 image download is large (about 90 GB). The notebook records the dataset revision, failed/skipped images, validation metrics, and ONNX/PyTorch hashes.

### Google Colab L4

Open `notebooks/colab_l4_training.ipynb` in Colab and select an L4 GPU. Optional Roboflow sources require a preconfigured `ROBOFLOW_API_KEY` or Colab Secret; the notebook does not prompt for credentials. If eligible external data are unavailable, it can use COCO128 only as a smoke-test fallback. Do not deploy a fallback artifact as a Sri Lankan traffic model.

Each notebook documents its own sources and caveats. Optional datasets in the L4 notebook are not included in the trained weights described here. Review their current terms before downloading or using them.

## Dataset attribution

The included weights use the IISc AIM **UVH-26** release, version `v1.0`, `Majority Voting` annotations, dataset revision `59f82c57821e8a54dc40bc1f42e83909dbad0b70`. The dataset is marked **CC BY 4.0**. The images are Indian traffic-camera footage, so this model's headline evaluation is not a Sri Lankan benchmark.

Please credit the dataset authors when redistributing or publishing results:

> Akash Sharma, Chinmay Mhatre, Sankalp Gawali, Ruthvik Bokkasam, Brij Kishore, Vishwajeet Pattanaik, Tarun Rambha, Abdul R. Pinjari, Vijay Kovvali, Anirban Chakraborty, Punit Rathore, Raghu Krishnapuram, and Yogesh Simmhan. “Towards Image Annotations and Accurate Vision Models for Indian Traffic, Preliminary Dataset Release, UVH-26-v1.0.” Indian Institute of Science, Technical Report, arXiv:2511.02563, 2025. https://doi.org/10.48550/arXiv.2511.02563

Dataset: [IISc AIM UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26). The repository contains model artifacts and metadata, not the source dataset images. More licensing details and credits are in [Third-party notices](THIRD_PARTY_NOTICES.md).

## Reproducibility and integrity

- Training seed: 42.
- Input size: 640 × 640.
- Data revision, annotation variant, split counts, per-class metrics, and skipped images: `results/uvh26_full_metadata.json`.
- SHA-256 hashes for the shipped weights: `SHA256SUMS.txt`.
- ONNX output shape: `(1, 10, 8400)`.

Verify the model files on Windows:

```powershell
Get-FileHash models\yolo26s_uvh26.onnx -Algorithm SHA256
Get-FileHash models\yolo26s_uvh26.pt -Algorithm SHA256
```

## Licenses

The repository includes an MIT license for original contributions where they can be licensed independently. This does **not** relicense Ultralytics code/models, the trained weights, or third-party datasets. Ultralytics describes its open-source models and code under AGPL-3.0 (with a separate Enterprise option); review the current upstream terms before redistributing or deploying these artifacts. UVH-26 is CC BY 4.0 and requires attribution. See [Third-party notices](THIRD_PARTY_NOTICES.md) and [License scope](LICENSE_SCOPE.md).

## Credits

- Vehicle model/training framework: [Ultralytics](https://github.com/ultralytics/ultralytics), YOLO26.
- Training dataset: [IISc AIM UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26), CC BY 4.0.
- Colombo dashboard preview: [Oshada Geeth (OGEE), Pexels](https://www.pexels.com/video/colombo-sri-lanka-drone-view-18993618/), under the [Pexels license](https://www.pexels.com/license/). The source video is not included.

- Coastal-road cumulative demo: Rudi De Ceuster / Pexels, clip 13047294, edited under the Pexels license.
