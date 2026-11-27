# YOLO26 Sri Lankan Vehicle Detection and Speed Toolkit

YOLO26s vehicle detection trained on the IISc AIM UVH-26 dataset, with ONNX inference, Colab/Kaggle training notebooks, and a calibrated video speed-estimation utility.

> **Scope:** The included model was trained and scored on an Indian traffic dataset. It has not been validated for Sri Lankan roads. Sri Lankan footage in the example is a qualitative smoke test, not a speed benchmark.

## Download trained models

The ONNX and PyTorch weights are attached to [Release v1.0.0](https://github.com/pamidu1540/yolo26-sri-lanka-vehicle-speed/releases/tag/v1.0.0). From the repository folder, download them into the paths used by the scripts:

```powershell
gh release download v1.0.0 --repo pamidu1540/yolo26-sri-lanka-vehicle-speed --pattern "*.onnx" --pattern "*.pt" --dir models
```

The repository is private, so authenticate with `gh auth login` first. Verify the model hashes against `SHA256SUMS.txt`.

## Contents

- `models/yolo26s_uvh26.onnx` — 640 × 640 ONNX detector, verified with ONNX Runtime.
- `models/yolo26s_uvh26.pt` — Ultralytics checkpoint used for training and the tracking/speed utility.
- `notebooks/kaggle_t4_training.ipynb` — full UVH-26 training notebook used to produce the included weights.
- `notebooks/colab_l4_training.ipynb` — Colab L4 training/export notebook with optional Sri Lankan data sources.
- `scripts/video_inference.py` — ONNX video inference with DirectML or CPU.
- `scripts/vehicle_count_dashboard.py` — annotated video with visible per-frame vehicle counts.
- `scripts/speed_estimator.py` — ByteTrack-based speed estimation from a fixed, calibrated camera.
- `scripts/train_uvh26_colab.py` — standalone UVH-26 training entry point for Colab.
- `results/uvh26_full_metadata.json` and `results/results.csv` — training provenance and evaluation.

The full training images are not included. The notebook downloads the source dataset when you run it. The Colombo sample video is also not included; the preview image is credited in [Third-party notices](THIRD_PARTY_NOTICES.md).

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

The dashboard's class numbers describe visible detections in each sampled frame. It does not identify unique vehicles or accumulate reliable traffic counts; boxes are held between sampled frames for display.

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
