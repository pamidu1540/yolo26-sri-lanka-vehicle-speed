# Third-party notices and dataset credits

## IISc AIM UVH-26 dataset

The shipped `yolo26s_uvh26.pt` and `yolo26s_uvh26.onnx` weights were trained using the UVH-26 `v1.0` release, `Majority Voting` annotations, revision `59f82c57821e8a54dc40bc1f42e83909dbad0b70`. The dataset card identifies the license as **Creative Commons Attribution 4.0 International (CC BY 4.0)**. The repository does not redistribute the 90 GB image dataset.

**Attribution:** Akash Sharma, Chinmay Mhatre, Sankalp Gawali, Ruthvik Bokkasam, Brij Kishore, Vishwajeet Pattanaik, Tarun Rambha, Abdul R. Pinjari, Vijay Kovvali, Anirban Chakraborty, Punit Rathore, Raghu Krishnapuram, and Yogesh Simmhan. *Towards Image Annotations and Accurate Vision Models for Indian Traffic, Preliminary Dataset Release, UVH-26-v1.0.* Indian Institute of Science, Technical Report, arXiv:2511.02563, November 2025. https://doi.org/10.48550/arXiv.2511.02563

- Dataset card: https://huggingface.co/datasets/iisc-aim/UVH-26
- License: https://creativecommons.org/licenses/by/4.0/
- Training/validation split in this run: 21,344 / 5,296 accepted frames; five training and one validation image skipped due to image/annotation dimension mismatch.
- Validation is on the publisher's Indian split; no Sri Lankan accuracy benchmark is included.

## Ultralytics YOLO26

Training and the included PyTorch weights use Ultralytics YOLO26. Ultralytics currently offers AGPL-3.0 and Enterprise licensing. The MIT license in this repository does not replace or override the applicable Ultralytics terms for the model, weights, or derivative work. Review the upstream license and obtain any separate permissions needed for your use:

- Project: https://github.com/ultralytics/ultralytics
- Licensing: https://www.ultralytics.com/license
- AGPL-3.0 text: https://www.gnu.org/licenses/agpl-3.0.html

## Optional datasets referenced by the Colab notebook

These sources are optional in `notebooks/colab_l4_training.ipynb`; they were **not used** to train the included UVH-26 weights. Dataset availability, versions, and terms can change. Recheck each source's current license and credit instructions before use.

| Dataset | Attribution and source | License shown by source |
|---|---|---|
| SRI LANKA VEHICLE | Thamindu, Roboflow Universe: https://universe.roboflow.com/thamindu/sri-lanka-vehicle | CC BY 4.0 |
| Sri Lanka Road Safety Dataset | Thushanprojects, Roboflow Universe: https://universe.roboflow.com/thushanprojects/sri-lanka-road-safety-dataset-oevhw | CC BY 4.0 |
| Sri Lankan Parking Violations | Not pinned to a specific project/version in the notebook; choose and credit a source only after reviewing its terms. | Must be checked at the selected source. |
| BDD100K | Berkeley DeepDrive: https://bdd-data.berkeley.edu/ | Access and license terms are controlled by its official portal; it is not downloaded automatically. |
| COCO128 fallback | Ultralytics COCO128 config; the notebook uses it only as a tiny pipeline smoke test if the configured external sources are unavailable. | Review COCO terms and original image rights: https://cocodataset.org/dataset/termsofuse.htm |

## Colombo dashboard preview

The example PNG is one annotated frame from a nine-second Colombo traffic-circle video by Oshada Geeth (OGEE): https://www.pexels.com/video/colombo-sri-lanka-drone-view-18993618/ . Pexels marks the clip free to use and modify; attribution is not required but is provided here. The original video is not included. Pexels license: https://www.pexels.com/license/ .

## Runtime dependencies

Python packages retain their own licenses. See package metadata for ONNX Runtime DirectML, OpenCV, NumPy, and Ultralytics. This project does not grant additional rights to any third-party package.

## Sri Lankan coastal-road cumulative counting video

`examples/Sri_Lanka_Traffic_Count_720p.mp4`, its preview PNG, and metadata derive from Rudi De Ceuster's footage, "Drone View of Traffic on a Road by the Beach, Sri Lanka": https://www.pexels.com/video/drone-view-of-traffic-on-a-road-by-the-beach-sri-lanka-13047294/ . The Pexels license permits free use and modification, including social-media use: https://www.pexels.com/license/ . This is licensed stock footage, not a claim of public-domain ownership. Credit is retained in the edited video and documentation.

Changes: 19-second selection, 720p H.264 export, detection/tracking overlays, a counting gate, direction and class totals, timeline, and dashboard. No unmodified source clip is redistributed. The dataset credits and model license scope above remain applicable; the root MIT license does not relicense the source footage.
