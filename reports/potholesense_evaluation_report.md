# PotholeSense AI Evaluation Report

**Project:** PotholeSense AI — Intelligent Road Damage Detection and Maintenance Prioritization  
**Evaluation date:** 14 October 2026  
**Status:** Latency benchmark completed; accuracy and video benchmarks pending suitable input data.

## Executive summary

| Measure | Result | Status |
|---|---|---|
| Accuracy | **Pending labelled test dataset.** No precision, recall, mAP, or confusion matrix was calculated. | Not measured |
| Image inference | **114.79 ms mean per application detector call**; 115.45 ms median, 130.87 ms P95; 8.71 images/s. | Measured on CPU |
| Video processing | No representative video is present, so processed FPS is **not measured**. | Pending |

The speed result is from the existing checkpoint and the eight bundled sample images. It is not a full video-pipeline or real-time claim.

## Project and model

The running application loads its model through `src.utils.config.resolve_model_path()`. That resolver prefers `models/road_damage_best.onnx` and then `models/road_damage_best.pt`. Only the PT checkpoint was present, so this evaluation used:

- **Checkpoint:** `models/road_damage_best.pt` (89,569,358 bytes)
- **SHA-256:** `7f2ceb8f6f3dfcc8fffd98cb488281be725150aed0f06cf21c4db72b5cd0a62b`
- **Task / backend:** Ultralytics object detection / PyTorch
- **Architecture evidence:** Ultralytics `DetectionModel`, four classes, depth multiplier 0.33, width multiplier 0.5, and C2f/SPPF/Detect layers; 11,137,148 parameters. This is consistent with a YOLOv8-small-style model.
- **Checkpoint class names and IDs:** 0 `Longitudinal Crack` (D00), 1 `Transverse Crack` (D10), 2 `Alligator Crack` (D20), 3 `Potholes` (D40). The application displays class 3 as singular `Pothole`.
- **Application inference defaults:** 640-pixel image size, confidence 0.25, NMS IoU 0.45, maximum 100 detections, batch size 1.

The project README attributes these weights to the interim `YOLOv8_Small_RDD.pt` model from the `oracl4/RoadDamageDetection` project, trained on CRDDC2022. That provenance is documentation, not independently verifiable training metadata in this workspace. The checkpoint’s embedded class count and order were inspected and agree with the application’s D00/D10/D20/D40 mapping. The checkpoint was not changed.

## Dataset availability and suitability

No local YOLO dataset configuration, labelled train/validation/test split, or ground-truth annotation files were found. The training notebook describes obtaining or converting data in a separate Colab workflow; it does not include that dataset in this workspace.

The workspace does contain eight curated `samples/` road images and six uploaded images. They have no accompanying ground-truth annotations and are not a representative held-out benchmark. The SQLite detections database contains application outputs, not independent ground truth. None of these was used to calculate accuracy. There is therefore no locally verifiable held-out test set, and **no accuracy metrics or validation plots are reported**. Accuracy values appearing elsewhere in the README were not treated as reproduced results for this checkpoint.

To enable a valid evaluation, prepare an independent YOLO-format test split and a dataset YAML, for example:

```yaml
path: C:\datasets\potholesense
train: train/images
val: valid/images
test: test/images
nc: 4
names: [D00, D10, D20, D40]
```

Use class IDs `0..3` in that exact order and YOLO normalized `class x_center y_center width height` labels. Include a label text file for each image (an empty file represents a verified negative image); labels must be checked against the image. Keep test images out of training. The evaluator rejects a missing selected split, class-order mismatch, malformed/out-of-range boxes, absent label files, an all-empty split, or any exact image path shared with training. It does not detect duplicate image content or near-duplicate scenes under different paths, so those still require dataset-level review.

## Accuracy evaluation

| Metric | Result |
|---|---:|
| Precision | Pending labelled test dataset |
| Recall | Pending labelled test dataset |
| mAP@50 | Pending labelled test dataset |
| mAP@50–95 | Pending labelled test dataset |
| Per-class precision / recall / AP | Pending labelled test dataset |
| Confusion matrix | Not generated |

The evaluator uses Ultralytics validation on the explicitly selected `test` split. Its validation defaults are confidence floor 0.001 and NMS IoU 0.70, suitable for retaining predictions for mAP calculation. These are distinct from the app/latency settings (confidence 0.25 and IoU 0.45). If validation is later run, the script writes Ultralytics result files and plots under `reports/validation/`; no such raw validation output exists from this run because there was no valid dataset to evaluate.

## Inference latency and throughput

### Measured conditions

- Exact checkpoint and SHA-256 listed above; PyTorch CPU backend.
- 640 image size, confidence 0.25, IoU 0.45, maximum 100 detections, batch size 1.
- Ten warm-up calls, followed by 50 timed predictions per timing view.
- The eight images in `samples/` were loaded into memory before timing and cycled through for the timed calls. Their source dimensions vary from 330×247 to 4864×3648; Ultralytics received `imgsz=640`.
- `time.perf_counter()` was used. The host had no CUDA-enabled PyTorch device, so GPU synchronization was not applicable.
- Image decoding, annotation drawing, Streamlit rendering, and file I/O are excluded from image inference timing.

### Results

| Timing view | Mean ms/image | Median ms/image | P95 ms/image | Throughput |
|---|---:|---:|---:|---:|
| Ultralytics forward stage (`Results.speed`) | 108.75 | 108.30 | 124.27 | 9.20 images/s |
| Full Ultralytics `predict` call, wall time | 112.05 | 111.60 | 127.73 | 8.92 images/s |
| Application `RoadDamageDetector.detect` call, wall time | **114.79** | **115.45** | **130.87** | **8.71 images/s** |

The forward-stage figure is Ultralytics’ internal model-stage timing. The `predict` wall time includes Ultralytics preprocessing, model execution, NMS, and result construction. The application call also converts and sorts its detections. The application call is the headline latency because it measures the project’s actual image inference entry point; it still excludes image loading and drawing. Throughput is the number of timed calls divided by their total measured wall time, at batch size 1.

## Video-processing benchmark

No representative video file exists in the project assets, so there are no measured frame counts, elapsed video-processing time, stride, or processed FPS to report. No synthetic video was substituted.

The evaluator accepts `--video` and defaults to stride 3, matching the video page’s default. When a real clip is supplied, its processing timer includes OpenCV decode, inference, tracking, and annotation, but excludes output encoding and Streamlit UI work. This is not a full upload-to-export application timing. The app’s current video-page stride is every third source frame; no end-to-end or real-time claim is made here.

## Hardware and software environment

| Component | Observed environment |
|---|---|
| OS | Windows 11 Home Single Language, version 10.0.26200 |
| CPU | 13th Gen Intel Core i7-13650HX, 14 cores / 20 logical processors |
| Memory | 25,383,718,912 bytes installed (about 23.6 GiB) |
| GPUs physically present | Intel UHD Graphics and NVIDIA GeForce RTX 4050 Laptop GPU |
| Actual inference device | CPU |
| PyTorch CUDA availability | `torch.cuda.is_available()` false; installed build `2.14.1+cpu`; zero CUDA devices visible |
| Python | 3.13.15 |
| Ultralytics | 8.4.175 |
| TorchVision | 0.29.1 |
| ONNX Runtime | 1.31.0 (not used for this checkpoint) |
| OpenCV | 5.0.0.93 |
| NumPy | 2.5.4 |
| Pillow | 12.3.0 |
| Streamlit | 1.65.0 |
| pandas | 3.0.6 |
| pytest | 9.1.1 |

The project README describes different hardware and contains prior benchmark figures; those were not used because this run was performed on the machine and runtime listed above.

## Reproduction

The completed benchmark was run from the project root with:

```powershell
& 'C:\Users\RAHUL\AppData\Local\Programs\Python\Python313\python.exe' scripts\evaluate_model.py --runs 50 --warmup-runs 10 --imgsz 640 --conf 0.25 --iou 0.45 --val-conf 0.001 --val-iou 0.7 --output reports\potholesense_evaluation_results.json
```

To run accuracy validation after preparing a labelled dataset (replace the example path):

```powershell
& 'C:\Users\RAHUL\AppData\Local\Programs\Python\Python313\python.exe' scripts\evaluate_model.py --checkpoint models\road_damage_best.pt --data 'C:\datasets\potholesense\data.yaml' --split test --imgsz 640 --val-conf 0.001 --val-iou 0.7 --runs 50 --warmup-runs 10 --output reports\potholesense_evaluation_results.json
```

To benchmark a representative video separately:

```powershell
& 'C:\Users\RAHUL\AppData\Local\Programs\Python\Python313\python.exe' scripts\evaluate_model.py --checkpoint models\road_damage_best.pt --video 'C:\datasets\potholesense\representative_dashcam.mp4' --frame-stride 3 --imgsz 640 --runs 50 --warmup-runs 10 --output reports\potholesense_video_results.json
```

The script defaults to the application’s resolved model checkpoint and the sample-image directory. It saves machine-readable JSON. When accuracy validation runs successfully, Ultralytics also saves its validation CSV and plots (including a confusion matrix when supported) in the validation output directory.

## Limitations and next steps

- Accuracy is unmeasured until a correctly labelled and independent test split is made available. A confidence score or predictions on the curated photos are not accuracy measurements.
- Exact path overlap is checked, but identical image content under different paths and near-duplicate video frames are not automatically identified.
- The speed sample is small and curated; it supports a local inference timing statement, not a general deployment guarantee. CPU load, power mode, thermals, and background processes can affect latency.
- Video decoding, annotation, tracking, export encoding, and UI costs have not been benchmarked together on real footage.
- The physical NVIDIA GPU is not usable by this installed CPU-only PyTorch build. These results describe CPU execution only.
- Next: assemble and review the independent labelled test set; run the exact test-split command; retain its JSON/CSV/plots; then provide a representative dashcam clip and rerun the video measurement. No numerical future accuracy target is asserted in the absence of a project acceptance criterion.

## PowerPoint summary

- **Accuracy:** Pending labelled held-out test dataset; precision, recall, and mAP were not measured.
- **Speed:** CPU application detector call averaged **114.79 ms/image** (median 115.45 ms, P95 130.87 ms; 8.71 images/s), batch 1 at 640 pixels.
- **Evaluation status:** Image latency completed with 10 warm-ups and 50 timed runs; accuracy and video FPS remain pending because no labelled test split or representative video was available.
