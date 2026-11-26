"""Evaluate a road-damage checkpoint and benchmark its inference pipeline.

Examples:
    python scripts/evaluate_model.py --runs 50 --warmup-runs 10
    python scripts/evaluate_model.py --data path\\to\\data.yaml --split test
    python scripts/evaluate_model.py --video path\\to\\dashcam.mp4 --frame-stride 3

Accuracy validation is only attempted when an explicitly selected labelled split is
available. The latency benchmark uses project samples and does not require labels.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.detector import RoadDamageDetector
from src.core.video import analyse_video
from src.utils import config
from src.utils.constants import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU_THRESHOLD,
    SUPPORTED_IMAGE_EXTENSIONS,
)

CLASS_CODES = ("D00", "D10", "D20", "D40")
CLASS_ALIASES = {
    "d00": "D00",
    "longitudinal": "D00",
    "longitudinal crack": "D00",
    "d10": "D10",
    "transverse": "D10",
    "transverse crack": "D10",
    "d20": "D20",
    "alligator": "D20",
    "alligator crack": "D20",
    "aligator crack": "D20",
    "d40": "D40",
    "pothole": "D40",
    "potholes": "D40",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_checkpoint, _ = config.resolve_model_path()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(default_checkpoint),
        help="Model checkpoint; defaults to the app's resolved checkpoint.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="YOLO dataset YAML. If omitted, accuracy validation is not run.",
    )
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Labelled split to evaluate; defaults to test, never train.",
    )
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument(
        "--val-conf",
        type=float,
        default=0.001,
        help="Validation confidence floor; 0.001 preserves detections for mAP.",
    )
    parser.add_argument(
        "--val-iou",
        type=float,
        default=0.7,
        help="Validation NMS IoU threshold (Ultralytics default).",
    )
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=config.SAMPLES_DIR,
        help="Directory of representative, unlabelled benchmark images.",
    )
    parser.add_argument("--video", type=Path, help="Optional representative video file.")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=3,
        help="Video: process every Nth frame, matching the app's default.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "potholesense_evaluation_results.json",
        help="JSON output path.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_class_name(value: Any) -> str | None:
    return CLASS_ALIASES.get(str(value).strip().casefold())


def installed_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def ordered_class_codes(names: Any) -> list[str]:
    if isinstance(names, dict):
        ordered = [names[key] for key in sorted(names, key=lambda key: int(key))]
    elif isinstance(names, (list, tuple)):
        ordered = list(names)
    else:
        return []
    return [normalize_class_name(name) or f"UNKNOWN:{name}" for name in ordered]


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty measurement set.")
    ordered = sorted(values)
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": float(np.percentile(ordered, 95)),
        "throughput_images_per_second": len(values) / (sum(values) / 1000.0),
        "measurements": len(values),
    }


def load_benchmark_images(samples_dir: Path) -> tuple[list[Path], list[np.ndarray]]:
    import cv2

    paths = sorted(
        path
        for path in samples_dir.glob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    images: list[np.ndarray] = []
    readable_paths: list[Path] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"WARNING: unreadable sample skipped: {path}")
            continue
        images.append(image)
        readable_paths.append(path)
    if not images:
        raise FileNotFoundError(f"No readable benchmark images in {samples_dir}")
    return readable_paths, images


def collect_dataset_images(split_value: Any, dataset_root: Path) -> list[Path]:
    image_extensions = set(SUPPORTED_IMAGE_EXTENSIONS)
    sources = split_value if isinstance(split_value, (list, tuple)) else [split_value]
    found: list[Path] = []

    for value in sources:
        source = Path(str(value))
        if not source.is_absolute():
            source = dataset_root / source
        source = source.resolve()
        if source.is_dir():
            found.extend(
                path.resolve()
                for path in source.rglob("*")
                if path.is_file() and path.suffix.lower() in image_extensions
            )
        elif source.is_file() and source.suffix.lower() == ".txt":
            for line in source.read_text(encoding="utf-8").splitlines():
                entry = line.strip()
                if not entry:
                    continue
                image_path = Path(entry)
                if not image_path.is_absolute():
                    image_path = source.parent / image_path
                if image_path.is_file() and image_path.suffix.lower() in image_extensions:
                    found.append(image_path.resolve())
        elif source.is_file() and source.suffix.lower() in image_extensions:
            found.append(source)
        else:
            raise FileNotFoundError(f"Dataset split entry does not resolve: {source}")

    return sorted(set(found))


def validate_dataset(
    data_path: Path,
    split: str,
    model_names: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ultralytics.data.utils import check_det_dataset, img2label_paths

    data_path = data_path.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    raw_data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError("Dataset YAML must contain a mapping.")
    if split not in raw_data or raw_data[split] in (None, "", []):
        raise ValueError(
            f"Dataset YAML has no '{split}' split. Refusing to substitute training data."
        )

    dataset = check_det_dataset(data_path, autodownload=False)
    if split not in dataset or not dataset[split]:
        raise ValueError(f"Ultralytics could not resolve the '{split}' split.")

    dataset_names = dataset.get("names", {})
    expected_order = list(CLASS_CODES)
    checkpoint_order = ordered_class_codes(model_names)
    dataset_order = ordered_class_codes(dataset_names)
    if checkpoint_order != expected_order:
        raise ValueError(
            "Checkpoint class order does not match D00, D10, D20, D40: "
            f"{checkpoint_order}"
        )
    if dataset_order != expected_order:
        raise ValueError(
            "Dataset class order does not match D00, D10, D20, D40: "
            f"{dataset_order}"
        )

    root = Path(dataset.get("path", data_path.parent)).resolve()
    images = collect_dataset_images(dataset[split], root)
    if not images:
        raise ValueError(f"No images found in the '{split}' split.")

    training_images: set[Path] = set()
    train_value = dataset.get("train")
    if train_value:
        training_images = set(collect_dataset_images(train_value, root))
    overlap = set(images) & training_images
    if overlap:
        raise ValueError(
            f"{len(overlap)} evaluation image(s) are also referenced by training."
        )

    label_paths = [Path(path) for path in img2label_paths([str(p) for p in images])]
    missing_labels: list[Path] = []
    box_count = 0
    class_counts = [0, 0, 0, 0]
    for image_path, label_path in zip(images, label_paths):
        if not label_path.is_file():
            missing_labels.append(label_path)
            continue
        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"Invalid YOLO label at {label_path}:{line_number}; expected 5 fields."
                )
            values = [float(field) for field in fields]
            class_id = int(values[0])
            if values[0] != class_id or not 0 <= class_id < len(CLASS_CODES):
                raise ValueError(
                    f"Invalid class id {fields[0]} at {label_path}:{line_number}."
                )
            if not all(math.isfinite(value) for value in values[1:]) or any(
                value < 0 or value > 1 for value in values[1:]
            ):
                raise ValueError(
                    f"Invalid normalized box at {label_path}:{line_number}."
                )
            if values[3] <= 0 or values[4] <= 0:
                raise ValueError(
                    f"Non-positive box dimensions at {label_path}:{line_number}."
                )
            box_count += 1
            class_counts[class_id] += 1

    if missing_labels:
        raise ValueError(
            f"{len(missing_labels)} of {len(images)} images have no label file "
            f"(first: {missing_labels[0]})."
        )
    if box_count == 0:
        raise ValueError(f"The '{split}' split has no non-empty annotations.")

    return dataset, {
        "split": split,
        "images": len(images),
        "label_files": len(label_paths),
        "bounding_boxes": box_count,
        "per_class_ground_truth_boxes": {
            code: count for code, count in zip(CLASS_CODES, class_counts)
        },
        "training_split_exact_path_overlap": 0,
        "exact_path_independence_check": (
            "No evaluation image path is referenced by the training split; "
            "near-duplicate content was not checked."
        ),
    }


def run_latency_benchmark(
    detector: RoadDamageDetector,
    images: list[np.ndarray],
    warmup_runs: int,
    runs: int,
    imgsz: int,
    conf: float,
    iou: float,
) -> dict[str, Any]:
    if warmup_runs < 0 or runs < 1:
        raise ValueError("--warmup-runs must be >= 0 and --runs must be >= 1.")

    for index in range(warmup_runs):
        detector.detect(
            images[index % len(images)], conf=conf, iou=iou, imgsz=imgsz
        )

    predict_wall_times: list[float] = []
    model_times: list[float] = []
    for index in range(runs):
        image = images[index % len(images)]
        started = time.perf_counter()
        result = detector._model.predict(
            image,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=detector.max_det,
            verbose=False,
        )[0]
        predict_wall_times.append((time.perf_counter() - started) * 1000.0)
        speed = getattr(result, "speed", {})
        if "inference" in speed:
            model_times.append(float(speed["inference"]))

    application_wall_times: list[float] = []
    for index in range(runs):
        started = time.perf_counter()
        detector.detect(
            images[index % len(images)], conf=conf, iou=iou, imgsz=imgsz
        )
        application_wall_times.append((time.perf_counter() - started) * 1000.0)

    return {
        "model_predict_call_wall_time": summarize(predict_wall_times),
        "application_detector_call_wall_time": summarize(application_wall_times),
        "ultralytics_forward_stage": (
            summarize(model_times) if len(model_times) == runs else None
        ),
        "notes": (
            "Wall time covers Ultralytics preprocessing, forward pass, NMS and result "
            "construction; excludes image decode, application rendering and file I/O. "
            "The forward-stage values come from Ultralytics Results.speed. Batch size is 1."
        ),
    }


def run_validation(
    detector: RoadDamageDetector,
    data_path: Path,
    split: str,
    imgsz: int,
    val_conf: float,
    val_iou: float,
    output_dir: Path,
) -> dict[str, Any]:
    dataset, inventory = validate_dataset(data_path, split, detector._model.names)
    from ultralytics import YOLO

    validation_root = output_dir / "validation"
    validation_root.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(detector.model_path), task="detect")
    metrics = model.val(
        data=str(data_path.resolve()),
        split=split,
        imgsz=imgsz,
        conf=val_conf,
        iou=val_iou,
        batch=1,
        device="cpu" if detector.backend == "pytorch" else None,
        plots=True,
        project=str(validation_root),
        name=f"{Path(str(detector.model_path)).stem}_{split}",
        exist_ok=True,
        verbose=True,
    )

    metric_box = metrics.box
    class_names = dataset.get("names", {})
    if isinstance(class_names, dict):
        ordered_names = [class_names[key] for key in sorted(class_names, key=int)]
    else:
        ordered_names = list(class_names)
    per_class = {}
    class_result_positions = {
        int(class_id): position
        for position, class_id in enumerate(metric_box.ap_class_index)
    }
    for class_id, name in enumerate(ordered_names):
        position = class_result_positions.get(class_id)
        if position is None:
            per_class[str(name)] = {
                "precision": None,
                "recall": None,
                "ap50": None,
                "ap50_95": None,
            }
            continue
        try:
            precision, recall, ap50, ap50_95 = metric_box.class_result(position)
            per_class[str(name)] = {
                "precision": float(precision),
                "recall": float(recall),
                "ap50": float(ap50),
                "ap50_95": float(ap50_95),
            }
        except IndexError:
            per_class[str(name)] = {
                "precision": None,
                "recall": None,
                "ap50": None,
                "ap50_95": None,
            }

    save_dir = Path(metrics.save_dir)
    return {
        "status": "completed",
        "dataset": str(data_path.resolve()),
        "split_inventory": inventory,
        "image_size": imgsz,
        "batch_size": 1,
        "confidence_threshold": val_conf,
        "iou_threshold": val_iou,
        "precision": float(metric_box.mp),
        "recall": float(metric_box.mr),
        "map50": float(metric_box.map50),
        "map50_95": float(metric_box.map),
        "per_class_metrics": per_class,
        "confusion_matrix_plot": (
            str(save_dir / "confusion_matrix.png")
            if (save_dir / "confusion_matrix.png").is_file()
            else None
        ),
        "validation_output_directory": str(save_dir),
        "ultralytics_results_csv": str(save_dir / "results.csv"),
    }


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file():
        print(f"ERROR: checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2

    detector = RoadDamageDetector(
        model_path=checkpoint,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        warmup=False,
    )
    sample_paths, images = load_benchmark_images(args.samples_dir.expanduser())
    model = detector._model
    architecture_model = getattr(model, "model", None)
    architecture_yaml = getattr(architecture_model, "yaml", {}) or {}
    architecture_layers = sorted(
        {
            type(layer).__name__
            for layer in getattr(architecture_model, "model", [])
        }
    )
    try:
        model_device = str(next(model.model.parameters()).device)
    except (AttributeError, StopIteration):
        model_device = "onnxruntime (provider reported by Ultralytics)"

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        torch_version = torch.__version__
    except ImportError:
        cuda_available = False
        gpu_names = []
        torch_version = None

    output: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "backend": detector.backend,
            "task": getattr(model, "task", "detect"),
            "architecture": {
                "module": type(architecture_model).__name__,
                "yaml_class_count": architecture_yaml.get("nc"),
                "depth_multiple": architecture_yaml.get("depth_multiple"),
                "width_multiple": architecture_yaml.get("width_multiple"),
                "layer_types": architecture_layers,
            },
            "class_count": detector.model_class_count,
            "names": model.names,
            "class_order_codes": ordered_class_codes(model.names),
            "parameter_count": (
                sum(parameter.numel() for parameter in model.model.parameters())
                if detector.backend == "pytorch"
                else None
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch_version,
            "torch_cuda_build": getattr(torch, "version", None).cuda
            if "torch" in locals()
            else None,
            "cuda_available_to_torch": cuda_available,
            "torch_visible_gpus": gpu_names,
            "inference_device": model_device,
            "package_versions": {
                package: installed_version(package)
                for package in (
                    "ultralytics",
                    "torchvision",
                    "onnxruntime",
                    "opencv-python",
                    "numpy",
                    "pillow",
                    "streamlit",
                    "pandas",
                    "pytest",
                )
            },
        },
        "inference_settings": {
            "image_size": args.imgsz,
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "batch_size": 1,
            "warmup_runs": args.warmup_runs,
            "timed_runs": args.runs,
        },
        "validation_settings": {
            "split": args.split,
            "confidence_threshold": args.val_conf,
            "iou_threshold": args.val_iou,
            "batch_size": 1,
        },
        "benchmark_inputs": {
            "sample_directory": str(args.samples_dir.expanduser().resolve()),
            "sample_count": len(sample_paths),
            "samples": [
                {
                    "path": str(path.resolve()),
                    "dimensions": [int(image.shape[1]), int(image.shape[0])],
                }
                for path, image in zip(sample_paths, images)
            ],
        },
    }

    print(
        f"Checkpoint: {checkpoint}\n"
        f"SHA-256: {output['checkpoint']['sha256']}\n"
        f"Backend/device: {detector.backend}/{model_device}\n"
        f"Classes: {model.names}\n"
        f"Benchmark: {len(sample_paths)} sample images, "
        f"{args.warmup_runs} warm-ups, {args.runs} timed predictions"
    )
    output["latency"] = run_latency_benchmark(
        detector,
        images,
        args.warmup_runs,
        args.runs,
        args.imgsz,
        args.conf,
        args.iou,
    )
    print("Inference latency (ms):", json.dumps(output["latency"], indent=2))

    if args.data is None:
        output["accuracy"] = {
            "status": "pending",
            "reason": "No dataset YAML was supplied; no accuracy metric was calculated.",
        }
    else:
        try:
            output["accuracy"] = run_validation(
                detector,
                args.data.expanduser(),
                args.split,
                args.imgsz,
                args.val_conf,
                args.val_iou,
                output_path.parent,
            )
            print("Accuracy:", json.dumps(output["accuracy"], indent=2))
        except (FileNotFoundError, ValueError, KeyError, OSError, yaml.YAMLError) as exc:
            output["accuracy"] = {
                "status": "unavailable",
                "reason": str(exc),
                "dataset": str(args.data.expanduser().resolve()),
                "split": args.split,
            }
            print(f"Accuracy validation unavailable: {exc}")

    if args.video is None:
        output["video"] = {
            "status": "not_run",
            "reason": "No representative video file was supplied.",
        }
    else:
        video_path = args.video.expanduser().resolve()
        if not video_path.is_file():
            output["video"] = {
                "status": "unavailable",
                "reason": f"Video file not found: {video_path}",
            }
        else:
            started = time.perf_counter()
            summary = analyse_video(
                detector,
                video_path,
                frame_stride=args.frame_stride,
                conf=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
            )
            elapsed_s = time.perf_counter() - started
            output["video"] = {
                "status": "completed",
                "path": str(video_path),
                "frames_total": summary.frames_total,
                "frames_processed": summary.frames_processed,
                "frame_stride": args.frame_stride,
                "source_fps": summary.fps,
                "total_elapsed_seconds": elapsed_s,
                "processed_frames_per_second": (
                    summary.frames_processed / elapsed_s if elapsed_s else 0.0
                ),
                "pipeline": (
                    "Includes OpenCV decode, detector inference, tracking and annotation; "
                    "excludes output encoding and Streamlit UI."
                ),
            }
            print("Video benchmark:", json.dumps(output["video"], indent=2))

    output["output_json"] = str(output_path)
    output_path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(f"Results JSON: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
