"""Generate source-coordinate prediction JSON for one YOLO dataset split."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, cast

import orjson
import torch

from tinydet.models.ultralytics import register_ultralytics_modules
from tinydet.utils.dataset import dataset_images


def predict_split(
    checkpoint: str | Path,
    data: str | Path,
    split: str,
    output: str | Path,
    *,
    imgsz: int = 1280,
    conf: float = 0.001,
    batch_size: int = 16,
    limit: int = 0,
    device: str | None = None,
    cpu_threads: int = 0,
) -> dict:
    register_ultralytics_modules()
    if imgsz <= 0 or batch_size <= 0 or not 0.0 <= conf <= 1.0 or limit < 0:
        raise ValueError("invalid inference parameters")
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    images = sorted(dataset_images(Path(data), split), key=lambda path: path.name)
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError(f"No images found for split {split!r}")
    if cpu_threads:
        torch.set_num_threads(cpu_threads)
    from ultralytics import YOLO

    use_half = (
        (device != "cpu" and torch.cuda.is_available())
        if device is None
        else (str(device) != "cpu" and torch.cuda.is_available())
    )
    model = YOLO(str(checkpoint))
    # Pass a list file, not a Python list: Ultralytics feeds a list source to the
    # model as ONE batch, so `batch_size` is silently ignored and a 800-image
    # split would run in a single forward pass (CUDA OOM on a 22 GB card).
    with tempfile.TemporaryDirectory(prefix="tinydet-predict-") as temporary:
        source_list = Path(temporary) / "images.txt"
        source_list.write_text("\n".join(str(path) for path in images) + "\n")
        results = model.predict(
            source=str(source_list),
            stream=True,
            imgsz=imgsz,
            batch=batch_size,
            conf=conf,
            max_det=200,
            device=device,
            quantize="fp16" if use_half else None,
            verbose=False,
        )
        rows = []
        for result in cast(Any, results):
            boxes = result.boxes
            rows.append({
                "path": str(Path(result.path).resolve()),
                "boxes": boxes.xyxy.cpu().tolist() if boxes is not None else [],
                "scores": boxes.conf.cpu().tolist() if boxes is not None else [],
                "classes": [int(value) for value in boxes.cls.cpu().tolist()] if boxes is not None else [],
            })
    if len(rows) != len(images):
        raise RuntimeError(f"Predicted {len(rows)} images, expected {len(images)}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    inference = {
        "checkpoint": str(checkpoint),
        "data": str(Path(data).resolve()),
        "split": split,
        "images": len(rows),
        "imgsz": imgsz,
        "batch_size": batch_size,
        "confidence_threshold": conf,
        "max_det": 200,
        "device": device,
        "limit": limit,
    }
    output.write_bytes(
        orjson.dumps(
            {"images": rows, "inference": inference},
            option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY,
        ) + b"\n"
    )
    return {**inference, "predictions": str(output.resolve())}
