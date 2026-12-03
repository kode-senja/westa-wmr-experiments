"""Shared paths and helpers for the WESTA revision inference experiments.

No training happens anywhere in this project: every script only runs inference
with existing weights on existing data. Input folders are read-only.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Local inputs that are not part of the repository (datasets, model weights, raw photos).
# Override with WESTA_DATA_DIR; see README.md for the expected layout.
DOWNLOADS = Path(os.environ.get("WESTA_DATA_DIR", Path.home() / "Downloads"))
DATASETS = DOWNLOADS / "yolo datasets"
DS_STRETCH = DATASETS / "Stretch Augmented No Test"  # Roboflow sampah-jbpjr v8
DS_CROP = DATASETS / "Cropped Augmented No Test"  # Roboflow sampah-jbpjr v9
RAW_PHOTOS = DATASETS / "data-collection-1"

MODELS_RESULTS = DOWNLOADS / "yolo models results"
DO_BCKP = DOWNLOADS / "DO BCKP"
PRETRAINED_DIR = DO_BCKP / "westa-dashboard-main/python-dummy/train9/weights"

BRAND_MODELS = {
    "train34_yolo11n_det": MODELS_RESULTS / "train34/weights/best.pt",
    "train36_yolo11m_det": MODELS_RESULTS / "train36/weights/best.pt",
    "train2_yolo11n_seg": DO_BCKP / "backend/train2/weights/best.pt",
    "train4_yolo12n_seg": DO_BCKP / "backend/train4/weights/best.pt",
}
PRETRAINED_MODELS = {
    "yolov8n_oiv7": PRETRAINED_DIR / "yolov8n-oiv7.pt",
    "yolo11n_obj365": PRETRAINED_DIR / "yolo11n_object365.pt",
}

# WESTA backend source; only needed by E3, which times the real backend pipeline.
WESTA_APP = Path(os.environ.get("WESTA_APP_DIR", Path.home() / "Documents/Git/westa-app"))

# Class-mapping tables and carbon tables, copied unmodified from westa-app/backend/jsons.
WESTA_TABLES = ROOT / "data" / "westa_tables"
MAPPING_JSONS = {
    "yolov8n_oiv7": WESTA_TABLES / "yolov8n-oiv7.json",
    "yolo11n_obj365": WESTA_TABLES / "yolo11n_object365.json",
}
AVG_WEIGHTS_JSON = WESTA_TABLES / "average_weights_objects_g.json"
EMISSION_FACTORS_JSON = WESTA_TABLES / "ghg_emission_factors_kg.json"


def class_names(dataset_dir: Path) -> list[str]:
    """Read class names from a Roboflow data.yaml without modifying it."""
    data = yaml.safe_load((dataset_dir / "data.yaml").read_text())
    return list(data["names"])


def write_data_yaml(dataset_dir: Path, out_path: Path) -> Path:
    """Write a copy of data.yaml with absolute paths (originals use ../ paths)."""
    data = {
        "path": str(dataset_dir),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(class_names(dataset_dir)),
        "names": class_names(dataset_dir),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return out_path


def source_stem(image_name: str) -> str:
    """Original phone filename from a Roboflow export name."""
    return re.sub(r"_(jpg|jpeg|png)\.rf\..*$", "", Path(image_name).name, flags=re.I)


def read_label_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Return (cls, x1, y1, x2, y2) in normalised coords; polygons -> bounding box."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        cls = int(parts[0])
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            xc, yc, w, h = vals
            boxes.append((cls, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
        else:
            xs, ys = vals[0::2], vals[1::2]
            boxes.append((cls, min(xs), min(ys), max(xs), max(ys)))
    return boxes
