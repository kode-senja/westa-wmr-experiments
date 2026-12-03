"""E1c - train34 on the validation split, reported separately per capture session.

15 Apr 2025: items on black refuse bags on an indoor tiled floor (incl. multi-item scenes).
29 Apr 2025: single items on a dusty work surface.

Inference only. Symlinked views are built under results/ so that Ultralytics writes
its label cache there and nothing is added to the dataset folder.
"""
from __future__ import annotations

import json

import pandas as pd
import yaml
from ultralytics import YOLO

from common import BRAND_MODELS, DS_STRETCH, class_names, read_label_boxes, source_stem
from e1_validate_brand_models import OUT

SESSIONS = {"20250415": "black refuse bags, indoor floor", "20250429": "dusty work surface"}


def build_view(date):
    root = OUT / "sessions" / date
    for sub in ("images", "labels"):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            old.unlink()
    n_img = n_inst = 0
    for img in sorted((DS_STRETCH / "valid/images").iterdir()):
        if source_stem(img.name)[4:12] != date:
            continue
        lab = DS_STRETCH / "valid/labels" / (img.stem + ".txt")
        (root / "images" / img.name).symlink_to(img)
        (root / "labels" / lab.name).symlink_to(lab)
        n_img += 1
        n_inst += len(read_label_boxes(lab))
    names = class_names(DS_STRETCH)
    cfg = {"path": str(root), "train": "images", "val": "images", "nc": len(names), "names": names}
    (root / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return root / "data.yaml", n_img, n_inst


def main():
    model = YOLO(str(BRAND_MODELS["train34_yolo11n_det"]))
    names = class_names(DS_STRETCH)
    rows = []
    for date, desc in SESSIONS.items():
        data_yaml, n_img, n_inst = build_view(date)
        m = model.val(data=str(data_yaml), split="val", imgsz=640, batch=16, device="cpu",
                      project=str(OUT / "ultralytics_runs"), name=f"train34_session_{date}",
                      exist_ok=True, plots=True, verbose=False)
        b = m.box
        pd.DataFrame({"class": [names[int(c)] for c in b.ap_class_index], "precision": b.p, "recall": b.r,
                      "mAP50": b.ap50, "mAP50_95": b.ap}).to_csv(
            OUT / f"per_session_per_class__{date}.csv", index=False, float_format="%.4f")
        row = {"session": date, "condition": desc, "images": n_img, "instances": n_inst,
               "classes_present": len(b.ap_class_index), "precision": float(b.mp), "recall": float(b.mr),
               "mAP50": float(b.map50), "mAP50_95": float(b.map)}
        rows.append(row)
        print(json.dumps(row))
    pd.DataFrame(rows).to_csv(OUT / "per_session_summary.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
