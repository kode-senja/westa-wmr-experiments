"""E1 - Re-validate the brand models on the 195-image validation split.

Answers R1-4 / R2-5 (Table 1): per-class precision, recall, mAP@50, mAP@50:95,
number of images and instances per class. Also identifies which Roboflow export
(Stretch v8 or Crop v9) reproduces the training log of train34 (P=0.821, R=0.858).

Inference only: model.val() runs the network forward on validation images.
"""
from __future__ import annotations

import collections
import json

import pandas as pd
from ultralytics import YOLO

from common import (
    BRAND_MODELS,
    DS_CROP,
    DS_STRETCH,
    RESULTS,
    class_names,
    read_label_boxes,
    write_data_yaml,
)

OUT = RESULTS / "e1_table1"
DEVICE = "cpu"  # deterministic and comparable with the CPU-only server


def label_counts(dataset_dir):
    inst = collections.Counter()
    imgs = collections.Counter()
    for lp in sorted((dataset_dir / "valid/labels").glob("*.txt")):
        classes = [b[0] for b in read_label_boxes(lp)]
        inst.update(classes)
        imgs.update(set(classes))
    return inst, imgs


def run(model_key, dataset_key, dataset_dir):
    yaml_path = write_data_yaml(dataset_dir, OUT / f"data_{dataset_key}.yaml")
    model = YOLO(str(BRAND_MODELS[model_key]))
    metrics = model.val(
        data=str(yaml_path),
        split="val",
        imgsz=640,
        batch=16,
        device=DEVICE,
        project=str(OUT / "ultralytics_runs"),
        name=f"{model_key}__{dataset_key}",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    box = metrics.box
    names = class_names(dataset_dir)
    inst, imgs = label_counts(dataset_dir)
    rows = []
    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        rows.append(
            {
                "class": names[c],
                "images": imgs.get(c, 0),
                "instances": inst.get(c, 0),
                "precision": box.p[i],
                "recall": box.r[i],
                "mAP50": box.ap50[i],
                "mAP50_95": box.ap[i],
            }
        )
    per_class = pd.DataFrame(rows).sort_values("class")
    per_class.to_csv(OUT / f"per_class__{model_key}__{dataset_key}.csv", index=False, float_format="%.4f")
    summary = {
        "model": model_key,
        "dataset": dataset_key,
        "images": int(sum(1 for _ in (dataset_dir / "valid/images").iterdir())),
        "instances": int(sum(inst.values())),
        "classes_evaluated": int(len(per_class)),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "inference_ms_per_image": float(metrics.speed["inference"]),
    }
    print(json.dumps(summary))
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    # train34 on both exports: find which one reproduces the training log.
    for ds_key, ds_dir in (("stretch_v8", DS_STRETCH), ("crop_v9", DS_CROP)):
        summaries.append(run("train34_yolo11n_det", ds_key, ds_dir))
    pd.DataFrame(summaries).to_csv(OUT / "summary_train34_both_exports.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
