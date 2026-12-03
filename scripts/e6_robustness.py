"""E6 - Robustness of the brand-and-capacity model (train34) to degraded photographs.

Substitute for new field photographs (not available): the 195 validation images are
degraded synthetically and re-evaluated. Inference only. Degraded copies are written
under results/; labels are symlinked; the dataset folder is not modified.

Conditions: original; darker (x0.5, x0.3); Gaussian blur (kernel 7, 15); JPEG quality
20 and 10; low resolution (down to 320 px and back); occlusion (a grey rectangle
covering 30 % of each object's box at a random position, fixed seed).
"""
from __future__ import annotations

import json
import random

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from common import BRAND_MODELS, DS_STRETCH, RESULTS, class_names, read_label_boxes

OUT = RESULTS / "e6_robustness"
SEED = 0


def darken(img, f):
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def lowres(img, side):
    h, w = img.shape[:2]
    small = cv2.resize(img, (side, int(side * h / w)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def occlude(img, boxes, frac, rng):
    out = img.copy()
    h, w = img.shape[:2]
    for _, x1, y1, x2, y2 in boxes:
        bw, bh = (x2 - x1) * w, (y2 - y1) * h
        ow, oh = bw * frac ** 0.5, bh * frac ** 0.5
        ox = x1 * w + rng.random() * max(0.0, bw - ow)
        oy = y1 * h + rng.random() * max(0.0, bh - oh)
        cv2.rectangle(out, (int(ox), int(oy)), (int(ox + ow), int(oy + oh)), (128, 128, 128), -1)
    return out


CONDITIONS = {
    "original": None,
    "dark_x0.5": lambda im, b, r: darken(im, 0.5),
    "dark_x0.3": lambda im, b, r: darken(im, 0.3),
    "blur_k7": lambda im, b, r: cv2.GaussianBlur(im, (7, 7), 0),
    "blur_k15": lambda im, b, r: cv2.GaussianBlur(im, (15, 15), 0),
    "jpeg_q20": lambda im, b, r: jpeg(im, 20),
    "jpeg_q10": lambda im, b, r: jpeg(im, 10),
    "lowres_320": lambda im, b, r: lowres(im, 320),
    "occlusion_30pct": lambda im, b, r: occlude(im, b, 0.30, r),
}


def build(cond, fn):
    root = OUT / cond
    for sub in ("images", "labels"):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            old.unlink()
    rng = random.Random(SEED)
    for img_path in sorted((DS_STRETCH / "valid/images").iterdir()):
        lab = DS_STRETCH / "valid/labels" / (img_path.stem + ".txt")
        (root / "labels" / lab.name).symlink_to(lab)
        if fn is None:
            (root / "images" / img_path.name).symlink_to(img_path)
            continue
        img = cv2.imread(str(img_path))
        out = fn(img, read_label_boxes(lab), rng)
        cv2.imwrite(str(root / "images" / (img_path.stem + ".png")), out)  # lossless, no extra JPEG artefacts
    names = class_names(DS_STRETCH)
    cfg = {"path": str(root), "train": "images", "val": "images", "nc": len(names), "names": names}
    (root / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return root / "data.yaml"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(BRAND_MODELS["train34_yolo11n_det"]))
    rows = []
    for cond, fn in CONDITIONS.items():
        data_yaml = build(cond, fn)
        m = model.val(data=str(data_yaml), split="val", imgsz=640, batch=16, device="cpu",
                      project=str(OUT / "ultralytics_runs"), name=cond, exist_ok=True, plots=True, verbose=False)
        b = m.box
        row = {"condition": cond, "precision": float(b.mp), "recall": float(b.mr),
               "mAP50": float(b.map50), "mAP50_95": float(b.map)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    base = df.loc[df.condition == "original"].iloc[0]
    for c in ("precision", "recall", "mAP50", "mAP50_95"):
        df[f"delta_{c}_pts"] = 100 * (df[c] - base[c])
    df.to_csv(OUT / "robustness_summary.csv", index=False, float_format="%.4f")

    # one example image per condition, side by side
    sample = sorted((DS_STRETCH / "valid/images").iterdir())[0].stem
    tiles = []
    for cond in CONDITIONS:
        p = next((OUT / cond / "images").glob(sample + ".*"))
        im = cv2.resize(cv2.imread(str(p)), (256, 256))
        cv2.putText(im, cond, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(im)
    cv2.imwrite(str(OUT / "examples.jpg"), np.hstack(tiles))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
