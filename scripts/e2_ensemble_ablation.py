"""E2 - Ablation: YOLOv8n-OIv7 alone vs YOLO11n-Obj365 alone vs the WESTA ensemble
(and the brand model, alone and combined), on the 195-image validation split.

Answers R1-3 / R2-3. Inference only.

Two evaluation levels
1. object-level ("was the item found?"): class-agnostic. Every detection the app
   would keep counts (the app discards only category "Tidak Dikategorikan").
2. type-level: bottle / cup / can / carton / pouch_wrapper / other. Brand labels
   in the ground truth are mapped to these types with BRAND_TYPE (checked against
   image crops, see results/e2_ensemble/class_sheet*.jpg).

The ensemble reproduces backend/app/services/ai_inference.py of westa-app:
per-model confidence 0.5, class-id -> EPA category via the project mapping JSONs,
merge both models, greedy NMS per category with IoU 0.5. For AP the same fusion
is applied to low-confidence (0.001) predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from common import (
    BRAND_MODELS,
    DS_STRETCH,
    MAPPING_JSONS,
    PRETRAINED_MODELS,
    RESULTS,
    class_names,
    read_label_boxes,
)

OUT = RESULTS / "e2_ensemble"
TYPES = ["bottle", "cup", "can", "carton", "pouch_wrapper", "other"]
APP_CONF = 0.5
APP_NMS_IOU = 0.5
IOUV = np.linspace(0.5, 0.95, 10)

# Ground truth: brand class -> object type (verified on crops).
BRAND_TYPE = {
    "Aqua Gelas": "cup", "Cup Plastik": "cup", "Pelangi Gelas": "cup",
    "Kaleng Carnation 450g": "can", "Kaleng Milo 220": "can", "Kaleng Nescafe 220": "can",
    "Kardus Olive": "carton",
    "Bungkus Es Krim Campina": "pouch_wrapper", "Sosoft Full": "pouch_wrapper",
    "Sarung Tangan Plastik": "other", "Unknown": "other",  # 'Unknown' = plastic plate
}  # every other brand class is a bottle

# Pretrained class -> object type (only classes with an unambiguous type).
PRETRAINED_TYPE = {
    "yolov8n_oiv7": {"Bottle": "bottle", "Jug": "bottle", "Coffee cup": "cup", "Measuring cup": "cup",
                     "Tin can": "can", "Box": "carton", "Plastic bag": "pouch_wrapper",
                     "Snack": "pouch_wrapper", "Glove": "other", "Plate": "other"},
    "yolo11n_obj365": {"Bottle": "bottle", "Jug": "bottle", "Flask": "bottle", "Cup": "cup",
                       "Canned": "can", "Storage box": "carton", "Gloves": "other", "Plate": "other"},
}


def load_category_maps():
    maps = {}
    for key, path in MAPPING_JSONS.items():
        data = json.loads(Path(path).read_text())
        maps[key] = {int(item["id"]): cat for cat, items in data.items() for item in items}
    return maps


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    ix1, iy1 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    ix2, iy2 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.clip(area_a + area_b - inter, 1e-9, None)


def greedy_nms(dets, key, iou_thr):
    """Backend logic: sort by confidence, drop same-group boxes with IoU >= thr."""
    out = []
    for group in {d[key] for d in dets}:
        rest = sorted([d for d in dets if d[key] == group], key=lambda d: -d["conf"])
        while rest:
            best = rest.pop(0)
            out.append(best)
            rest = [d for d in rest if iou_matrix([best["box"]], [d["box"]])[0, 0] < iou_thr]
    return out


def predict(model, img, conf):
    r = model.predict(str(img), conf=conf, imgsz=640, device="cpu", verbose=False)[0]
    names = r.names
    return [
        {"cls_name": names[int(c)], "cls_id": int(c), "conf": float(s), "box": b.tolist()}
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
    ]


def match(pred_boxes, pred_cls, gt_boxes, gt_cls):
    """Ultralytics-style matching -> (n_pred, 10) boolean TP matrix."""
    correct = np.zeros((len(pred_boxes), len(IOUV)), bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return correct
    iou = iou_matrix(gt_boxes, pred_boxes) * (np.asarray(gt_cls)[:, None] == np.asarray(pred_cls)[None, :])
    for i, thr in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def evaluate(records, level):
    """records: list of (pred list, gt list); each item has 'box','conf','label'."""
    tps, confs, pcls, tcls = [], [], [], []
    tp50_op, npred_op, ngt = 0, 0, 0
    for preds, gts in records:
        gtb = [g["box"] for g in gts]
        gtc = [g["label"] for g in gts]
        c = match([p["box"] for p in preds], [p["label"] for p in preds], gtb, gtc)
        tps.append(c)
        confs += [p["conf"] for p in preds]
        pcls += [p["label"] for p in preds]
        tcls += gtc
        ngt += len(gts)
        op = [i for i, p in enumerate(preds) if p["conf"] >= APP_CONF]
        npred_op += len(op)
        # operating-point TP must be recomputed on the thresholded set
        c_op = match([preds[i]["box"] for i in op], [preds[i]["label"] for i in op], gtb, gtc)
        tp50_op += int(c_op[:, 0].sum())
    tp = np.concatenate(tps, 0) if tps else np.zeros((0, 10), bool)
    labels = sorted(set(tcls))
    idx = {lab: k for k, lab in enumerate(labels)}
    keep = [i for i, lab in enumerate(pcls) if lab in idx]
    res = ap_per_class(tp[keep], np.array(confs)[keep], np.array([idx[pcls[i]] for i in keep]),
                       np.array([idx[t] for t in tcls]))
    ap = res[5]
    p_op = tp50_op / npred_op if npred_op else 0.0
    r_op = tp50_op / ngt if ngt else 0.0
    return {
        "level": level,
        "P_at_conf0.5": p_op,
        "R_at_conf0.5": r_op,
        "F1_at_conf0.5": 2 * p_op * r_op / (p_op + r_op) if p_op + r_op else 0.0,
        "mAP50": float(ap[:, 0].mean()),
        "mAP50_95": float(ap.mean()),
        "n_gt": ngt,
        "n_pred_at_conf0.5": npred_op,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = class_names(DS_STRETCH)
    cat_maps = load_category_maps()
    models = {k: YOLO(str(p)) for k, p in PRETRAINED_MODELS.items()}
    brand = YOLO(str(BRAND_MODELS["train34_yolo11n_det"]))

    configs = ["yolov8n_oiv7", "yolo11n_obj365", "ensemble_v8_v11", "brand_train34", "brand_plus_ensemble"]
    recs = {(c, lvl): [] for c in configs for lvl in ("object", "type")}
    per_image_rows = []

    images = sorted((DS_STRETCH / "valid/images").iterdir())
    for n, img in enumerate(images, 1):
        lp = DS_STRETCH / "valid/labels" / (img.stem + ".txt")
        w = h = 640.0
        gts = [{"box": [x1 * w, y1 * h, x2 * w, y2 * h], "type": BRAND_TYPE.get(names[c], "bottle")}
               for c, x1, y1, x2, y2 in read_label_boxes(lp)]

        dets = {}
        for key, m in models.items():
            raw = predict(m, img, conf=0.001)
            for d in raw:
                d["category"] = cat_maps[key].get(d["cls_id"], "Uncategorized")
                d["type"] = PRETRAINED_TYPE[key].get(d["cls_name"])
                d["src"] = key
            dets[key] = raw
        b_raw = predict(brand, img, conf=0.001)
        for d in b_raw:
            d["type"] = BRAND_TYPE.get(d["cls_name"], "bottle")
            d["category"] = "brand"

        def app_keep(ds):  # backend keeps everything except "Tidak Dikategorikan"
            return [d for d in ds if d["category"] != "Tidak Dikategorikan"]

        single = {k: app_keep(greedy_nms(v, "category", APP_NMS_IOU)) for k, v in dets.items()}
        ensemble = app_keep(greedy_nms(dets["yolov8n_oiv7"] + dets["yolo11n_obj365"], "category", APP_NMS_IOU))
        preds = {
            "yolov8n_oiv7": single["yolov8n_oiv7"],
            "yolo11n_obj365": single["yolo11n_obj365"],
            "ensemble_v8_v11": ensemble,
            "brand_train34": b_raw,
        }
        # brand + ensemble: union, duplicates removed per object type (agnostic for unmapped)
        union = [dict(d, grp=d["type"] or "untyped") for d in b_raw + ensemble]
        preds["brand_plus_ensemble"] = greedy_nms(union, "grp", APP_NMS_IOU)

        for cfg, ps in preds.items():
            recs[(cfg, "object")].append(([{"box": p["box"], "conf": p["conf"], "label": "object"} for p in ps],
                                          [{"box": g["box"], "label": "object"} for g in gts]))
            typed = [p for p in ps if p.get("type")]
            recs[(cfg, "type")].append(([{"box": p["box"], "conf": p["conf"], "label": p["type"]} for p in typed],
                                        [{"box": g["box"], "label": g["type"]} for g in gts]))
            # per-image found objects at the app operating point (object level, IoU 0.5)
            op = [p for p in ps if p["conf"] >= APP_CONF]
            c = match([p["box"] for p in op], ["o"] * len(op), [g["box"] for g in gts], ["o"] * len(gts))
            per_image_rows.append({"image": img.name, "config": cfg, "gt": len(gts),
                                   "found": int(c[:, 0].sum()), "pred": len(op)})
        if n % 25 == 0:
            print(f"{n}/{len(images)} images", flush=True)

    rows = []
    for cfg in configs:
        for lvl in ("object", "type"):
            r = evaluate(recs[(cfg, lvl)], lvl)
            r["config"] = cfg
            rows.append(r)
    df = pd.DataFrame(rows)[["config", "level", "P_at_conf0.5", "R_at_conf0.5", "F1_at_conf0.5",
                             "mAP50", "mAP50_95", "n_gt", "n_pred_at_conf0.5"]]
    df.to_csv(OUT / "ablation_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_image_rows).to_csv(OUT / "ablation_per_image.csv", index=False)
    pd.Series({**{k: v for k, v in BRAND_TYPE.items()}, "<all other brand classes>": "bottle"}).to_csv(
        OUT / "brand_to_type_mapping.csv", header=["type"])
    print(df.to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
