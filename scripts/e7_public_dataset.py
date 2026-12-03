"""E7 - External test on published public litter datasets (TACO, PlastOPol).

Requested by the supervisor: the Roboflow sampah-jbpjr images come from the same capture
sessions as the training data, so they cannot show how the models behave on unseen photos.
Here every model only runs inference on public datasets that were never used for training.

Datasets (both CC BY 4.0, downloaded from Zenodo):
- TACO (Proenca & Simoes 2020, arXiv:2003.06975; Zenodo 10.5281/zenodo.3587843): 1,500 photos of
  litter in the wild, 4,784 boxes in 60 categories.
- PlastOPol (Cordova et al. 2022, Sensors 22(2):548; Zenodo 10.5281/zenodo.5829156): 2,418
  photos of litter in the wild, 5,300 boxes, one class ("Trash").

The WESTA brand classes (Indonesian brands) do not exist in these datasets, so evaluation is
done at levels both sides share:
- type: bottle / cup / can / carton / pouch_wrapper. TACO categories -> type with
  data/public_mapping/taco_to_type.csv; brand classes and pretrained classes -> type exactly as E2.
- object_packaging: class-agnostic, only TACO objects that have a WESTA type.
- object_all_litter: class-agnostic, every annotated litter object (TACO and PlastOPol).
TACO objects without a WESTA type are ignore regions at the first two levels: a prediction that
overlaps one (IoU >= 0.5, better than any target box) is neither a TP nor an FP.

Model configurations and the backend ensemble logic are the same as E2 (imported from it).
Inference only, CPU, imgsz 640. Inputs are read-only. Raw predictions are cached under
$WESTA_DATA_DIR/public datasets/_cache so re-runs only re-score.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

from common import (
    BRAND_MODELS,
    DOWNLOADS,
    DS_STRETCH,
    PRETRAINED_MODELS,
    RESULTS,
    ROOT,
    class_names,
    read_label_boxes,
)
from e2_ensemble_ablation import (
    APP_CONF,
    APP_NMS_IOU,
    BRAND_TYPE,
    PRETRAINED_TYPE,
    evaluate,
    greedy_nms,
    iou_matrix,
    load_category_maps,
    match,
)

OUT = RESULTS / "e7_public"
PUBLIC = DOWNLOADS / "public datasets"
CACHE = PUBLIC / "_cache"
TACO_DIR = PUBLIC / "TACO"
PLASTOPOL_DIR = PUBLIC / "PlastOPol"
TACO_MAP = ROOT / "data" / "public_mapping" / "taco_to_type.csv"
OWN_VAL = "own validation split"

TYPES = ["bottle", "cup", "can", "carton", "pouch_wrapper"]
CONFIGS = ["yolov8n_oiv7", "yolo11n_obj365", "ensemble_v8_v11", "brand_train34", "brand_plus_ensemble"]
RAW_KEYS = ["yolov8n_oiv7", "yolo11n_obj365", "brand_train34"]

SOURCES = [
    {
        "dataset": "TACO",
        "full_name": "TACO: Trash Annotations in Context",
        "article": "Proença, P. F., & Simões, P. (2020). TACO: Trash Annotations in Context for Litter "
                   "Detection. arXiv:2003.06975.",
        "article_link": "https://arxiv.org/abs/2003.06975",
        "peer_reviewed_use": "Majchrowska, S., et al. (2022). Deep learning-based waste detection in natural "
                             "and urban environments. Waste Management, 138, 274-284. "
                             "https://doi.org/10.1016/j.wasman.2021.12.001",
        "data_doi": "10.5281/zenodo.3587843",
        "data_link": "https://zenodo.org/records/3587843",
        "version": "v1.0 (TACO.zip)",
        "license": "CC BY 4.0 (Zenodo record); code repository github.com/pedropro/TACO is MIT",
        "setting": "Litter in the wild (streets, parks, beaches, indoors), smartphone photos",
        "labels_used": "60 categories mapped to 5 WESTA object types (see 'class mapping'); all boxes for the "
                       "litter level",
    },
    {
        "dataset": "PlastOPol",
        "full_name": "PlastOPol: A Dataset for Litter Detection",
        "article": "Córdova, M., Pinto, A., Hellevik, C. C., Alaliyat, S. A.-A., Hameed, I. A., Pedrini, H., "
                   "& Torres, R. da S. (2022). Litter Detection with Deep Learning: A Comparative Study. "
                   "Sensors, 22(2), 548.",
        "article_link": "https://doi.org/10.3390/s22020548",
        "peer_reviewed_use": "Same article (Sensors, peer-reviewed)",
        "data_doi": "10.5281/zenodo.5829156",
        "data_link": "https://zenodo.org/records/5829156",
        "version": "1.0 (PlastOpol_oneclass.zip)",
        "license": "CC BY 4.0",
        "setting": "Litter in the wild (natural and urban scenes), single class 'Trash'",
        "labels_used": "One class ('Trash'), used only for the class-agnostic litter level; all 2,418 images "
                       "(full_plastopol.json), since none were used for training",
    },
]


# ----------------------------------------------------------------------------- data loading

def taco_mapping() -> dict[int, str]:
    df = pd.read_csv(TACO_MAP)
    return dict(zip(df["taco_id"].astype(int), df["westa_type"]))


def find_one(root: Path, pattern: str) -> Path:
    hits = sorted(p for p in root.rglob(pattern) if "__MACOSX" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return hits[0]


def load_coco(ann_path: Path, image_root: Path, type_of=None) -> list[dict]:
    """COCO json -> list of {path, w, h, gts, ignores, litter}. Boxes are xyxy pixels."""
    data = json.loads(ann_path.read_text())
    by_img: dict[int, list] = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    items = []
    for im in sorted(data["images"], key=lambda r: r["id"]):
        gts, ignores, litter = [], [], []
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            box = [x, y, x + w, y + h]
            litter.append(box)
            t = type_of(a["category_id"]) if type_of else None
            (gts.append({"box": box, "type": t}) if t and t != "ignore" else ignores.append(box))
        items.append({"path": image_root / im["file_name"], "name": im["file_name"],
                      "w": im["width"], "h": im["height"], "gts": gts, "ignores": ignores, "litter": litter})
    return items


def load_taco() -> list[dict]:
    ann = find_one(TACO_DIR, "annotations.json")
    tmap = taco_mapping()
    return load_coco(ann, ann.parent, type_of=lambda c: tmap[int(c)])


def load_own_val() -> list[dict]:
    """The 195-image validation split of sampah-jbpjr v8, as an in-domain reference (not external)."""
    names = class_names(DS_STRETCH)
    items = []
    for img in sorted((DS_STRETCH / "valid/images").iterdir()):
        gts, ignores, litter = [], [], []
        for c, x1, y1, x2, y2 in read_label_boxes(DS_STRETCH / "valid/labels" / (img.stem + ".txt")):
            box = [x1 * 640, y1 * 640, x2 * 640, y2 * 640]
            litter.append(box)
            t = BRAND_TYPE.get(names[c], "bottle")
            (gts.append({"box": box, "type": t}) if t in TYPES else ignores.append(box))
        items.append({"path": img, "name": img.name, "w": 640, "h": 640, "gts": gts, "ignores": ignores,
                      "litter": litter})
    return items


def load_plastopol() -> list[dict]:
    """All 2,418 images (annotations/full_plastopol.json); none were used for training, so the
    official train/test folds do not matter here."""
    ann = find_one(PLASTOPOL_DIR, "full_plastopol.json")
    return load_coco(ann, ann.parent.parent / "images")


def read_image(item: dict) -> tuple[np.ndarray, str]:
    """Load as BGR. Annotations follow the EXIF-rotated image (as in TACO's own loader);
    fall back to the raw pixels if only those match the annotated width/height."""
    with Image.open(item["path"]) as im:
        orient = im.getexif().get(0x0112, 1)
        raw = im.convert("RGB")
        rot = ImageOps.exif_transpose(im).convert("RGB")
    size = (item["w"], item["h"])
    if rot.size == size:
        img, how = rot, f"exif orientation {orient}"
    elif raw.size == size:
        img, how = raw, "raw(exif ignored)"
    else:
        img, how = rot, f"size mismatch {rot.size} vs {size}"
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), how


# ----------------------------------------------------------------------------- inference

def predict_array(model, arr, conf=0.001) -> np.ndarray:
    r = model.predict(arr, conf=conf, imgsz=640, device="cpu", verbose=False)[0]
    b = r.boxes
    return np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]]
                     ).astype(np.float32)


def raw_predictions(name: str, items: list[dict]) -> tuple[dict, list[str]]:
    """Run the three models once per image (conf 0.001) and cache the boxes."""
    cache = CACHE / f"e7_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        log = json.loads(str(z["__log__"]))
        return {k: z[k] for k in z.files if k != "__log__"}, log
    models = {k: YOLO(str(PRETRAINED_MODELS[k])) for k in ("yolov8n_oiv7", "yolo11n_obj365")}
    models["brand_train34"] = YOLO(str(BRAND_MODELS["train34_yolo11n_det"]))
    out, log = {}, []
    for n, it in enumerate(items, 1):
        arr, how = read_image(it)
        log.append(how)
        for key, m in models.items():
            out[f"{n - 1}|{key}"] = predict_array(m, arr)
        if n % 100 == 0:
            print(f"  {name}: {n}/{len(items)} images", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, __log__=np.array(json.dumps(log)), **out)
    return out, log


def to_dets(arr: np.ndarray, key: str, names: dict, cat_maps: dict) -> list[dict]:
    dets = []
    for x1, y1, x2, y2, s, c in arr:
        c = int(c)
        d = {"box": [float(x1), float(y1), float(x2), float(y2)], "conf": float(s), "cls_id": c,
             "cls_name": names[key][c]}
        if key == "brand_train34":
            d["type"], d["category"] = BRAND_TYPE.get(d["cls_name"], "bottle"), "brand"
        else:
            d["type"] = PRETRAINED_TYPE[key].get(d["cls_name"])
            d["category"] = cat_maps[key].get(c, "Uncategorized")
        dets.append(d)
    return dets


def fuse(dets: dict) -> dict:
    """Same per-configuration logic as E2 (backend ensemble, brand + ensemble union)."""
    def app_keep(ds):
        return [d for d in ds if d["category"] != "Tidak Dikategorikan"]

    single = {k: app_keep(greedy_nms(dets[k], "category", APP_NMS_IOU)) for k in ("yolov8n_oiv7", "yolo11n_obj365")}
    ensemble = app_keep(greedy_nms(dets["yolov8n_oiv7"] + dets["yolo11n_obj365"], "category", APP_NMS_IOU))
    union = [dict(d, grp=d["type"] or "untyped") for d in dets["brand_train34"] + ensemble]
    return {"yolov8n_oiv7": single["yolov8n_oiv7"], "yolo11n_obj365": single["yolo11n_obj365"],
            "ensemble_v8_v11": ensemble, "brand_train34": dets["brand_train34"],
            "brand_plus_ensemble": greedy_nms(union, "grp", APP_NMS_IOU)}


def drop_ignored(preds: list[dict], targets: list, ignores: list, thr: float = 0.5) -> list[dict]:
    """Remove predictions that sit on an ignore region (unmapped litter) rather than on a target."""
    if not preds or not ignores:
        return preds
    pb = [p["box"] for p in preds]
    ign = iou_matrix(pb, ignores).max(1)
    tgt = iou_matrix(pb, targets).max(1) if targets else np.zeros(len(preds))
    return [p for p, i, t in zip(preds, ign, tgt) if not (i >= thr and i > t)]


def found_at_op(preds, gt_boxes) -> tuple[int, int]:
    op = [p for p in preds if p["conf"] >= APP_CONF]
    c = match([p["box"] for p in op], ["o"] * len(op), gt_boxes, ["o"] * len(gt_boxes))
    return int(c[:, 0].sum()), len(op)


# ----------------------------------------------------------------------------- scoring

def score(name: str, items: list[dict], raw: dict, names: dict, cat_maps: dict, levels: list[str]):
    recs = {(c, lvl): [] for c in CONFIGS for lvl in levels}
    per_image = []
    for i, it in enumerate(items):
        dets = {k: to_dets(raw[f"{i}|{k}"], k, names, cat_maps) for k in RAW_KEYS}
        preds = fuse(dets)
        tgt_boxes = [g["box"] for g in it["gts"]]
        for cfg, ps in preds.items():
            # match() gives each target to the lowest-index candidate, so predictions must be in
            # descending confidence (as Ultralytics' NMS output is); greedy_nms returns set order.
            ps = sorted(ps, key=lambda p: (-p["conf"], p["box"]))
            row = {"dataset": name, "image": it["name"], "config": cfg}
            if "type" in levels:
                typed = drop_ignored([p for p in ps if p.get("type") in TYPES], tgt_boxes, it["ignores"])
                recs[(cfg, "type")].append((
                    [{"box": p["box"], "conf": p["conf"], "label": p["type"]} for p in typed],
                    [{"box": g["box"], "label": g["type"]} for g in it["gts"]]))
            if "object_packaging" in levels:
                kept = drop_ignored(ps, tgt_boxes, it["ignores"])
                recs[(cfg, "object_packaging")].append((
                    [{"box": p["box"], "conf": p["conf"], "label": "object"} for p in kept],
                    [{"box": b, "label": "object"} for b in tgt_boxes]))
                row["gt_packaging"] = len(tgt_boxes)
                row["found_packaging"], _ = found_at_op(kept, tgt_boxes)
            recs[(cfg, "object_all_litter")].append((
                [{"box": p["box"], "conf": p["conf"], "label": "object"} for p in ps],
                [{"box": b, "label": "object"} for b in it["litter"]]))
            row["gt_litter"] = len(it["litter"])
            row["found_litter"], row["pred_at_conf0.5"] = found_at_op(ps, it["litter"])
            per_image.append(row)

    summary, per_type = [], []
    for cfg in CONFIGS:
        for lvl in levels:
            r = evaluate(recs[(cfg, lvl)], lvl)
            summary.append({"dataset": name, "config": cfg, **r})
        if "type" in levels:
            for t in TYPES:
                sub = [([p for p in ps if p["label"] == t], [g for g in gs if g["label"] == t])
                       for ps, gs in recs[(cfg, "type")]]
                r = evaluate(sub, "type")
                per_type.append({"dataset": name, "config": cfg, "type": t, **r})
    return summary, per_type, per_image


# ----------------------------------------------------------------------------- outputs

def example_sheet(items, raw, names, cat_maps, path, n=6, seed=0):
    """Ground truth (green: WESTA type, grey: other litter) and brand-model boxes (red, conf >= 0.5)."""
    pool = [i for i, it in enumerate(items) if it["gts"]]
    pick = sorted(random.Random(seed).sample(pool, min(n, len(pool))))
    tiles = []
    for i in pick:
        arr, _ = read_image(items[i])
        s = 640 / max(arr.shape[:2])
        arr = cv2.resize(arr, None, fx=s, fy=s)
        for b in items[i]["ignores"]:
            cv2.rectangle(arr, *[tuple(int(v * s) for v in b[k:k + 2]) for k in (0, 2)], (160, 160, 160), 2)
        for g in items[i]["gts"]:
            p1, p2 = [tuple(int(v * s) for v in g["box"][k:k + 2]) for k in (0, 2)]
            cv2.rectangle(arr, p1, p2, (0, 200, 0), 3)
            cv2.putText(arr, g["type"], (p1[0], max(p1[1] - 5, 12)), 0, 0.5, (0, 200, 0), 2)
        for d in to_dets(raw[f"{i}|brand_train34"], "brand_train34", names, cat_maps):
            if d["conf"] < APP_CONF:
                continue
            p1, p2 = [tuple(int(v * s) for v in d["box"][k:k + 2]) for k in (0, 2)]
            cv2.rectangle(arr, p1, p2, (0, 0, 230), 2)
            cv2.putText(arr, f"{d['type']} {d['conf']:.2f}", (p1[0], min(p2[1] + 15, arr.shape[0] - 3)),
                        0, 0.5, (0, 0, 230), 2)
        tile = np.full((640, 640, 3), 255, np.uint8)
        tile[:arr.shape[0], :arr.shape[1]] = arr
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.full((640, 640, 3), 255, np.uint8))
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


CONFIG_LABELS = {
    "yolov8n_oiv7": "YOLOv8n-OIv7 (pretrained)",
    "yolo11n_obj365": "YOLO11n-Obj365 (pretrained)",
    "ensemble_v8_v11": "WESTA ensemble v8 + v11 (app as-is)",
    "brand_train34": "WESTA brand model train34 (YOLO11n)",
    "brand_plus_ensemble": "Brand model + ensemble",
}
LEVEL_LABELS = {
    "type": "Per object type (5 types)",
    "object_packaging": "Packaging found (class-agnostic, WESTA types only)",
    "object_all_litter": "Any litter found (class-agnostic, all annotations)",
}


def write_excel(summary, per_type, per_image, mapping, counts, path):
    def nice(df):
        df = df.copy()
        if "config" in df:
            df.insert(df.columns.get_loc("config") + 1, "model", df["config"].map(CONFIG_LABELS))
        if "level" in df:
            df["level"] = df["level"].map(LEVEL_LABELS).fillna(df["level"])
        for c in ("P_at_conf0.5", "R_at_conf0.5", "F1_at_conf0.5", "mAP50", "mAP50_95"):
            if c in df:
                df[c] = (df[c] * 100).round(1)
        return df.rename(columns={"P_at_conf0.5": "Precision % (conf 0.5)", "R_at_conf0.5": "Recall % (conf 0.5)",
                                  "F1_at_conf0.5": "F1 % (conf 0.5)", "mAP50": "mAP@50 %",
                                  "mAP50_95": "mAP@50:95 %", "n_gt": "objects (ground truth)",
                                  "n_pred_at_conf0.5": "predictions (conf 0.5)"})

    notes = pd.DataFrame({"item": [
        "Purpose", "Models", "No training", "Why not brand level", "Levels", "Ignore regions",
        "Operating point", "AP", "Image handling", "In-domain reference", "Script",
    ], "description": [
        "External test of the WESTA models on published public litter datasets that were never used for "
        "training or validation (avoids data leakage from the Roboflow sampah-jbpjr split).",
        "Same five configurations as E2: YOLOv8n-OIv7, YOLO11n-Obj365, WESTA ensemble (backend logic), "
        "brand model train34, brand model + ensemble.",
        "Inference only with the existing weights; nothing was trained or fine-tuned on these datasets.",
        "The 60 WESTA classes are Indonesian brands and sizes that do not appear in TACO or PlastOPol, so results "
        "are reported per object type and class-agnostically.",
        "; ".join(f"{k}: {v}" for k, v in LEVEL_LABELS.items()),
        "TACO objects without a WESTA type (cigarettes, caps, film, paper, ...) are ignore regions for the type "
        "and packaging levels: a prediction on them is neither correct nor wrong.",
        "Precision and recall use confidence 0.5 (the app threshold) and IoU 0.5.",
        "mAP from all predictions with confidence >= 0.001, Ultralytics ap_per_class, IoU 0.50-0.95.",
        "Full-resolution photos, EXIF orientation applied (as in TACO's loader), resized to 640 by Ultralytics; CPU.",
        f"'{OWN_VAL}' = the 195 validation photos of the authors' Roboflow dataset (sampah-jbpjr v8), scored with "
        "the same code and the same 5 types, for comparison only. It is not external data. Gloves and plates "
        "(type 'other') are ignore regions here, so the type-level value differs slightly from E2 (6 types).",
        "scripts/e7_public_dataset.py (westa-wmr-experiments repository)",
    ]})
    src = pd.DataFrame(SOURCES).merge(pd.DataFrame(counts), on="dataset")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        src.T.reset_index().rename(columns={"index": "field"}).to_excel(
            xw, sheet_name="data sources", index=False, header=["field"] + list(src["dataset"]))
        notes.to_excel(xw, sheet_name="method notes", index=False)
        nice(pd.DataFrame(summary)).to_excel(xw, sheet_name="summary per model", index=False)
        nice(pd.DataFrame(per_type)).to_excel(xw, sheet_name="per object type", index=False)
        mapping.to_excel(xw, sheet_name="class mapping", index=False)
        pd.DataFrame(per_image).assign(model=lambda d: d["config"].map(CONFIG_LABELS)).to_excel(
            xw, sheet_name="per image", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 90)
            ws.freeze_panes = "A2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat_maps = load_category_maps()
    names = {k: YOLO(str(PRETRAINED_MODELS[k])).names for k in ("yolov8n_oiv7", "yolo11n_obj365")}
    names["brand_train34"] = YOLO(str(BRAND_MODELS["train34_yolo11n_det"])).names

    all_levels = ["type", "object_packaging", "object_all_litter"]
    datasets = {OWN_VAL: (load_own_val(), all_levels), "TACO": (load_taco(), all_levels)}
    if PLASTOPOL_DIR.exists() and any(PLASTOPOL_DIR.rglob("full_plastopol.json")):
        datasets["PlastOPol"] = (load_plastopol(), ["object_all_litter"])
    else:
        print("PlastOPol not found; skipped", flush=True)

    summary, per_type, per_image, counts = [], [], [], []
    for name, (items, levels) in datasets.items():
        print(f"{name}: {len(items)} images", flush=True)
        raw, log = raw_predictions(name, items)
        s, t, p = score(name, items, raw, names, cat_maps, levels)
        summary += s
        per_type += t
        per_image += p
        counts.append({"dataset": name, "images_used": len(items),
                       "objects_all_litter": sum(len(i["litter"]) for i in items),
                       "objects_with_WESTA_type": sum(len(i["gts"]) for i in items) if "type" in levels else None,
                       "images_with_size_mismatch": sum("mismatch" in h for h in log)})
        if name == "TACO":
            example_sheet(items, raw, names, cat_maps, OUT / "examples_taco_brand_model.jpg")

    taco_items = datasets["TACO"][0]
    mapping = pd.read_csv(TACO_MAP)
    ann = json.loads(find_one(TACO_DIR, "annotations.json").read_text())
    n_ann = pd.Series([a["category_id"] for a in ann["annotations"]]).value_counts()
    mapping.insert(3, "annotations", mapping["taco_id"].map(n_ann).fillna(0).astype(int))
    assert len(taco_items) == len(ann["images"])

    cols = ["dataset", "config", "level", "P_at_conf0.5", "R_at_conf0.5", "F1_at_conf0.5", "mAP50", "mAP50_95",
            "n_gt", "n_pred_at_conf0.5"]
    pd.DataFrame(summary)[cols].to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_type)[["type"] + cols].to_csv(OUT / "per_type.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_image).to_csv(OUT / "per_image.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "dataset_counts.csv", index=False)
    write_excel(summary, per_type, per_image, mapping, counts, OUT / "e7_public_results.xlsx")
    print(pd.DataFrame(summary)[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    os.environ.setdefault("YOLO_VERBOSE", "False")
    main()
