"""E4 - Audit analytics on the raw smartphone photos (replacement for Figures 5-6).

Runs the as-is WESTA processing on the 599 raw photos of data-collection-1:
  * app pipeline: YOLOv8n-OIv7 + YOLO11n-Obj365 -> EPA category -> mass and CO2e
    from the project tables (same rules as backend detection.py / carbon_calc.py);
  * brand model train34 -> brand/size counts (for EPR-style brand analysis);
  * GPS from the photo EXIF.
Outputs CSVs and PNG charts. Inference only.

Note for the report: most of these photos were also used to build the training and
validation sets, so these figures illustrate the audit outputs; they are not an
accuracy test.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS
from ultralytics import YOLO

from common import (
    AVG_WEIGHTS_JSON,
    BRAND_MODELS,
    EMISSION_FACTORS_JSON,
    MAPPING_JSONS,
    PRETRAINED_MODELS,
    RAW_PHOTOS,
    RESULTS,
)
from e2_ensemble_ablation import APP_CONF, APP_NMS_IOU, greedy_nms, predict

OUT = RESULTS / "e4_audit"


def gps(path):
    with Image.open(path) as im:
        exif = im._getexif() or {}
    tags = {TAGS.get(k, k): v for k, v in exif.items()}
    g = {GPSTAGS.get(k, k): v for k, v in (tags.get("GPSInfo") or {}).items()}
    if "GPSLatitude" not in g:
        return None, None, tags.get("DateTimeOriginal")

    def dec(v, ref):
        d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return -d if ref in ("S", "W") else d

    return dec(g["GPSLatitude"], g["GPSLatitudeRef"]), dec(g["GPSLongitude"], g["GPSLongitudeRef"]), tags.get("DateTimeOriginal")


def load_maps():
    """class id -> (EPA category, mapping name) as in backend _load_mapping."""
    maps = {}
    for key, path in MAPPING_JSONS.items():
        data = json.loads(path.read_text())
        maps[key] = {int(i["id"]): (cat, i.get("name", "N/A")) for cat, items in data.items() for i in items}
    return maps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    maps = load_maps()
    weights_g = json.loads(AVG_WEIGHTS_JSON.read_text())
    ef = json.loads(EMISSION_FACTORS_JSON.read_text())
    models = {k: YOLO(str(p)) for k, p in PRETRAINED_MODELS.items()}
    brand = YOLO(str(BRAND_MODELS["train34_yolo11n_det"]))

    app_rows, brand_rows, photo_rows = [], [], []
    photos = sorted(RAW_PHOTOS.glob("*.jpg"))
    for n, p in enumerate(photos, 1):
        lat, lon, taken = gps(p)
        dets = []
        for key, m in models.items():
            for d in predict(m, p, conf=APP_CONF):
                cat, name = maps[key].get(d["cls_id"], ("Uncategorized", f"Class ID: {d['cls_id']}"))
                dets.append(dict(d, category=cat, map_name=name))
        fused = [d for d in greedy_nms(dets, "category", APP_NMS_IOU) if d["category"] != "Tidak Dikategorikan"]
        for d in fused:
            mass_kg = weights_g.get(d["map_name"], 0) / 1000
            factor = ef.get(d["category"], 0)
            # GPS is kept only in photos.csv (not published); detection tables carry no location.
            app_rows.append({"photo": p.name, "category": d["category"],
                             "object": d["map_name"], "conf": d["conf"], "mass_kg": mass_kg,
                             "emission_factor_kgCO2e_per_kg": factor, "co2e_kg": mass_kg * factor})
        b = predict(brand, p, conf=APP_CONF)
        for d in b:
            brand_rows.append({"photo": p.name, "brand": d["cls_name"], "conf": d["conf"]})
        photo_rows.append({"photo": p.name, "lat": lat, "lon": lon, "taken": taken,
                           "app_detections": len(fused), "brand_detections": len(b)})
        if n % 50 == 0:
            print(f"{n}/{len(photos)}", flush=True)

    app = pd.DataFrame(app_rows)
    brands = pd.DataFrame(brand_rows)
    photos_df = pd.DataFrame(photo_rows)
    app.to_csv(OUT / "app_pipeline_detections.csv", index=False)
    brands.to_csv(OUT / "brand_detections.csv", index=False)
    photos_df.to_csv(OUT / "photos.csv", index=False)

    cat = app.groupby("category").agg(items=("category", "size"), mass_kg=("mass_kg", "sum"),
                                      co2e_kg=("co2e_kg", "sum")).sort_values("items", ascending=False)
    cat.to_csv(OUT / "summary_by_category.csv", float_format="%.4f")
    obj = app.groupby(["category", "object"]).agg(items=("object", "size"), mass_kg=("mass_kg", "sum"),
                                                  co2e_kg=("co2e_kg", "sum")).sort_values("items", ascending=False)
    obj.to_csv(OUT / "summary_by_object.csv", float_format="%.4f")
    br = brands.groupby("brand").size().sort_values(ascending=False).rename("items")
    br.to_csv(OUT / "summary_by_brand.csv")
    totals = {"photos": len(photos_df), "photos_with_gps": int(photos_df.lat.notna().sum()),
              "app_items": len(app), "app_mass_kg": float(app.mass_kg.sum()), "app_co2e_kg": float(app.co2e_kg.sum()),
              "brand_items": len(brands), "distinct_brands": int(brands.brand.nunique())}
    (OUT / "totals.json").write_text(json.dumps(totals, indent=2))
    print(json.dumps(totals, indent=2))

    # Charts
    fig, ax = plt.subplots(figsize=(8, 5))
    br.head(20)[::-1].plot.barh(ax=ax, color="#2f7d5b")
    ax.set_xlabel("Detected items")
    ax.set_title("Top 20 brands/sizes detected (brand model)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_brands_top20.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cat["items"][::-1].plot.barh(ax=axes[0], color="#3b6ea8")
    axes[0].set_xlabel("Detected items")
    axes[0].set_title("Items per EPA WARM category")
    cat["co2e_kg"][::-1].plot.barh(ax=axes[1], color="#b5563c")
    axes[1].set_xlabel("Estimated kg CO$_2$e (end-of-life)")
    axes[1].set_title("Estimated emissions per category")
    fig.tight_layout()
    fig.savefig(OUT / "fig_categories_emissions.png", dpi=300)
    plt.close(fig)

    g = photos_df.dropna(subset=["lat"])
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(g.lon, g.lat, c=g.brand_detections, s=12 + 6 * g.brand_detections, cmap="viridis", alpha=0.8)
    fig.colorbar(sc, ax=ax, label="Brand items detected per photo")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Geotagged scanning locations")
    ax.ticklabel_format(useOffset=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gps_map.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
