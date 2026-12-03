"""E3 - Speed and computational cost on CPU only (the production server had no GPU).

Answers R1-7 / R2-8. Inference only.

Measured on full-resolution smartphone photos (Xiaomi 14T Pro, 3072x4096), i.e. the
input the backend receives:
  a) model size, parameters and GFLOPs;
  b) model loading time;
  c) warm per-image latency for each model at 1, 2 and 4 CPU threads
     (the cloud server's vCPU count is unknown, so a range is reported);
  d) the unmodified backend pipeline (YoloPipeline from westa-app, CPU path:
     one process per model per request, models loaded on every request);
  e) image upload time estimated from real file sizes at typical mobile bandwidths.
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from common import BRAND_MODELS, MAPPING_JSONS, PRETRAINED_MODELS, RAW_PHOTOS, RESULTS, WESTA_APP

OUT = RESULTS / "e3_speed"
N_IMAGES = 30
WARMUP = 3
THREADS = (1, 2, 4)
MODELS = {
    "yolov8n_oiv7": PRETRAINED_MODELS["yolov8n_oiv7"],
    "yolo11n_obj365": PRETRAINED_MODELS["yolo11n_obj365"],
    "brand_train34_yolo11n": BRAND_MODELS["train34_yolo11n_det"],
}


def ms(t0):
    return (time.perf_counter() - t0) * 1000


def model_costs():
    rows = []
    for key, path in MODELS.items():
        t0 = time.perf_counter()
        m = YOLO(str(path))
        load_ms = ms(t0)
        params = sum(x.numel() for x in m.model.parameters())
        gflops = get_flops(m.model, imgsz=640)
        rows.append({"model": key, "weights_MB": os.path.getsize(path) / 1e6, "parameters_M": params / 1e6,
                     "GFLOPs_640": gflops, "load_ms": load_ms})
    return pd.DataFrame(rows)


def latency(images):
    rows = []
    for n_thr in THREADS:
        torch.set_num_threads(n_thr)
        models = {k: YOLO(str(p)) for k, p in MODELS.items()}
        for m in models.values():
            for img in images[:WARMUP]:
                m.predict(str(img), conf=0.5, imgsz=640, device="cpu", verbose=False)
        per = {k: [] for k in models}
        ens = []
        for img in images:
            t_e = 0.0
            for k, m in models.items():
                t0 = time.perf_counter()
                m.predict(str(img), conf=0.5, imgsz=640, device="cpu", verbose=False)
                dt = ms(t0)
                per[k].append(dt)
                if k != "brand_train34_yolo11n":
                    t_e += dt
            ens.append(t_e)
        for k, v in per.items():
            rows.append({"threads": n_thr, "config": k, "median_ms": statistics.median(v),
                         "p90_ms": sorted(v)[int(0.9 * (len(v) - 1))]})
        rows.append({"threads": n_thr, "config": "ensemble_v8_v11_sequential", "median_ms": statistics.median(ens),
                     "p90_ms": sorted(ens)[int(0.9 * (len(ens) - 1))]})
        print(f"threads={n_thr} done", flush=True)
    return pd.DataFrame(rows)


def backend_pipeline(images, n=10):
    """Time the unmodified westa-app YoloPipeline (CPU multiprocessing path)."""
    # Shim package (scripts/backend_shim/app) points to the real backend/app folder so the
    # unmodified AI module can be imported without the web-server __init__.py. Being on
    # sys.path, it is also visible to the processes the backend spawns per model.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "backend_shim"))
    from app.services.ai_inference import YoloPipeline  # noqa: E402  (as-is backend code)

    pipe = YoloPipeline(
        model_paths=[str(PRETRAINED_MODELS["yolov8n_oiv7"]), str(PRETRAINED_MODELS["yolo11n_obj365"])],
        mapping_paths=[str(MAPPING_JSONS["yolov8n_oiv7"]), str(MAPPING_JSONS["yolo11n_obj365"])],
        confidence_scores=[0.5, 0.5],
        iou_threshold=0.5,
    )
    times = []
    for img in images[:n]:
        t0 = time.perf_counter()
        pipe.run(str(img))
        times.append(ms(t0))
    return pd.DataFrame([{"config": "westa_backend_YoloPipeline_as_is", "requests": len(times),
                          "median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times)}])


def upload_estimate(images):
    sizes = [os.path.getsize(p) / 1e6 for p in images]
    med = statistics.median(sizes)
    rows = []
    for mbps in (2, 5, 10, 20):
        rows.append({"uplink_Mbps": mbps, "median_photo_MB": med, "upload_s": med * 8 / mbps})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = sorted(RAW_PHOTOS.glob("*.jpg"))[:N_IMAGES]
    costs = model_costs()
    costs.to_csv(OUT / "model_costs.csv", index=False, float_format="%.3f")
    print(costs.to_string(index=False))
    lat = latency(images)
    lat.to_csv(OUT / "latency_cpu_threads.csv", index=False, float_format="%.1f")
    print(lat.to_string(index=False))
    torch.set_num_threads(4)
    be = backend_pipeline(images)
    be.to_csv(OUT / "backend_pipeline_as_is.csv", index=False, float_format="%.1f")
    print(be.to_string(index=False))
    up = upload_estimate(sorted(RAW_PHOTOS.glob("*.jpg")))
    up.to_csv(OUT / "upload_estimate.csv", index=False, float_format="%.2f")
    print(up.to_string(index=False))


if __name__ == "__main__":
    main()
