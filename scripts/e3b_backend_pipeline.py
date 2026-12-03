"""E3b - Time the unmodified westa-app backend YoloPipeline (CPU path) and estimate uploads."""
from __future__ import annotations

import torch

import e3_speed as e
from common import RAW_PHOTOS

if __name__ == "__main__":
    torch.set_num_threads(4)
    images = sorted(RAW_PHOTOS.glob("*.jpg"))[: e.N_IMAGES]
    be = e.backend_pipeline(images)
    be.to_csv(e.OUT / "backend_pipeline_as_is.csv", index=False, float_format="%.1f")
    print(be.to_string(index=False))
    up = e.upload_estimate(sorted(RAW_PHOTOS.glob("*.jpg")))
    up.to_csv(e.OUT / "upload_estimate.csv", index=False, float_format="%.2f")
    print(up.to_string(index=False))
