"""E1b - Compare the four existing brand models on the same validation split.

All four were trained on the same 60-class export (Stretch v8). Inference only.
"""
from __future__ import annotations

import os

import pandas as pd

from common import BRAND_MODELS, DS_STRETCH
from e1_validate_brand_models import OUT, run


def main():
    rows = []
    for key in BRAND_MODELS:
        summary = run(key, "stretch_v8", DS_STRETCH)
        summary["weights_MB"] = os.path.getsize(BRAND_MODELS[key]) / 1e6
        rows.append(summary)
    pd.DataFrame(rows).to_csv(OUT / "summary_brand_models_stretch_v8.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
