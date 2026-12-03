"""Format the revised Table 1 (all 60 classes, train34 on the validation split)."""
import pandas as pd

from e1_validate_brand_models import OUT

df = pd.read_csv(OUT / "per_class__train34_yolo11n_det__stretch_v8.csv").sort_values("class")
pct = df.copy()
for c in ("precision", "recall", "mAP50", "mAP50_95"):
    pct[c] = (100 * pct[c]).round(1)
total = pd.DataFrame([{"class": "All classes (mean)", "images": 195, "instances": int(df.instances.sum()),
                       "precision": round(100 * df.precision.mean(), 1), "recall": round(100 * df.recall.mean(), 1),
                       "mAP50": round(100 * df.mAP50.mean(), 1), "mAP50_95": round(100 * df.mAP50_95.mean(), 1)}])
out = pd.concat([pct, total], ignore_index=True)
out.columns = ["Class (brand & size)", "Images", "Instances", "Precision (%)", "Recall (%)", "mAP@50 (%)", "mAP@50:95 (%)"]
out.to_csv(OUT / "table1_revised_60_classes.csv", index=False)
(OUT / "table1_revised_60_classes.md").write_text(out.to_markdown(index=False))
print(out.tail(3).to_string(index=False))
