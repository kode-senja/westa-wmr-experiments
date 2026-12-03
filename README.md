# westa-wmr-experiments

Code and results for the inference experiments (E1–E6) in the WESTA article submitted to
*Waste Management & Research*.

Every script only runs **inference** with existing model weights on existing data, or
recalculates from saved detections. No model is trained here. Inputs are only read and never modified.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | All experiment scripts (see the table below). `common.py` holds the shared paths and helpers. |
| `data/westa_tables/` | Class-mapping, average-mass and emission-factor tables, copied unmodified from the WESTA backend (`backend/jsons/`). |
| `data/public_mapping/` | Mapping of public-dataset categories to WESTA object types (E7). |
| `results/` | Outputs (CSV tables and figures) as reported in the article. |
| `RINGKASAN_HASIL.md` | Summary of the results (in Indonesian). |

## Experiments

| Script | Experiment | Output folder |
|---|---|---|
| `e1_validate_brand_models.py` | E1: per-class P, R, mAP@50, mAP@50:95 of the brand model on the 195-image validation split (Table 1) | `results/e1_table1/` |
| `e1b_compare_brand_models.py` | E1b: the four brand models compared on the same split | `results/e1_table1/` |
| `e1c_per_session.py` | E1c: results per capture session (15 and 29 Apr 2025) | `results/e1_table1/` |
| `make_table1.py` | Formats the revised Table 1 (60 classes) | `results/e1_table1/` |
| `make_class_sheet.py` | Contact sheet of crops per brand class (used to build the brand-to-type table) | `results/e2_ensemble/` |
| `e2_ensemble_ablation.py` | E2: YOLOv8n-OIv7 vs YOLO11n-Obj365 vs WESTA ensemble vs brand model | `results/e2_ensemble/` |
| `e3_speed.py` | E3: CPU-only model size, GFLOPs, load time and latency (1/2/4 threads) | `results/e3_speed/` |
| `e3b_backend_pipeline.py` | E3b: timing of the unmodified WESTA backend pipeline, and upload-time estimate | `results/e3_speed/` |
| `e4_audit_figures.py` | E4: audit analytics on 599 raw smartphone photos (categories, mass, CO2e, brands) | `results/e4_audit/` |
| `e4b_replot_map.py` | E4b: scan-location map in local metres | `results/e4_audit/` |
| `e5_carbon_sensitivity.py` | E5: mass and CO2e from brand detections, plus one-at-a-time sensitivity | `results/e5_carbon/` |
| `e5b_carbon_literature.py` | E5b: literature packaging masses and EPA WARM v16 scenarios | `results/e5_carbon/` |
| `e6_robustness.py` | E6: robustness of the brand model to darkening, blur, JPEG, low resolution and occlusion | `results/e6_robustness/` |
| `e7_public_dataset.py` | E7: external test on published public litter datasets never used for training (TACO, PlastOPol), per object type and class-agnostic; Excel workbook with data sources | `results/e7_public/` |

E5 and E5b need no images or models. They recompute from
`results/e4_audit/brand_detections.csv` and the tables in `data/westa_tables/`, so they run
directly from this repository.

## Dataset

The annotated dataset is public on Roboflow Universe under **CC BY 4.0**:
**Sampah** (workspace `deteksi-botol`, project `sampah-jbpjr`):
<https://universe.roboflow.com/deteksi-botol/sampah-jbpjr>

| Version | Pre-processing | Used in | Local folder expected by the scripts |
|---|---|---|---|
| [v8](https://universe.roboflow.com/deteksi-botol/sampah-jbpjr/dataset/8) | Resize to 640×640 (stretch) | All experiments | `yolo datasets/Stretch Augmented No Test/` |
| [v9](https://universe.roboflow.com/deteksi-botol/sampah-jbpjr/dataset/9) | Resize to fit within 640×640 | Export comparison in E1 only | `yolo datasets/Cropped Augmented No Test/` |

Each version has 2,535 images (2,340 train, 195 validation) with 60 brand-and-capacity classes, in YOLOv11 format.
Download each version from its Universe page (*Download Dataset*, then *YOLOv11*), or with the `roboflow` Python package:

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")  # free Roboflow account
rf.workspace("deteksi-botol").project("sampah-jbpjr").version(8).download("yolov11")
```

Extract each version into the folder named in the table, under `$WESTA_DATA_DIR`.

### External test datasets (E7)

E7 uses two published public datasets as external test data. Nothing is trained on them.

| Dataset | Article | Data (Zenodo) | License | Local folder |
|---|---|---|---|---|
| TACO v1.0, 1,500 images, 60 categories | Proença & Simões (2020), [arXiv:2003.06975](https://arxiv.org/abs/2003.06975); used in Majchrowska et al. (2022), *Waste Management* 138:274–284, [doi:10.1016/j.wasman.2021.12.001](https://doi.org/10.1016/j.wasman.2021.12.001) | [10.5281/zenodo.3587843](https://doi.org/10.5281/zenodo.3587843) | CC BY 4.0 | `public datasets/TACO/` |
| PlastOPol 1.0, 2,418 images, one class ("Trash") | Córdova et al. (2022), *Sensors* 22(2):548, [doi:10.3390/s22020548](https://doi.org/10.3390/s22020548) | [10.5281/zenodo.5829156](https://doi.org/10.5281/zenodo.5829156) | CC BY 4.0 | `public datasets/PlastOPol/` |

Unzip each archive into its local folder under `$WESTA_DATA_DIR`. For TACO only `TACO/data/` is needed
(it holds `annotations.json`). PlastOPol contains two inner archives: unzip both, giving `annotations/full_plastopol.json`
and `images/`.
TACO categories are mapped to WESTA object types in `data/public_mapping/taco_to_type.csv`.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/e5_carbon_sensitivity.py   # runs without external data
```

Every other experiment needs the datasets and model weights, which are not included in this repository (see below).
Point `WESTA_DATA_DIR` to the folder that holds them (the default is `~/Downloads`):

```text
$WESTA_DATA_DIR/
├── yolo datasets/
│   ├── Stretch Augmented No Test/     # Roboflow v8 (see Dataset)
│   ├── Cropped Augmented No Test/     # Roboflow v9 (see Dataset)
│   └── data-collection-1/             # 599 raw smartphone photos (E3, E4)
├── yolo models results/train34|train36/weights/best.pt
└── DO BCKP/
    ├── backend/train2|train4/weights/best.pt
    └── westa-dashboard-main/python-dummy/train9/weights/{yolov8n-oiv7.pt, yolo11n_object365.pt}
```

E3 also imports the original WESTA backend code (`backend/app`) through `scripts/backend_shim`.
For E3, point `WESTA_APP_DIR` to a checkout of the WESTA application (the default is `~/Documents/Git/westa-app`).

## Not included

| Item | Reason | How to obtain or regenerate |
|---|---|---|
| Roboflow dataset (v8, v9) | Hosted publicly elsewhere | Roboflow Universe, see [Dataset](#dataset) |
| TACO and PlastOPol images (E7) | Hosted publicly elsewhere; about 10 GB | Zenodo, see [External test datasets](#external-test-datasets-e7) |
| E7 prediction cache (`public datasets/_cache/*.npz`) | Derived, large | Written by `e7_public_dataset.py` on its first run |
| Model weights (`best.pt`, pretrained `.pt`) | Size | Available from the authors on request |
| Raw smartphone photos (`data-collection-1`, used in E3 and E4) | Size; they contain location metadata | Available from the authors on request |
| Per-photo GPS coordinates (`results/e4_audit/photos.csv`) | Location privacy | Written by `e4_audit_figures.py` from the photo EXIF data |
| Degraded image sets of E6 (`results/e6_robustness/*/images`, about 730 MB) | Size; they are derived from the dataset | `e6_robustness.py` (fixed seed) |
| Ultralytics validation images (`val_batch*.jpg`) and secondary curves | Size; they contain dataset photos | Re-run E1/E6. Only `confusion_matrix_normalized.png` and `PR_curve.png` are kept for each run |
| Generated `data.yaml` files and label caches | They contain local absolute paths | Written automatically by the scripts |

## License

The code in this repository is released under the [MIT License](LICENSE).
The Roboflow dataset is licensed under CC BY 4.0 by its publisher.
