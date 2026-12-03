"""E5 - Mass/CO2e from brand-model detections + sensitivity analysis (R1-5, R2-7).

No inference here: it re-uses the E4 brand detections. Each brand class is mapped to
an object type (same table as E2), and each type to a mass and an emission-factor
category taken from the WESTA project tables (average_weights_objects_g.json and
ghg_emission_factors_kg.json, i.e. EPA WARM landfilling factors).

Also writes a worked example and a one-at-a-time sensitivity table (mass and
emission factor varied by +/-25 % and +/-50 %).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import AVG_WEIGHTS_JSON, EMISSION_FACTORS_JSON, RESULTS
from e2_ensemble_ablation import BRAND_TYPE

OUT = RESULTS / "e5_carbon"
E4 = RESULTS / "e4_audit"

# object type -> (key in weight table, key in emission-factor table)
TYPE_TABLE = {
    "bottle": ("Bottle", "Mixed Plastics"),
    "cup": ("Cup", "Mixed Plastics"),
    "can": ("Tin Can", "Mixed Metals"),
    "carton": ("Box", "Corrugated Containers"),
    "pouch_wrapper": ("Plastic Bag", "Mixed Plastics"),
    "other": ("Glove", "Mixed Plastics"),  # plastic gloves and the plastic plate class
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = json.loads(AVG_WEIGHTS_JSON.read_text())
    ef = json.loads(EMISSION_FACTORS_JSON.read_text())

    table = pd.DataFrame(
        [{"type": t, "weight_key": wk, "mass_g": w[wk], "ef_category": ek, "ef_kgCO2e_per_kg": ef[ek]}
         for t, (wk, ek) in TYPE_TABLE.items()]
    )
    table.to_csv(OUT / "type_mass_ef_table.csv", index=False)

    brands = pd.read_csv(E4 / "brand_detections.csv")
    brands["type"] = brands["brand"].map(lambda b: BRAND_TYPE.get(b, "bottle"))
    brands = brands.merge(table, on="type", how="left")
    brands["mass_kg"] = brands["mass_g"] / 1000
    brands["co2e_kg"] = brands["mass_kg"] * brands["ef_kgCO2e_per_kg"]
    by_type = brands.groupby("type").agg(items=("type", "size"), mass_kg=("mass_kg", "sum"),
                                         co2e_kg=("co2e_kg", "sum")).sort_values("items", ascending=False)
    by_type.to_csv(OUT / "brand_based_by_type.csv", float_format="%.4f")
    base_mass, base_co2 = brands.mass_kg.sum(), brands.co2e_kg.sum()

    app = json.loads((E4 / "totals.json").read_text())
    comparison = pd.DataFrame([
        {"method": "app pipeline as-is (ensemble -> generic object weight)", "items": app["app_items"],
         "mass_kg": app["app_mass_kg"], "co2e_kg": app["app_co2e_kg"]},
        {"method": "brand model -> object type -> project weight table", "items": len(brands),
         "mass_kg": base_mass, "co2e_kg": base_co2},
    ])
    comparison.to_csv(OUT / "mass_co2_method_comparison.csv", index=False, float_format="%.4f")

    rows = []
    for factor in (-0.5, -0.25, 0.0, 0.25, 0.5):
        for which in ("mass", "emission_factor"):
            co2 = base_co2 * (1 + factor)  # E = M x EF is linear in each input
            rows.append({"varied": which, "change": f"{factor:+.0%}", "co2e_kg": co2,
                         "change_in_co2e": f"{(co2 - base_co2) / base_co2:+.0%}"})
    sens = pd.DataFrame(rows)
    sens.to_csv(OUT / "sensitivity_one_at_a_time.csv", index=False, float_format="%.4f")

    m, e_ = w["Bottle"] / 1000, ef["Mixed Plastics"]
    example = (
        "Worked example (one detected bottle, landfilling):\n"
        f"  mass M = {w['Bottle']} g = {m:.3f} kg (project table 'Bottle')\n"
        f"  EF = {e_:.6f} kg CO2e/kg ('Mixed Plastics'; EPA WARM landfilling, 0.02 MTCO2e per short ton)\n"
        f"  E = M x EF = {m:.3f} x {e_:.6f} = {m * e_:.6f} kg CO2e\n"
    )
    (OUT / "worked_example.txt").write_text(example)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    by_type["co2e_kg"][::-1].plot.barh(ax=ax, color="#b5563c")
    ax.set_xlabel("Estimated kg CO$_2$e (end-of-life, landfilling)")
    ax.set_title("Estimated emissions by packaging type")
    fig.tight_layout()
    fig.savefig(OUT / "fig_emissions_by_type.png", dpi=300)
    plt.close(fig)

    print(table.to_string(index=False))
    print(by_type.to_string())
    print(comparison.to_string(index=False))
    print(example)


if __name__ == "__main__":
    main()
