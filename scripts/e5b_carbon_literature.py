"""E5b - Carbon estimates with literature packaging masses and WARM v16 scenarios.

Calculation only (re-uses the E4 brand detections; no new inference).

Mass per detected item
* PET bottles by nominal capacity parsed from the class name: 330 mL -> 10.7 g,
  600 mL -> 14.3 g, 1500 mL -> 27.5 g (preform masses, PT Cipta Tunas Sakti, grey
  literature). Other capacities are linearly interpolated/extrapolated and flagged as
  estimates. Bottles without a stated capacity use the 600 mL value (range 330-1500 mL).
* Aluminium cans: 13.34 g (US EPA WARM v16 documentation), range 9.5-15 g.
* Cups, cartons, pouches/wrappers, other: no literature value found -> WESTA project
  table value with a +/-50 % range (stated assumption).

Emission factors (kg CO2e per kg)
* Baseline = as implemented in the WESTA app: EPA GHG Emission Factors Hub, Table 9,
  landfilled (plastics/aluminium 0.02, corrugated 1.00 MTCO2e per short ton x 1.1023).
* Scenarios = EPA WARM v16 (Dec 2023): landfilling, combustion, recycling.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from common import AVG_WEIGHTS_JSON, RESULTS
from e2_ensemble_ablation import BRAND_TYPE

OUT = RESULTS / "e5_carbon"
E4 = RESULTS / "e4_audit"

PET_POINTS = [(330, 10.7), (600, 14.3), (1500, 27.5)]
NO_CAPACITY = {"C1000"}  # '1000' is part of the brand name, not a capacity
CAN_G, CAN_RANGE = 13.34, (9.5, 15.0)

HUB_LANDFILL = {"PET": 0.022046, "Mixed Plastics": 0.022046, "Aluminum Cans": 0.022046,
                "Corrugated Containers": 1.1023}
WARM = {  # kg CO2e/kg = MTCO2e/short ton x 1.1023 (US EPA 2023a, Exhibits 1-1, 2-7)
    "PET": {"landfill": 0.022, "combustion": 1.367, "recycling": -1.146},
    "Mixed Plastics": {"landfill": 0.022, "combustion": 1.389, "recycling": -1.025},
    "Aluminum Cans": {"landfill": 0.022, "combustion": 0.033, "recycling": -10.064},
    "Corrugated Containers": {"landfill": 0.198, "combustion": -0.540, "recycling": -3.461},
}
TYPE_MATERIAL = {"bottle": "PET", "cup": "Mixed Plastics", "pouch_wrapper": "Mixed Plastics",
                 "other": "Mixed Plastics", "can": "Aluminum Cans", "carton": "Corrugated Containers"}
TYPE_TABLE_KEY = {"cup": "Cup", "carton": "Box", "pouch_wrapper": "Plastic Bag", "other": "Glove"}


def pet_mass(ml):
    xs, ys = zip(*PET_POINTS)
    if ml <= xs[0]:
        slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        return ys[0] + slope * (ml - xs[0])
    if ml >= xs[-1]:
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return ys[-1] + slope * (ml - xs[-1])
    return float(np.interp(ml, xs, ys))


def item_mass(brand, table):
    """Return (mass_g, min_g, max_g, basis)."""
    t = BRAND_TYPE.get(brand, "bottle")
    if t == "bottle":
        m = re.search(r"(\d+)\s*$", brand)
        if m and brand not in NO_CAPACITY:
            ml = int(m.group(1))
            g = pet_mass(ml)
            exact = ml in dict(PET_POINTS)
            spread = 0.10 if exact else 0.25
            return g, g * (1 - spread), g * (1 + spread), "PET literature" if exact else "PET interpolated"
        return pet_mass(600), pet_mass(330), pet_mass(1500), "PET, capacity unknown (600 mL assumed)"
    if t == "can":
        return CAN_G, *CAN_RANGE, "aluminium can literature"
    g = table[TYPE_TABLE_KEY[t]]
    return g, g * 0.5, g * 1.5, "project table (assumption, +/-50%)"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = json.loads(AVG_WEIGHTS_JSON.read_text())
    det = pd.read_csv(E4 / "brand_detections.csv")

    per_class = []
    for brand in sorted(det.brand.unique()):
        g, lo, hi, basis = item_mass(brand, table)
        t = BRAND_TYPE.get(brand, "bottle")
        per_class.append({"brand_class": brand, "type": t, "material": TYPE_MATERIAL[t], "mass_g": g,
                          "mass_min_g": lo, "mass_max_g": hi, "basis": basis,
                          "old_project_table_g": table["Bottle"] if t == "bottle" else (
                              table["Tin Can"] if t == "can" else table[TYPE_TABLE_KEY[t]])})
    mass_tab = pd.DataFrame(per_class)
    mass_tab.to_csv(OUT / "mass_per_brand_class_literature.csv", index=False, float_format="%.2f")

    d = det.merge(mass_tab, left_on="brand", right_on="brand_class")
    for col in ("mass_g", "mass_min_g", "mass_max_g", "old_project_table_g"):
        d[col.replace("_g", "_kg")] = d[col] / 1000
    d["ef_hub"] = d.material.map(HUB_LANDFILL)
    for sc in ("landfill", "combustion", "recycling"):
        d[f"ef_warm_{sc}"] = d.material.map(lambda m: WARM[m][sc])

    by_type = d.groupby("type").agg(
        items=("type", "size"), mass_kg=("mass_kg", "sum"), mass_min_kg=("mass_min_kg", "sum"),
        mass_max_kg=("mass_max_kg", "sum"), old_table_mass_kg=("old_project_table_kg", "sum"),
    )
    by_type["co2e_hub_landfill_kg"] = d.assign(v=d.mass_kg * d.ef_hub).groupby("type").v.sum()
    by_type = by_type.sort_values("items", ascending=False)
    by_type.to_csv(OUT / "literature_based_by_type.csv", float_format="%.4f")

    tot = lambda expr: float(expr.sum())  # noqa: E731
    scen = [{"framework": "EPA Hub Table 9 (as in app)", "scenario": "landfill",
             "co2e_kg": tot(d.mass_kg * d.ef_hub),
             "co2e_min_kg": tot(d.mass_min_kg * d.ef_hub), "co2e_max_kg": tot(d.mass_max_kg * d.ef_hub)}]
    for sc in ("landfill", "combustion", "recycling"):
        ef = d[f"ef_warm_{sc}"]
        lo, hi = tot(d.mass_min_kg * ef), tot(d.mass_max_kg * ef)
        scen.append({"framework": "EPA WARM v16", "scenario": sc, "co2e_kg": tot(d.mass_kg * ef),
                     "co2e_min_kg": min(lo, hi), "co2e_max_kg": max(lo, hi)})
    scen = pd.DataFrame(scen)
    scen.to_csv(OUT / "scenario_comparison.csv", index=False, float_format="%.4f")

    sens = pd.DataFrame([
        {"case": "old project weight table (as in E5)", "mass_kg": tot(d.old_project_table_kg),
         "co2e_hub_landfill_kg": tot(d.old_project_table_kg * d.ef_hub)},
        {"case": "literature masses (central)", "mass_kg": tot(d.mass_kg), "co2e_hub_landfill_kg": tot(d.mass_kg * d.ef_hub)},
        {"case": "literature masses (min)", "mass_kg": tot(d.mass_min_kg), "co2e_hub_landfill_kg": tot(d.mass_min_kg * d.ef_hub)},
        {"case": "literature masses (max)", "mass_kg": tot(d.mass_max_kg), "co2e_hub_landfill_kg": tot(d.mass_max_kg * d.ef_hub)},
        {"case": "literature masses, carton factor WARM (0.198) instead of Hub (1.102)",
         "mass_kg": tot(d.mass_kg), "co2e_hub_landfill_kg": tot(d.mass_kg * d.ef_warm_landfill)},
    ])
    sens.to_csv(OUT / "sensitivity_ranges.csv", index=False, float_format="%.4f")

    pet600, can = pet_mass(600) / 1000, CAN_G / 1000
    ex = (
        "Worked example (literature masses)\n"
        f"PET bottle 600 mL: M = {pet_mass(600):.1f} g = {pet600:.4f} kg\n"
        f"  landfill (EPA Hub Table 9 / WARM): {pet600:.4f} x 0.022 = {pet600 * 0.022 * 1000:.2f} g CO2e\n"
        f"  combustion (WARM PET): {pet600:.4f} x 1.367 = {pet600 * 1.367 * 1000:.1f} g CO2e\n"
        f"  recycling (WARM PET): {pet600:.4f} x (-1.146) = {pet600 * -1.146 * 1000:.1f} g CO2e\n"
        f"Aluminium can 330 mL: M = {CAN_G} g\n"
        f"  landfill: {can:.5f} x 0.022 = {can * 0.022 * 1000:.2f} g CO2e; recycling: {can:.5f} x (-10.064) = {can * -10.064 * 1000:.0f} g CO2e\n"
        "Transport is not added: the landfill factor already includes collection and transport to the disposal site.\n"
    )
    (OUT / "worked_example_v2.txt").write_text(ex)

    print(mass_tab.groupby("basis").size().to_string(), "\n")
    print(by_type.to_string(), "\n")
    print(scen.to_string(index=False), "\n")
    print(sens.to_string(index=False), "\n")
    print(ex)


if __name__ == "__main__":
    main()
