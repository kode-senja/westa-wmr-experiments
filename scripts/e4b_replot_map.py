"""E4b - Re-plot the GPS map in local metres (all photos lie within ~50 m of one site)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from e4_audit_figures import OUT

if __name__ == "__main__":
    g = pd.read_csv(OUT / "photos.csv").dropna(subset=["lat"])
    lat0, lon0 = g.lat.mean(), g.lon.mean()
    g["east_m"] = (g.lon - lon0) * 111_320 * math.cos(math.radians(lat0))
    g["north_m"] = (g.lat - lat0) * 110_574
    fig, ax = plt.subplots(figsize=(6, 5.5))
    sc = ax.scatter(g.east_m, g.north_m, c=g.brand_detections, s=14 + 6 * g.brand_detections,
                    cmap="viridis", alpha=0.8, edgecolors="none")
    fig.colorbar(sc, ax=ax, label="Brand items detected per photo")
    ax.set_xlabel("East-west offset (m)")
    ax.set_ylabel("North-south offset (m)")
    ax.set_aspect("equal")
    # Offsets only: the site coordinates are deliberately not printed on the figure.
    ax.set_title(f"Geotagged scans (n={len(g)})\none site in Yogyakarta")
    fig.tight_layout()
    fig.savefig(OUT / "fig_gps_map.png", dpi=300)
    span = max(g.east_m.max() - g.east_m.min(), g.north_m.max() - g.north_m.min())
    print(f"centre {lat0:.6f},{lon0:.6f}; max extent {span:.1f} m")
