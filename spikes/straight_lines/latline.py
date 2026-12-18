import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Kinks or steps at a fixed latitude (a line right round the globe). Bin open-ocean cells by latitude and look at the
jump between adjoining 0.25-degree bins against the typical jump."""
import sys, numpy as np
G = np.load(ROOT + "/data/grid_n785_r64927m.npz"); lat = G["lat"].astype(np.float64)
if np.abs(lat).max() < 2: lat = np.degrees(lat)
b = np.floor((lat + 90) / 0.25).astype(int); nb_ = 720
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); sea = d["field_land_mask"] == 0
    print(f"== world_{w}")
    layers = [("temperature_c", d["field_temperature_c"])] + [(f"temp season {i}", d["field_temperature_season_c"][i]) for i in range(4)] \
           + [("precipitation", np.log10(d["field_precipitation_mm"] + 1.0))] + [(f"precip season {i}", np.log10(d["field_precipitation_season_mm"][i] + 1.0)) for i in range(4)]
    for name, a in layers:
        cnt = np.bincount(b[sea], minlength=nb_)[:nb_]; m = np.bincount(b[sea], weights=a[sea].astype(np.float64), minlength=nb_)[:nb_] / np.maximum(cnt, 1)
        ok = cnt > 500; d1 = np.diff(m); d2 = np.abs(np.diff(m, 2)); okk = ok[:-2] & ok[1:-1] & ok[2:]
        med = np.median(d2[okk]) + 1e-12; top = np.argsort(-np.where(okk, d2, 0))[:4]
        print(f"{name:18s} typical kink {med:.4f}; sharpest at " + ", ".join(f"{-90 + (i + 1) * 0.25:+.1f} deg x{d2[i] / med:.0f}" for i in top))
