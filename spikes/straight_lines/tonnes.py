"""Tonnes a year each world's resource fields stand for: field x amount, over land."""
import json, sys, numpy as np
G = np.load("data/grid_n785_r64927m.npz"); A = G["area"].astype(float)
OUT = {"gold": 18, "silver": 880, "mercury": 1150, "tin": 4000, "copper": 1e4, "lead": 1e5, "iron": 5e5, "coal": 1.5e7}
rows = {}
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); m = json.load(open(f"C:/Projects/Data/world_{w}/manifest.json"))
    land = d["field_land_mask"] > 0
    for k, t in OUT.items():
        f = d[f"field_resource_{k}"].astype(float) / 65535
        rows.setdefault(k, []).append(m["resources"][k]["amount"] * (f * A)[land].sum() / A[land].sum())
for k, v in rows.items():
    print(f"{k:8s} target {OUT[k]:>12,.0f}   " + "  ".join(f"{x:>12,.0f}" for x in v) + f"   mean {np.mean(v)/OUT[k]:.2f}x")
