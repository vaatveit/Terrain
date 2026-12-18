import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Step across the straight lines of the OLD plate-edge layers (where fossil_overriding flips, or fossil_subduction jumps)."""
import sys, numpy as np
G = np.load(ROOT + "/data/grid_n785_r64927m.npz")
nbr = G["neighbours"]; ok_n = nbr >= 0; nb = np.where(ok_n, nbr, 0)
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); land = d["field_land_mask"] > 0
    fo = d["field_fossil_overriding"]; fs = d["field_fossil_subduction"].astype(np.float64)
    for label, line in (("old overriding side flips", fo[:, None] != fo[nb]), ("old subduction jumps > 0.2", np.abs(fs[:, None] - fs[nb]) > 0.2)):
        print(f"\n== world_{w}  lines where {label}")
        for name in ["elevation", "uplift", "rock", "soil", "sediment_m", "temperature_c", "precipitation_mm", "koppen", "biome", "craton", "crust_thickness"] + [k[6:] for k in d.files if "resource" in k]:
            a = d["field_" + name]; f = a.astype(np.float64); cat = name in ("rock", "soil", "koppen", "biome", "craton")
            if any(s in name for s in ("precip", "resource", "sediment")): f = np.log10(np.maximum(f, 0) + 1)
            pair = ok_n & land[:, None] & land[nb]
            dif = (f[:, None] != f[nb]).astype(np.float64) if cat else np.abs(f[:, None] - f[nb])
            wd = pair & line; ct = pair & ~line
            rows = wd.any(1) & ct.any(1)
            mw = ((dif * wd)[rows].sum(1) / wd[rows].sum(1)).mean(); mc = ((dif * ct)[rows].sum(1) / ct[rows].sum(1)).mean()
            r = mw / mc if mc > 0 else float("nan")
            print(f"{name:22s} on line {mw:9.4g} beside {mc:9.4g} x{r:6.2f} n={int(rows.sum())}{'  <<<' if r > 1.5 else ('  <' if r > 1.2 else '')}", flush=True)
