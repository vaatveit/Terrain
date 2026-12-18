import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""One annual-mean rain solve on a saved world's heights, old weights and new; seam test on both."""
import sys, time, dataclasses, numpy as np
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts")
import generate_world as gw
from terrain import climate, scale
import seam
w = sys.argv[1]
size = scale.get("earth"); grid = gw.load_or_build(785, size.radius_km)
d = np.load(f"C:/Projects/Data/world_{w}/world.npz")
z = d["field_elevation"]; land = d["field_land_mask"] > 0; N = grid.cell_count
acc = d["field_drainage_km2"]
out = {}
for flag in (False, True):
    p = dataclasses.replace(size.climate, wind_seed=int(d["_seed"]), edge_weighted=flag)
    t = time.time()
    c = climate.compute_climate(grid, z, land, p, discharge=acc)
    out[flag] = c
    f = np.log10(np.maximum(c.precipitation_mm.astype(np.float64), 0) + 1)
    r = [seam.stats(f, np.ones(N, bool), on, side) for on, side in seam.sets]
    s, cc = r[0], np.array(r[1:]); cm, csd = cc.mean(0), cc.std(0) + 1e-12
    print(f"edge_weighted={flag}: rain ridge {s[0]:+.5f} (ctl {cm[0]:+.5f})  |ridge| x{s[1]/cm[1]:.2f}  |step| x{s[2]/cm[2]:.2f}  z {(s[0]-cm[0])/csd[0]:+.1f} {(s[1]-cm[1])/csd[1]:+.1f}   land mean {np.average(c.precipitation_mm[land], weights=grid.area[land]):.1f} mm  [{time.time()-t:.0f}s]", flush=True)
    ft = c.temperature_c.astype(np.float64)
    r = [seam.stats(ft, np.ones(N, bool), on, side) for on, side in seam.sets]
    s, cc = r[0], np.array(r[1:]); cm = cc.mean(0)
    print(f"   temperature |ridge| x{s[1]/cm[1]:.2f}")
a, b = out[False].precipitation_mm.astype(float), out[True].precipitation_mm.astype(float)
rel = np.abs(b - a) / np.maximum(a, 1.0)
print("change in rain: median %.3f%%, 99th %.2f%%, max %.1f%%; on land 99th %.2f%%" % (100*np.median(rel), 100*np.percentile(rel, 99), 100*rel.max(), 100*np.percentile(rel[land], 99)))
np.save(f"rain_new_{w}.npy", b.astype(np.float32)); np.save(f"rain_old_{w}.npy", a.astype(np.float32))
