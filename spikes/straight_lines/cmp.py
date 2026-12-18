import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
import numpy as np
G = np.load(ROOT + "/data/grid_n785_r64927m.npz")
a = np.load("rain_old_42.npy").astype(float); b = np.load("rain_new_42.npy").astype(float)
d = np.load("C:/Projects/Data/world_42_f/world.npz"); land = d["field_land_mask"] > 0; A = G["area"].astype(float); lat = G["lat"]
r = np.log(np.maximum(b, 1) / np.maximum(a, 1))
for nm, m in (("land", land), ("sea", ~land)):
    q = np.percentile(r[m], [1, 10, 50, 90, 99]); print(nm, "log ratio new/old pct 1,10,50,90,99:", np.round(q, 3), " mean old %.1f new %.1f" % (np.average(a[m], weights=A[m]), np.average(b[m], weights=A[m])))
print("corr log rain land", np.corrcoef(np.log(a[land] + 1), np.log(b[land] + 1))[0, 1])
la = np.degrees(lat) if np.abs(lat).max() < 2 else lat
for lo in range(-90, 90, 15):
    m = (la >= lo) & (la < lo + 15)
    print(f"lat {lo:4d}: land old {np.average(a[m&land],weights=A[m&land]) if (m&land).any() else 0:7.1f} new {np.average(b[m&land],weights=A[m&land]) if (m&land).any() else 0:7.1f}   sea old {np.average(a[m&~land],weights=A[m&~land]):7.1f} new {np.average(b[m&~land],weights=A[m&~land]):7.1f}")
L = G["edge_len"].astype(float); nbr = G["neighbours"]; ok = nbr >= 0
cv = np.where(ok, L, np.nan); c = np.nanstd(cv, 1) / np.nanmean(cv, 1)
print("per-cell edge-length spread (sd/mean): pct 10,50,90,99", np.round(np.percentile(c, [10, 50, 90, 99]), 3))
# wettest land shares
for nm, x in (("old", a), ("new", b)):
    o = np.argsort(x[land]); w = (x[land] * A[land])[o]; cs = np.cumsum(w) / w.sum(); ar = np.cumsum(A[land][o]) / A[land].sum()
    print(nm, "wettest 5%% of land holds %.1f%% of rain; land log10 sd %.3f; land below 250 mm %.1f%%" % (100 * (1 - cs[np.searchsorted(ar, 0.95)]), np.log10(np.maximum(x[land], 1)).std(), 100 * A[land][x[land] < 250].sum() / A[land].sum()))
