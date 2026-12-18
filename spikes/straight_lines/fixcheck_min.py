import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Rescore the minerals of a saved world with the new code; wedge test on old and new."""
import sys, time, json, dataclasses, numpy as np
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts")
import generate_world as gw
from terrain import minerals, plates, scale, export
w = sys.argv[1]
size = scale.get("earth")
grid = gw.load_or_build(785, size.radius_km)
d = np.load(f"C:/Projects/Data/world_{w}/world.npz")
fields = {k[6:]: d[k] for k in d.files if k.startswith("field_")}
seed = int(d["_seed"])
known = {x.name for x in dataclasses.fields(plates.PlateParams)}
rec = json.loads(str(d["_params_json"]))["plates"]
pp = dataclasses.replace(size.plates, **{k: v for k, v in rec.items() if k in known})
print("plates recorded:", {k: rec[k] for k in ("plate_count", "blend_km", "wander_km") if k in rec})
t = time.time()
pl = plates.build_plates(grid, pp, seed); print("plates", time.time() - t)
t = time.time()
scores = minerals.score_world(grid, seed, fields, pp, size.minerals, drawn=pl)
ore = minerals.resources(scores, size.minerals); print("scored", time.time() - t)
np.savez(f"newore_{w}.npz", **ore)

xyz = grid.xyz.astype(np.float32); nbr = grid.neighbours; sp = 1.209055 / 785
ok_n = nbr >= 0; nb = np.where(ok_n, nbr, 0)
land = fields["land_mask"] > 0; nbd = fields["nearest_boundary"]; plid = fields["plate_id"]
bx = xyz[np.maximum(nbd, 0)]
gap = np.linalg.norm(bx[:, None, :] - bx[nb], axis=2) / sp
same = ok_n & (plid[:, None] == plid[nb]) & (nbd[:, None] >= 0) & (nbd[nb] >= 0)
pair = same & land[:, None] & land[nb]; wd = pair & (gap > 30); ct = pair & (gap < 3)
rows = wd.any(1) & ct.any(1)
def ratio(a):
    g = np.log10(np.maximum(a.astype(np.float64), 0) + 1)
    dif = np.abs(g[:, None] - g[nb])
    return ((dif * wd)[rows].sum(1) / wd[rows].sum(1)).mean() / ((dif * ct)[rows].sum(1) / ct[rows].sum(1)).mean()
for name in ore:
    old = fields[f"resource_{name}"]; new = np.round(ore[name] * 65535.0)
    la = grid.area[land].sum()
    print(f"{name:10s} wedge ratio old x{ratio(old):6.2f}  new x{ratio(new):6.2f}   mean score old {old[land].mean()/65535:.5f} new {new[land].mean()/65535:.5f}  land>0.1: old {100*grid.area[land&(old>6553)].sum()/la:.2f}% new {100*grid.area[land&(new>6553)].sum()/la:.2f}%  peak {old.max()/65535:.2f} {new.max()/65535:.2f}")
