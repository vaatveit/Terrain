import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Do fields carry a mark along the grid's icosahedron edges? Compare cells on those 30 edges with their
off-edge neighbours, against the same 30 lines rotated to random places (controls)."""
import sys, itertools, numpy as np
from scipy.spatial.transform import Rotation
G = np.load(ROOT + "/data/grid_n785_r64927m.npz")
xyz = G["xyz"]; nbr = G["neighbours"]; N = len(xyz)
V0 = xyz[:12]; E = [(i, j) for i, j in itertools.combinations(range(12), 2) if abs(V0[i] @ V0[j] - 0.4472136) < 1e-3]
half = 0.5 * 1.209055 / 785
def line_cells(V):
    on = np.zeros(N, bool); side = np.zeros(N, np.int8)
    for i, j in E:
        n = np.cross(V[i], V[j]); n /= np.linalg.norm(n); d = xyz @ n
        seg = (xyz @ V[i] > 0.4472136 - 1e-3) & (xyz @ V[j] > 0.4472136 - 1e-3) & (xyz @ (V[i] + V[j]) > 0)
        on |= seg & (np.abs(d) < half)
        near = seg & (np.abs(d) < 3 * half) & (np.abs(d) >= half); side[near & (side == 0)] = np.sign(d[near & (side == 0)])
    return on, side
sets = [line_cells(V0)]
rng = np.random.default_rng(3)
for r in range(6): sets.append(line_cells(V0 @ Rotation.random(random_state=rng).as_matrix().T))
print("cells on seam", sets[0][0].sum(), "controls", [int(s[0].sum()) for s in sets[1:]])
valid_n = nbr >= 0; nb = np.where(valid_n, nbr, 0)

def stats(f, mask, on, side):
    c = np.where(on & mask)[0]
    nf = f[nb[c]]; ok = valid_n[c] & ~on[nb[c]] & mask[nb[c]]
    sp, sm = ok & (side[nb[c]] > 0), ok & (side[nb[c]] < 0)
    cnt = ok.sum(1); good = (sp.sum(1) > 0) & (sm.sum(1) > 0)
    mean_off = (nf * ok).sum(1) / np.maximum(cnt, 1)
    ridge = (f[c] - mean_off)[good]
    step = ((nf * sp).sum(1) / np.maximum(sp.sum(1), 1) - (nf * sm).sum(1) / np.maximum(sm.sum(1), 1))[good]
    return ridge.mean(), np.abs(ridge).mean(), np.abs(step).mean(), good.sum()

for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); land = d["field_land_mask"] > 0; allm = np.ones(N, bool)
    print(f"\n== world_{w}   (seam value / mean of 6 controls; 'ridge' = cell minus off-line neighbours, 'step' = one side minus the other)")
    todo = []
    for k in d.files:
        if not k.startswith("field_"): continue
        a = d[k]; name = k[6:]
        if name in ("flow_receiver", "nearest_boundary", "lake_id", "floor_river", "plate_id"): continue
        if a.ndim == 2:
            for i in range(a.shape[0]): todo.append((f"{name}[{i}]", a[i]))
        else: todo.append((name, a))
    for name, a in todo:
        f = a.astype(np.float64)
        if any(s in name for s in ("precip", "discharge", "drainage", "resource", "sediment", "ice_flux", "floor_", "river_width")): f = np.log10(np.maximum(f, 0) + 1)
        m = allm if any(s in name for s in ("temperature", "precip", "elevation", "uplift", "crust", "boundary", "subduction", "plate", "paleolat", "fossil")) else land
        m = m & np.isfinite(f); f = np.where(np.isfinite(f), f, 0)
        r = [stats(f, m, on, side) for on, side in sets]
        s, c = r[0], np.array(r[1:])
        cm, csd = c.mean(0), c.std(0) + 1e-12
        zr = (s[0] - cm[0]) / csd[0]; za = (s[1] - cm[1]) / csd[1]; zs = (s[2] - cm[2]) / csd[2]
        flag = "  <<<" if max(abs(zr), abs(za), abs(zs)) > 6 and (s[1] > 1.3 * cm[1] or s[2] > 1.3 * cm[2]) else ""
        print(f"{name:32s} ridge {s[0]:+.4g} (ctl {cm[0]:+.4g})  |ridge| x{s[1]/max(cm[1],1e-12):5.2f}  |step| x{s[2]/max(cm[2],1e-12):5.2f}  z {zr:+6.1f} {za:+6.1f} {zs:+6.1f} n={s[3]}{flag}", flush=True)
