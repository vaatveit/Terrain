import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Does a field step across the straight 'nearest plate edge' wedge lines? For neighbour pairs whose nearest
boundary cells are far apart (a wedge line), compare |step| with the same cell's other neighbour pairs."""
import sys, numpy as np
G = np.load(ROOT + "/data/grid_n785_r64927m.npz")
xyz = G["xyz"].astype(np.float32); nbr = G["neighbours"]; N = len(xyz); sp = 1.209055 / 785
ok_n = nbr >= 0; nb = np.where(ok_n, nbr, 0)
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); land = d["field_land_mask"] > 0
    nbd = d["field_nearest_boundary"]; pl = d["field_plate_id"]
    bx = xyz[np.maximum(nbd, 0)]
    gap = np.linalg.norm(bx[:, None, :] - bx[nb], axis=2) / sp           # in cells
    same = ok_n & (pl[:, None] == pl[nb]) & (nbd[:, None] >= 0) & (nbd[nb] >= 0)
    print(f"\n== world_{w}  wedge lines: neighbour pairs on one plate whose nearest plate-edge points are >30 cells apart")
    todo = []
    for k in d.files:
        if not k.startswith("field_"): continue
        a = d[k]; name = k[6:]
        if name in ("flow_receiver", "nearest_boundary", "lake_id", "floor_river", "plate_id", "land_mask"): continue
        if a.ndim == 2:
            for i in range(a.shape[0]): todo.append((f"{name}[{i}]", a[i]))
        else: todo.append((name, a))
    for name, a in todo:
        f = a.astype(np.float64); cat = a.dtype.kind in "iu" and not ("resource" in name or "share" in name or "zone_share" in name)
        if any(s in name for s in ("precip", "discharge", "drainage", "resource", "sediment", "ice_flux", "floor_", "river_width", "share")): f = np.log10(np.maximum(f, 0) + 1)
        sea_ok = any(s in name for s in ("temperature", "precip", "elevation", "uplift", "crust", "boundary", "subduction", "plate", "paleolat", "fossil"))
        for scope, m in (("land", land), ("sea", ~land)) if sea_ok else (("land", land),):
            m = m & np.isfinite(f); g = np.where(np.isfinite(f), f, 0)
            pair = same & m[:, None] & m[nb]
            dif = (g[:, None] != g[nb]).astype(np.float64) if cat else np.abs(g[:, None] - g[nb])
            wd = pair & (gap > 30); ct = pair & (gap < 3)
            rows = wd.any(1) & ct.any(1)
            a_w = (dif * wd)[rows].sum(1) / wd[rows].sum(1); a_c = (dif * ct)[rows].sum(1) / ct[rows].sum(1)
            mw, mc = a_w.mean(), a_c.mean()
            # share of wedge-line cells where the step across the wedge is the biggest step around the cell
            ratio = mw / mc if mc > 0 else float("nan")
            flag = "  <<<" if ratio > 1.5 else ("  <" if ratio > 1.2 else "")
            print(f"{name:30s} {scope:4s} step on wedge {mw:10.4g}  beside it {mc:10.4g}  x{ratio:6.2f}  n={int(rows.sum())}{flag}", flush=True)
