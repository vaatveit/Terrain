"""Find long straight runs in the boundaries/contours of each layer, per cube face."""
import sys, os, json, numpy as np, numba as nb
from scipy import ndimage as ndi
F = 1024

@nb.njit(parallel=True, cache=True)
def runs(E, nang, lmin, gap):
    R = int(F * 0.71) + 2
    out = np.zeros((nang, 64, 5), np.float32)  # per angle: up to 64 best runs (len, x0,y0,x1,y1)
    cnt = np.zeros(nang, np.int32)
    for a in nb.prange(nang):
        th = np.pi * a / nang
        dx, dy = np.cos(th), np.sin(th)
        for rho in range(-R, R + 1):
            bx = F / 2 - rho * dy; by = F / 2 + rho * dx
            run = 0; miss = 0; sx = 0.0; sy = 0.0; ex = 0.0; ey = 0.0
            for t in range(-R, R + 2):
                x = int(np.floor(bx + t * dx)); y = int(np.floor(by + t * dy))
                hit = (0 <= x < F) and (0 <= y < F) and E[y, x] and t <= R
                if hit:
                    if run == 0: sx = bx + t * dx; sy = by + t * dy
                    run += 1 + miss; miss = 0; ex = bx + t * dx; ey = by + t * dy
                elif run > 0:
                    miss += 1
                    if miss > gap or t > R:
                        if run >= lmin:
                            k = cnt[a]
                            if k < 64:
                                cnt[a] += 1
                            else:
                                k = 0
                                for j in range(64):
                                    if out[a, j, 0] < out[a, k, 0]: k = j
                                if out[a, k, 0] >= run: k = -1
                            if k >= 0:
                                out[a, k, 0] = run; out[a, k, 1] = sx; out[a, k, 2] = sy; out[a, k, 3] = ex; out[a, k, 4] = ey
                        run = 0; miss = 0
    return out

def edges(lab):
    e = np.zeros(lab.shape, bool)
    e[:, :-1] |= lab[:, :-1] != lab[:, 1:]; e[:-1, :] |= lab[:-1, :] != lab[1:, :]
    return e

def levels(a, mask, n):
    v = a[mask]; v = v[np.isfinite(v)]
    if v.size == 0: return np.zeros(a.shape, np.int32)
    q = np.unique(np.percentile(v, np.linspace(0, 100, n + 1)[1:-1]))
    return np.where(mask, np.searchsorted(q, a) + 1, 0).astype(np.int32)

def to_xyz(f, x, y):
    u = (x + 0.5) / F * 2 - 1; v = -((y + 0.5) / F * 2 - 1)
    p = [(1, u, v), (-1, -u, v), (-u, 1, v), (u, -1, v), (-v, u, 1), (v, u, -1)][f]
    p = np.array(p, float); return p / np.linalg.norm(p)

CONT_LAND = ["slope", "sediment_m", "floor_width_m", "floor_height_m", "wetness_index"] + [f"band_height{i}" for i in range(4)]
CONT_ALL = ["temperature_c", "precipitation_mm"] + [f"temp_s{i}" for i in range(4)] + [f"precip_s{i}" for i in range(4)]
CATS = ["biome", "koppen", "rock", "soil", "wetland", "salt_flat", "glacier", "lake_mask", "endorheic", "zone_code0", "zone_code1", "zone_code2"]
INPUTS = ["plate_id", "boundary_type", "nearest_boundary", "craton", "is_continental", "margin_class", "overriding_plate", "fossil_overriding"]
INPUT_CONT = ["uplift", "crust_thickness", "boundary_dist_km", "boundary_stress", "subduction", "foreland", "plate_advance",
              "fossil_belt_dist_km", "fossil_rift_dist_km", "fossil_subduction", "paleolatitude_100myr_deg"]

def label_maps(raw):
    land = raw["land"]
    z = raw["elevation"]
    yield "elevation_land", levels(z, land, 12)
    yield "elevation_sea", levels(z, ~land, 8)
    yield "coast", land.astype(np.int32)
    for k in CONT_LAND: yield k, levels(raw[k], land, 8)
    for k in CONT_ALL: yield k, levels(raw[k], np.ones_like(land), 12)
    for k in CATS: yield k, raw[k].astype(np.int32)
    for k in raw.files:
        if k.startswith("resource_") or k.startswith("share_"):
            a = raw[k].astype(np.float64); yield k, levels(a, land & (a > 0), 4)
    for k in INPUTS: yield "in:" + k, raw[k].astype(np.int32)
    for k in INPUT_CONT: yield "in:" + k, levels(raw[k], np.ones_like(land), 10)

def main(w, lmin=70):
    raw = np.load(f"img/world_{w}/raw.npz")
    res = []
    for name, lab in label_maps(raw):
        for f in range(6):
            e = edges(lab[f]); dens = e.mean()
            E = ndi.binary_dilation(e, structure=np.ones((3, 3), bool))
            E[:2] = E[-2:] = False; E[:, :2] = E[:, -2:] = False
            o = runs(E, 360, lmin, 2).reshape(-1, 5); o = o[o[:, 0] > 0]; o = o[np.argsort(-o[:, 0])]
            keep = []
            for r in o:
                mx, my = (r[1] + r[3]) / 2, (r[2] + r[4]) / 2
                if all(np.hypot(mx - (k[1] + k[3]) / 2, my - (k[2] + k[4]) / 2) > 25 for k in keep):
                    keep.append(r)
                if len(keep) >= 8: break
            for r in keep:
                km = float(np.arccos(np.clip(to_xyz(f, r[1], r[2]) @ to_xyz(f, r[3], r[4]), -1, 1)) * 6371)
                # local edge density around the run (texture => chance alignments)
                x0, x1 = int(min(r[1], r[3])), int(max(r[1], r[3])) + 1; y0, y1 = int(min(r[2], r[4])), int(max(r[2], r[4])) + 1
                res.append(dict(layer=name, face=f, px=int(r[0]), km=round(km), p0=[int(r[1]), int(r[2])], p1=[int(r[3]), int(r[4])],
                                dens=round(float(E[max(y0-5,0):y1+5, max(x0-5,0):x1+5].mean()), 3)))
        best = max([r["px"] for r in res if r["layer"] == name], default=0)
        print(f"{w:>4} {name:28s} longest {best:4d} px", flush=True)
    json.dump(res, open(f"runs_{w}.json", "w"))

if __name__ == "__main__":
    for w in sys.argv[1:]: main(w)
