import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
"""Cube-map (gnomonic) renders of every layer of a world. Great circles are straight lines on each face."""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps

F = 1024
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = ROOT + "/data/grid_n785_r64927m.npz"

def face_dirs():
    t = (np.arange(F) + 0.5) / F * 2 - 1
    u, v = np.meshgrid(t, -t)
    one = np.ones_like(u)
    faces = [(one, u, v), (-one, -u, v), (-u, one, v), (u, -one, v), (-v, u, one), (v, u, -one)]
    out = []
    for x, y, z in faces:
        p = np.stack([x, y, z], -1); p /= np.linalg.norm(p, axis=-1, keepdims=True); out.append(p)
    return np.stack(out)  # 6,F,F,3

def nearest_index():
    path = os.path.join(HERE, f"cube_idx_{F}.npy")
    if os.path.exists(path): return np.load(path)
    xyz = np.load(GRID)["xyz"]
    idx = cKDTree(xyz).query(face_dirs().reshape(-1, 3), workers=-1)[1].astype(np.int32).reshape(6, F, F)
    np.save(path, idx); return idx

def sheet(faces_rgb):  # 6,F,F,3 uint8 -> 3x2 sheet
    top = np.concatenate(list(faces_rgb[:3]), 1); bot = np.concatenate(list(faces_rgb[3:]), 1)
    return np.concatenate([top, bot], 0)

def cont(a, mask=None, cmap="viridis", log=False, lo=1, hi=99):
    a = a.astype(np.float64)
    if log: a = np.log10(np.maximum(a, 0) + 1.0)
    sel = a[mask] if mask is not None else a
    sel = sel[np.isfinite(sel)]
    if sel.size == 0: sel = np.array([0, 1.0])
    l, h = np.percentile(sel, [lo, hi]); h = h if h > l else l + 1e-9
    rgb = (colormaps[cmap](np.clip((a - l) / (h - l), 0, 1))[..., :3] * 255).astype(np.uint8)
    if mask is not None: rgb[~mask] = (12, 20, 40)
    return rgb

def cat(a):
    rng = np.random.default_rng(7)
    pal = rng.integers(40, 255, size=(int(a.max()) + 2 if a.max() < 70000 else 70000, 3)).astype(np.uint8)
    return pal[a.astype(np.int64) % len(pal)]

def shade(z):
    out = np.empty(z.shape, np.float32)
    for f in range(6):
        gy, gx = np.gradient(z[f].astype(np.float64))
        n = np.hypot(gx, gy); s = np.percentile(n, 99) + 1e-9
        gx, gy = gx / s * 2.5, gy / s * 2.5
        out[f] = np.clip((1 + gx - gy) / np.sqrt(1 + gx**2 + gy**2) / 1.6, 0, 1)
    return out

def main(world):
    name = os.path.basename(world.rstrip("/\\"))
    out = os.path.join(HERE, "img", name); os.makedirs(out, exist_ok=True)
    idx = nearest_index()
    d = np.load(os.path.join(world, "world.npz"))
    g = lambda k: d["field_" + k]
    land = g("land_mask")[idx] > 0
    save = lambda n, rgb: Image.fromarray(sheet(rgb)).save(os.path.join(out, n + ".png"))
    raw = {}
    z = g("elevation")[idx]; raw["elevation"] = z
    sh = shade(z)
    base = np.where(land[..., None], colormaps["gist_earth"](np.clip(0.35 + z / (np.percentile(z[land], 99.9)) * 0.6, 0, 1))[..., :3],
                    colormaps["Blues_r"](np.clip(z / z.min(), 0, 1) * 0.8)[..., :3])
    save("elevation", (np.clip(base * (0.45 + 0.9 * sh[..., None]), 0, 1) * 255).astype(np.uint8))
    save("elevation_shade", (np.repeat(sh[..., None], 3, -1) * 255).astype(np.uint8))
    for k, kw in [("slope", dict(log=False, hi=99.5)), ("uplift", {}), ("temperature_c", dict(cmap="turbo")),
                  ("precipitation_mm", dict(log=True, cmap="YlGnBu")), ("sediment_m", dict(log=True)),
                  ("crust_thickness", {}), ("wetness_index", {}), ("boundary_dist_km", {}),
                  ("boundary_stress", {}), ("subduction", {}), ("foreland", {}), ("plate_advance", {}),
                  ("fossil_belt_dist_km", {}), ("fossil_rift_dist_km", {}), ("fossil_subduction", {}),
                  ("paleolatitude_100myr_deg", {}), ("floor_width_m", dict(log=True)), ("floor_height_m", dict(log=True))]:
        a = g(k)[idx]; raw[k] = a
        m = None if k in ("temperature_c", "precipitation_mm", "uplift", "crust_thickness", "boundary_dist_km", "boundary_stress", "subduction", "plate_advance") else land
        save(k, cont(a, m, **kw))
    for s in range(4):
        a = d["field_temperature_season_c"][s][idx]; raw[f"temp_s{s}"] = a; save(f"temp_s{s}", cont(a, None, cmap="turbo"))
        a = d["field_precipitation_season_mm"][s][idx]; raw[f"precip_s{s}"] = a; save(f"precip_s{s}", cont(a, None, log=True, cmap="YlGnBu"))
    for k in ["biome", "koppen", "rock", "soil", "plate_id", "boundary_type", "margin_class", "craton", "overriding_plate",
              "fossil_overriding", "is_continental", "wetland", "salt_flat", "glacier", "lake_mask", "endorheic", "nearest_boundary"]:
        a = g(k)[idx]; raw[k] = a; save(k, cat(a.astype(np.int64) - int(a.min())))
    for k in [f for f in d.files if f.startswith("field_resource_") or f.startswith("field_share_")]:
        k = k[6:]; a = g(k)[idx]; raw[k] = a
        save(k, cont(a, land, log=True, cmap="inferno", lo=0, hi=99.7))
    for i in range(3):
        a = d["field_zone_code"][i][idx]; raw[f"zone_code{i}"] = a; save(f"zone_code{i}", cat(a.astype(np.int64) - int(a.min())))
    for i in range(4):
        a = d["field_band_height_m"][i][idx]; raw[f"band_height{i}"] = a; save(f"band_height{i}", cont(a, land))
    np.savez(os.path.join(out, "raw.npz"), land=land, **raw)
    print("done", name, len(raw))

if __name__ == "__main__":
    for w in sys.argv[1:]: main(w)
