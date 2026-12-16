"""Fit the share rules in `terrain/shares.py` to real land, and check them on unseen land.

Design Part 4, "Fitting the rules to real land". Twelve one-degree Copernicus GLO-30 tiles
are averaged to ~90 m and cut into model-sized hexagons by `terrain.realland.cut_tile`,
which also says what each hexagon truly holds (floor, gentle, steep, inside spread). Rivers
come from HydroRIVERS v10. The rules see only what Terrain knows of a cell: its mean
height, its neighbours' heights and its river flow. Eight tiles fit them; four check them.

Three separate fits with `scipy.optimize.least_squares`:

1. floor: `width_km`, `width_power`, `confine_m` by least squares, and the spill height
   `reach_m` by a scan (spill is all-or-nothing in height, so its cost is a staircase).
   Real floor comes from own rivers and spill together, so each tile's total floor is a
   residual as well as each hexagon's.
2. inside spread and profile: `profile_power` from the shape of the heights inside each
   hexagon (the mean standardised height of each fifth of its ground, lowest first), then
   `spread_gain` from inside spread against neighbour spread, in logs.
3. steep share: `steep_m`, `steep_power` from steep / (gentle + steep), using the inside
   spread the model would predict.

`river_length`, `reach_power`, `rain_gain` and `shore_km` stay as they are: these maps
cannot fit them. "Cold" is left out, as the maps have no temperature.

Run (the maps are never committed; pass their folders):

    .venv\\Scripts\\python.exe scripts\\fit_shares.py --dem C:\\Projects\\Data\\realland\\dem ^
        --rivers C:\\Projects\\Data\\realland\\rivers --world C:\\Projects\\Data\\world_42_e ^
        --cache <scratch folder> --write
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time
import types

import numpy as np
from scipy import optimize
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from terrain import realland, shares  # noqa: E402
from terrain.grid import R_EARTH_KM  # noqa: E402
from terrain.shares import ShareRules  # noqa: E402

HEX_KM = 9.81
RANKS = 5                    # fifths of a hexagon's ground, for the profile's shape
MIN_PROFILE_SPREAD_M = 5.0   # flatter hexagons say nothing about the profile's shape
FITTED = ("width_km", "width_power", "confine_m", "reach_m",
          "spread_gain", "profile_power", "steep_m", "steep_power")
NO_COLD_C = 1e9              # a warmest month so warm no ground is cold
NOTES: dict[str, str] = {}   # what the last fit could not settle

# name, Copernicus tile, HydroRIVERS region, fit or check, kind of land
TILES = (
    ("Kansas plains", "N40_00_W098_00", "na", "fit", "plains"),
    ("southern Germany hills", "N49_00_E009_00", "eu", "fit", "hills"),
    ("Swiss Alps", "N46_00_E007_00", "eu", "fit", "mountains"),
    ("Everest", "N27_00_E086_00", "as", "fit", "mountains"),
    ("Sahara (Tassili)", "N24_00_E010_00", "af", "fit", "desert"),
    ("Amazon near Manaus", "S04_00_W061_00", "sa", "fit", "floodplain"),
    ("lower Mississippi", "N31_00_W092_00", "na", "fit", "floodplain"),
    ("Sierra Nevada", "N37_00_W119_00", "na", "fit", "mountains"),
    ("Don steppe", "N51_00_E039_00", "eu", "check", "plains"),
    ("central Andes", "S33_00_W070_00", "sa", "check", "mountains"),
    ("Brahmaputra floodplain", "N24_00_E089_00", "as", "check", "floodplain"),
    ("Alice Springs desert hills", "S24_00_E133_00", "au", "check", "desert"),
)

PLAINS_BELOW_M = 500.0       # Step 5: plains and mountains by mean height, alike for both
MOUNTAINS_ABOVE_M = 1_500.0


@dataclasses.dataclass
class Tile:
    name: str
    cut: realland.CutTile
    ranks: np.ndarray | None     # (M, RANKS) mean standardised height of each fifth
    grid: object = dataclasses.field(default=None, repr=False)
    receiver: np.ndarray | None = dataclasses.field(default=None, repr=False)


# --------------------------------------------------------------------------------------
# Reading the maps
# --------------------------------------------------------------------------------------


def average_3x3(z, lat, lon):
    """Mean of each 3 x 3 block (~90 m from 30 m), NaN if any pixel is; with block centres."""
    z = np.asarray(z, dtype=np.float64)
    h, w = (z.shape[0] // 3) * 3, (z.shape[1] // 3) * 3
    z90 = z[:h, :w].reshape(h // 3, 3, w // 3, 3).mean(axis=(1, 3))
    return z90, np.asarray(lat)[1:h:3].astype(np.float64), np.asarray(lon)[1:w:3].astype(np.float64)


def read_dem(path):
    """A Copernicus tile at ~90 m: (z, lat, lon), rows north to south."""
    import rasterio

    with rasterio.open(path) as d:
        z = d.read(1).astype(np.float64)
        if d.nodata is not None:
            z[z == d.nodata] = np.nan
        t = d.transform
        lat = t.f + t.e * (np.arange(d.height) + 0.5)
        lon = t.c + t.a * (np.arange(d.width) + 0.5)
    return average_3x3(z, lat, lon)


def read_reaches(shp, box):
    """HydroRIVERS reaches touching `box` (lon0, lat0, lon1, lat1): (lonlat, km2, m3/s)."""
    import shapefile

    out = []
    with shapefile.Reader(str(shp)) as r:
        for sr in r.iterShapeRecords(fields=["UPLAND_SKM", "DIS_AV_CMS"], bbox=box):
            up, q = sr.record
            out.append((np.asarray(sr.shape.points, dtype=np.float64), float(up), float(q)))
    return out


def profile_ranks(z90, lat, lon, cut, hex_km=HEX_KM):
    """(M, RANKS): mean of (height - hexagon mean) / hexagon SD over each fifth of its ground.

    Heights as `cut_tile` takes them for the inside spread: sea as 0, missing left out.
    """
    lay = realland.hex_layout(lat, lon, hex_km)
    lab = lay.label.ravel()
    h = np.asarray(z90, dtype=np.float64).ravel()
    pick = np.isin(lab, cut.hex) & np.isfinite(h)
    lab, h = lab[pick], h[pick]
    order = np.lexsort((h, lab))
    lab, h = lab[order], h[order]
    m = len(lay.lat)
    n = np.bincount(lab, minlength=m)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    pos = np.arange(len(lab)) - start[lab]
    k = np.minimum((RANKS * (pos + 0.5) / n[lab]).astype(np.int64), RANKS - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(lab, weights=h, minlength=m) / n
        sd = np.sqrt(np.maximum(np.bincount(lab, weights=h * h, minlength=m) / n - mean ** 2, 0))
        std = (h - mean[lab]) / sd[lab]
        cnt = np.bincount(lab * RANKS + k, minlength=m * RANKS).reshape(m, RANKS)
        tot = np.bincount(lab * RANKS + k, weights=std, minlength=m * RANKS).reshape(m, RANKS)
        return (tot / cnt)[cut.hex]


# --------------------------------------------------------------------------------------
# The model's rules on hexagons
# --------------------------------------------------------------------------------------


def hex_grid(cut, hex_km=HEX_KM):
    """A grid-like view of a tile's hexagons for `shares.valley_floor`.

    Neighbours are the other kept hexagons whose centres lie within 1.2 hex spacings.
    """
    la, lo = np.radians(cut.lat), np.radians(cut.lon)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    m = len(la)
    nbr = np.full((m, 6), -1, dtype=np.int32)
    arc = np.zeros((m, 6), dtype=np.float32)
    fill = np.zeros(m, dtype=np.int64)
    for i, j in sorted(cKDTree(xyz * R_EARTH_KM).query_pairs(1.2 * hex_km)):
        d = 2.0 * R_EARTH_KM * math.asin(min(np.linalg.norm(xyz[i] - xyz[j]) / 2.0, 1.0))
        for a, b in ((i, j), (j, i)):
            if fill[a] >= 6:
                raise ValueError("more than six neighbours: not a hexagon lattice")
            nbr[a, fill[a]] = b
            arc[a, fill[a]] = d
            fill[a] += 1
    if (fill == 0).any():
        raise ValueError("a hexagon with no neighbours")
    s = hex_km / math.sqrt(3.0)
    return types.SimpleNamespace(
        cell_count=m, xyz=xyz, radius_km=R_EARTH_KM, neighbours=nbr, arc_dist=arc,
        area=np.full(m, 1.5 * math.sqrt(3.0) * s * s), edge_len=np.full((m, 6), s, np.float32),
        lat=np.asarray(cut.lat))


def _receivers(grid, z):
    """Each hexagon's lowest neighbour if lower than it, else itself."""
    nbr = grid.neighbours
    zn = np.where(nbr >= 0, z[np.maximum(nbr, 0)], np.inf)
    low = np.argmin(zn, axis=1)
    best = nbr[np.arange(len(z)), low]
    return np.where(zn[np.arange(len(z)), low] < z, best, np.arange(len(z))).astype(np.int64)


def _prepare(tile):
    if tile.grid is None:
        tile.grid = hex_grid(tile.cut)
        tile.receiver = _receivers(tile.grid, np.asarray(tile.cut.z, dtype=np.float64))


def floor_of(rules, tile):
    _prepare(tile)
    c = tile.cut
    m = len(c.z)
    share, _, _ = shares.valley_floor(
        tile.grid, c.z, np.ones(m, bool), np.zeros(m, bool), tile.receiver,
        np.asarray(c.flow_m3s, dtype=np.float64) / shares.KM3_PER_YR_TO_M3_PER_S, rules)
    return share


def predict(rules, tile):
    """What the rules say of each hexagon: floor, gentle, steep and inside spread (m)."""
    c = tile.cut
    floor = floor_of(rules, tile)
    gentle, steep, _ = shares.split_dry_ground(c.z, c.neighbour_spread_m, floor,
                                               np.full(len(c.z), NO_COLD_C), rules)
    inside = shares._inside_spread(np.asarray(c.z, dtype=np.float64), c.neighbour_spread_m, rules)
    return {"floor": floor, "gentle": gentle, "steep": steep, "inside": inside}


def _true(tile):
    c = tile.cut
    return np.stack([c.floor, c.gentle, c.steep])


def _wrong(pred, true):
    """Share of each hexagon in the wrong kind: half the summed differences."""
    return 0.5 * np.abs(pred - true).sum(axis=0)


def average_mix(tiles):
    t = np.concatenate([_true(x) for x in tiles], axis=1)
    return tuple(float(v) for v in t.mean(axis=1))


def score(rules, tiles, mix=None) -> dict:
    """How far the rules are from the tiles, every hexagon counted alike (they are equal area).

    wrong         share of the area in the wrong kind (floor, gentle, steep)
    mix_wrong     the same for the average mix everywhere: `mix`, else these tiles' own
    spread_error  median |predicted - true| / true inside spread (true > 0)
    floor_error   (predicted - true) / true total floor
    tiles         the same per tile, with the floor totals
    """
    mix = np.asarray(average_mix(tiles) if mix is None else mix, dtype=np.float64)[:, None]
    per, all_w, all_m, all_s, fp, ft = {}, [], [], [], 0.0, 0.0
    for t in tiles:
        p = predict(rules, t)
        true = _true(t)
        w = _wrong(np.stack([p["floor"], p["gentle"], p["steep"]]), true)
        wm = _wrong(np.broadcast_to(mix, true.shape), true)
        ti = np.asarray(t.cut.inside_spread_m, dtype=np.float64)
        ok = ti > 0
        se = np.abs(p["inside"][ok] - ti[ok]) / ti[ok]
        a, b = float(p["floor"].sum()), float(true[0].sum())
        per[t.name] = {"hexagons": int(len(w)), "wrong": float(w.mean()),
                       "mix_wrong": float(wm.mean()),
                       "spread_error": float(np.median(se)) if se.size else float("nan"),
                       "floor_true": b / len(w), "floor_pred": a / len(w),
                       "floor_error": (a - b) / b if b > 0 else float("nan")}
        all_w.append(w), all_m.append(wm), all_s.append(se)
        fp, ft = fp + a, ft + b
    se = np.concatenate(all_s)
    return {"wrong": float(np.concatenate(all_w).mean()),
            "mix_wrong": float(np.concatenate(all_m).mean()),
            "spread_error": float(np.median(se)) if se.size else float("nan"),
            "floor_error": (fp - ft) / ft if ft > 0 else float("nan"),
            "mix": [float(v) for v in mix[:, 0]], "tiles": per}


# --------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------


def _floor_rules(base, theta, reach):
    return dataclasses.replace(base, width_km=float(math.exp(theta[0])),
                               width_power=float(theta[1]),
                               confine_m=float(math.exp(theta[2])), reach_m=float(reach))


def _floor_residuals(theta, tiles, base, reach):
    out = []
    for t in tiles:
        f = floor_of(_floor_rules(base, theta, reach), t)
        out.append(f - t.cut.floor)
        out.append([math.sqrt(len(f)) * (f.mean() - float(np.mean(t.cut.floor)))])
    return np.concatenate(out)


def _floor_cost(theta, tiles, base, reach):
    return float(np.sum(_floor_residuals(theta, tiles, base, reach) ** 2))


def _scan_reach(theta, tiles, base, lo, hi, count):
    """The middle (in logs) of the lowest stretch of the cost over a log-spaced scan.

    Where the cost is the same all along the scan (no floor spills), `reach_m` is kept.
    """
    grid = np.geomspace(lo, hi, count)
    cost = np.array([_floor_cost(theta, tiles, base, r) for r in grid])
    best = cost.min()
    if cost.max() <= best * (1.0 + 1e-9) + 1e-12:
        NOTES["reach_m"] = "unconstrained: no floor spills at the fitted widths; kept"
        return float(base.reach_m), grid
    NOTES.pop("reach_m", None)
    at = np.flatnonzero(cost <= best * (1.0 + 1e-9) + 1e-12)
    run = at[:np.argmax(np.diff(np.append(at, at[-1] + 2)) > 1) + 1]   # first unbroken stretch
    return float(np.exp(np.log(grid[run]).mean())), grid


def _fit_floor(tiles, base):
    NOTES.clear()
    theta = np.array([math.log(base.width_km), base.width_power, math.log(base.confine_m)])
    reach = base.reach_m
    lsq = dict(bounds=([math.log(1e-3), 0.05, math.log(1.0)], [math.log(50.0), 1.5,
                                                                 math.log(1e5)]),
               x_scale=[0.5, 0.1, 0.5], diff_step=1e-3)
    for _ in range(3):
        theta = optimize.least_squares(_floor_residuals, theta, args=(tiles, base, reach),
                                       **lsq).x
        reach, grid = _scan_reach(theta, tiles, base, 0.1, 1_000.0, 49)
        step = grid[1] / grid[0]
        reach, _ = _scan_reach(theta, tiles, base, reach / step, reach * step, 41)
    theta = optimize.least_squares(_floor_residuals, theta, args=(tiles, base, reach), **lsq).x
    return _floor_rules(base, theta, reach)


def _fit_profile(tiles, base):
    rows = [t.ranks[np.asarray(t.cut.inside_spread_m) >= MIN_PROFILE_SPREAD_M]
            for t in tiles if t.ranks is not None]
    if not rows:
        return base
    ranks = np.concatenate(rows)
    ranks = ranks[np.isfinite(ranks).all(axis=1)]
    edges = np.linspace(0.0, 1.0, RANKS + 1)

    def res(x):
        return (shares.profile_mean(edges[:-1], edges[1:], math.exp(x[0]))[None, :]
                - ranks).ravel()

    x = optimize.least_squares(res, [math.log(base.profile_power)],
                               bounds=([math.log(0.1)], [math.log(20.0)])).x
    return dataclasses.replace(base, profile_power=float(math.exp(x[0])))


def _fit_spread(tiles, base):
    z = np.concatenate([t.cut.z for t in tiles])
    sp = np.concatenate([t.cut.neighbour_spread_m for t in tiles])
    ti = np.concatenate([t.cut.inside_spread_m for t in tiles])
    ok = (ti > 1.0) & (sp > 0.0)
    z, sp, ti = z[ok], sp[ok], ti[ok]

    def res(x):
        r = dataclasses.replace(base, spread_gain=float(math.exp(x[0])))
        return np.log(np.maximum(shares._inside_spread(z, sp, r), 1e-3)) - np.log(ti)

    x = optimize.least_squares(res, [math.log(base.spread_gain)]).x
    return dataclasses.replace(base, spread_gain=float(math.exp(x[0])))


def _fit_steep(tiles, base):
    z = np.concatenate([t.cut.z for t in tiles])
    sp = np.concatenate([t.cut.neighbour_spread_m for t in tiles])
    g = np.concatenate([t.cut.gentle for t in tiles])
    s = np.concatenate([t.cut.steep for t in tiles])
    rest = g + s
    ok = rest > 0.05
    inside = shares._inside_spread(z[ok], sp[ok], base)
    frac, w = s[ok] / rest[ok], np.sqrt(rest[ok])

    def res(x):
        k = 1.0 - np.exp(-(inside / math.exp(x[0])) ** math.exp(x[1]))
        return w * (k - frac)

    x = optimize.least_squares(res, [math.log(base.steep_m), math.log(base.steep_power)],
                               bounds=([math.log(1.0), math.log(0.1)],
                                       [math.log(1e5), math.log(10.0)])).x
    return dataclasses.replace(base, steep_m=float(math.exp(x[0])),
                               steep_power=float(math.exp(x[1])))


def fit(tiles, start: ShareRules | None = None) -> ShareRules:
    """Fit the floor, inside spread and profile, and steep rules, each on its own."""
    rules = start or ShareRules()
    rules = _fit_floor(tiles, rules)
    rules = _fit_profile(tiles, rules)
    rules = _fit_spread(tiles, rules)
    return _fit_steep(tiles, rules)


# --------------------------------------------------------------------------------------
# The real tiles
# --------------------------------------------------------------------------------------


def _shp(rivers_dir, region):
    return pathlib.Path(rivers_dir) / f"HydroRIVERS_v10_{region}_shp" / f"HydroRIVERS_v10_{region}.shp"


def _box(tile_id):
    ns, _, ew, _ = tile_id.split("_")              # e.g. N40_00_W098_00
    s = int(ns[1:]) * (1 if ns[0] == "N" else -1)
    w = int(ew[1:]) * (1 if ew[0] == "E" else -1)
    return (w, s, w + 1, s + 1)


def load_tile(name, tile_id, region, dem_dir, rivers_dir, cache=None, a_scale=1.0):
    """Cut one real tile, cached as an .npz when `cache` is a folder."""
    path = None
    if cache is not None:
        path = pathlib.Path(cache) / f"{tile_id}_a{a_scale:g}.npz"
        if path.exists():
            with np.load(path) as d:
                cut = realland.CutTile(**{f.name: d[f.name] for f in dataclasses.fields(
                    realland.CutTile)})
                return _drop_lonely(Tile(name, cut, d["ranks"]))
    z, lat, lon = read_dem(pathlib.Path(dem_dir) / f"Copernicus_DSM_COG_10_{tile_id}_DEM.tif")
    w, s, e, n = _box(tile_id)
    reaches = read_reaches(_shp(rivers_dir, region), (w - 0.01, s - 0.01, e + 0.01, n + 0.01))
    old = realland.FLOOR_REACH_A
    realland.FLOOR_REACH_A = old * a_scale
    try:
        cut = realland.cut_tile(z, lat, lon, reaches, HEX_KM)
    finally:
        realland.FLOOR_REACH_A = old
    ranks = profile_ranks(z, lat, lon, cut)
    if path is not None:
        np.savez(path, ranks=ranks, **dataclasses.asdict(cut))
    return _drop_lonely(Tile(name, cut, ranks))


def _drop_lonely(tile, hex_km=HEX_KM):
    """Hexagons with no kept neighbour cannot take part in the model's rules: drop them."""
    c = tile.cut
    la, lo = np.radians(c.lat), np.radians(c.lon)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    pairs = cKDTree(xyz * R_EARTH_KM).query_pairs(1.2 * hex_km, output_type="ndarray")
    keep = np.bincount(pairs.ravel(), minlength=len(la)) > 0
    if keep.all():
        return tile
    cut = realland.CutTile(**{f.name: getattr(c, f.name)[keep] for f in dataclasses.fields(c)})
    return Tile(tile.name, cut, None if tile.ranks is None else tile.ranks[keep])


def _pct(x):
    return f"{100.0 * x:6.1f}%"


def world_spread(world_dir):
    """Neighbour spread on a saved world's dry land: (spread, z)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from generate_world import load_world_grid

    grid = load_world_grid(world_dir)
    with np.load(pathlib.Path(world_dir) / "world.npz", allow_pickle=False) as d:
        z = d["field_elevation"].astype(np.float64)
        land = d["field_land_mask"].astype(bool)
        lake = d["field_lake_mask"].astype(bool)
    spread = shares.neighbour_spread_m(z, grid.neighbours)
    dry = land & ~lake
    return spread[dry], z[dry], float(grid.radius_km)


def _spread_rows(spread, z):
    out = {}
    for kind, sel in (("plains", z < PLAINS_BELOW_M), ("mountains", z > MOUNTAINS_ABOVE_M)):
        v = spread[sel]
        out[kind] = {"cells": int(v.size), "median": float(np.median(v)) if v.size else None,
                     "p90": float(np.percentile(v, 90)) if v.size else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dem", required=True, help="folder of the Copernicus tiles")
    ap.add_argument("--rivers", required=True, help="folder of the extracted HydroRIVERS")
    ap.add_argument("--world", help="a saved Earth-size world for Step 5")
    ap.add_argument("--cache", help="folder for cut tiles, so a rerun skips the cutting")
    ap.add_argument("--a-scan", action="store_true",
                    help="also cut with the floor allowance's `a` halved and doubled")
    ap.add_argument("--write", action="store_true", help="write terrain/share_rules.json")
    args = ap.parse_args()
    t0 = time.time()

    tiles = {"fit": [], "check": []}
    kinds = {}
    print("tile                          group  kind        hexagons  floor  gentle  steep  "
          "inside SD  nbr SD")
    for name, tid, region, group, kind in TILES:
        t = load_tile(name, tid, region, args.dem, args.rivers, args.cache)
        tiles[group].append(t)
        kinds[name] = kind
        c = t.cut
        print(f"{name:29s} {group:6s} {kind:10s} {len(c.z):8d} {_pct(c.floor.mean())} "
              f"{_pct(c.gentle.mean())} {_pct(c.steep.mean())} {np.median(c.inside_spread_m):8.0f} m "
              f"{np.median(c.neighbour_spread_m):5.0f} m")
    print(f"cut in {time.time() - t0:.0f} s")

    start = ShareRules()
    t1 = time.time()
    rules = fit(tiles["fit"], start)
    print(f"\nfitted in {time.time() - t1:.0f} s")
    for k in FITTED:
        print(f"  {k:14s} {getattr(start, k):10.4g} -> {getattr(rules, k):10.4g}  "
              f"{NOTES.get(k, '')}")

    mix = average_mix(tiles["fit"])
    s_fit = score(rules, tiles["fit"], mix)
    s_chk = score(rules, tiles["check"], mix)
    s_old = score(start, tiles["check"], mix)
    print(f"\naverage mix of the fit tiles: floor {mix[0]:.3f}, gentle {mix[1]:.3f}, "
          f"steep {mix[2]:.3f}")
    print("\nStep 4: tile                  wrong   mix wrong  inside SD err  floor true  "
          "floor pred  floor err")
    for label, s in (("fit", s_fit), ("check", s_chk)):
        for name, v in s["tiles"].items():
            print(f"  {label:5s} {name:27s} {_pct(v['wrong'])} {_pct(v['mix_wrong'])}   "
                  f"{_pct(v['spread_error'])}      {_pct(v['floor_true'])}  "
                  f"{_pct(v['floor_pred'])}  {_pct(v['floor_error'])}")
        print(f"  {label:5s} {'all':27s} {_pct(s['wrong'])} {_pct(s['mix_wrong'])}   "
              f"{_pct(s['spread_error'])}                            {_pct(s['floor_error'])}")
    cut_by = 1.0 - s_chk["wrong"] / s_chk["mix_wrong"]
    gate4 = {"less_wrong_than_mix": cut_by, "spread_error": s_chk["spread_error"],
             "floor_error": s_chk["floor_error"],
             "pass": bool(cut_by >= 1.0 / 3.0 and s_chk["spread_error"] <= 0.30
                          and abs(s_chk["floor_error"]) <= 0.25)}
    print(f"\n  unseen tiles: {cut_by:.1%} less area wrong than the mix (need >= 33.3%), "
          f"inside SD off {s_chk['spread_error']:.1%} (<= 30%), total floor off "
          f"{s_chk['floor_error']:+.1%} (within 25%)  -> {'PASS' if gate4['pass'] else 'FAIL'}")
    print(f"  provisional rules on the same tiles: {s_old['wrong']:.1%} wrong, inside SD off "
          f"{s_old['spread_error']:.1%}, total floor off {s_old['floor_error']:+.1%}")

    all_tiles = tiles["fit"] + tiles["check"]
    sp = np.concatenate([t.cut.neighbour_spread_m for t in all_tiles])
    zz = np.concatenate([t.cut.z for t in all_tiles])
    step5 = {"tiles": _spread_rows(sp, zz)}
    by_kind = {}
    for kind in ("plains", "mountains", "floodplain", "hills", "desert"):
        v = np.concatenate([t.cut.neighbour_spread_m for t in all_tiles if kinds[t.name] == kind])
        by_kind[kind] = {"cells": int(v.size), "median": float(np.median(v)),
                         "p90": float(np.percentile(v, 90))}
    step5["tiles_by_kind"] = by_kind
    if args.world:
        ws, wz, radius = world_spread(args.world)
        step5["world"] = _spread_rows(ws, wz)
        step5["world_name"] = pathlib.Path(args.world).name
        step5["world_radius_km"] = radius
        ok = True
        print(f"\nStep 5: neighbour spread (m), plains below {PLAINS_BELOW_M:.0f} m, mountains "
              f"above {MOUNTAINS_ABOVE_M:.0f} m mean height")
        print("  kind        source         cells  median    p90")
        for kind in ("plains", "mountains"):
            for src in ("tiles", "world"):
                v = step5[src][kind]
                print(f"  {kind:10s}  {src:12s} {v['cells']:7d} {v['median']:7.1f} {v['p90']:7.1f}")
            a, b = step5["world"][kind]["median"], step5["tiles"][kind]["median"]
            ok &= abs(a - b) <= 0.5 * b
            step5[f"{kind}_ratio"] = a / b
            print(f"  {kind:10s}  world / tiles median {a / b:.2f} (pass 0.5-1.5)")
        step5["pass"] = bool(ok)
        print(f"  -> {'PASS' if ok else 'FAIL'}")
        print("  tiles by chosen kind: " + ", ".join(
            f"{k} {v['median']:.0f}/{v['p90']:.0f}" for k, v in by_kind.items()))

    a_scan = None
    if args.a_scan:
        a_scan = {}
        print(f"\nNardi a = {realland.FLOOR_REACH_A:.4f} (5 m at 1,000 km^2): true floor share "
              "with a halved / as is / doubled")
        for (name, tid, region, group, kind), t in zip(TILES, all_tiles_in_order(tiles)):
            row = []
            for sc in (0.5, 1.0, 2.0):
                u = t if sc == 1.0 else load_tile(name, tid, region, args.dem, args.rivers,
                                                  args.cache, a_scale=sc)
                row.append(float(u.cut.floor.mean()))
            a_scan[name] = row
            print(f"  {name:29s} {_pct(row[0])} {_pct(row[1])} {_pct(row[2])}")

    if args.write:
        out = {
            "rules": dataclasses.asdict(rules),
            "fitted": list(FITTED),
            "kept": ["river_length", "reach_power", "shore_km", "rain_gain"],
            "notes": dict(NOTES),
            "fit_tiles": [{"name": n, "tile": f"Copernicus_DSM_COG_10_{i}_DEM", "kind": k}
                          for n, i, _, g, k in TILES if g == "fit"],
            "check_tiles": [{"name": n, "tile": f"Copernicus_DSM_COG_10_{i}_DEM", "kind": k}
                            for n, i, _, g, k in TILES if g == "check"],
            "rivers": "HydroRIVERS v10 (UPLAND_SKM, DIS_AV_CMS)",
            "hex_km": HEX_KM,
            "floor_reach_a": realland.FLOOR_REACH_A,
            "scores": {"wrong": s_chk["wrong"], "mix_wrong": s_chk["mix_wrong"],
                       "spread_error": s_chk["spread_error"],
                       "floor_error": s_chk["floor_error"], "mix": s_chk["mix"],
                       "check": s_chk["tiles"], "fit": s_fit["tiles"],
                       "fit_all": {k: s_fit[k] for k in ("wrong", "mix_wrong", "spread_error",
                                                         "floor_error")},
                       "gate_step4": gate4, "step5": step5},
        }
        if a_scan is not None:
            out["scores"]["a_scan"] = a_scan
        path = ROOT / "terrain" / "share_rules.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")
    print(f"done in {time.time() - t0:.0f} s")


def all_tiles_in_order(tiles):
    by = {t.name: t for t in tiles["fit"] + tiles["check"]}
    return [by[n] for n, *_ in TILES]


if __name__ == "__main__":
    main()
