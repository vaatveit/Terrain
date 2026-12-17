"""Fit the share rules in `terrain/shares.py` to real land, and check them on held-back land.

Design Part 4, "Fitting the rules to real land". One-degree Copernicus GLO-30 tiles are
averaged to ~90 m and cut into model-sized hexagons by `terrain.realland.cut_tile`, which
also says what each hexagon truly holds (floor, gentle, steep, inside spread). Rivers come
from HydroRIVERS v10. The rules see only what Terrain knows of a cell: its mean height, its
neighbours' heights, its river flow and its drainage area.

The tiles: the 12 of Task 10 and the 40 drawn by scripts/draw_tiles.py, listed in
scripts/realland_tiles.json. 32 fit the rules (the 12 old ones and 20 new); 20 are held back
in their own folder and are read only by `check`, once the fitted rules are committed.

Fitting, every tile weighted alike however many hexagons it holds:

1. floor: `width_km`, `width_power`, `confine_m` by least squares, and the spill height
   `reach_m` by a scan (spill is all-or-nothing in height, so its cost is a staircase). Each
   hexagon's floor and each tile's total floor are residuals. The chosen form sizes floors
   by drainage area alone (`floor_by="area"`, so `width_km` and `reach_m` are per km^2);
   FLOOR_FORMS lists the others.
2. inside spread and profile: `profile_power` from the shape of the heights inside each
   hexagon (the mean standardised height of each fifth of its ground, lowest first), then
   `spread_gain` and `spread_floor_m` from inside spread against neighbour spread, in logs;
   SPREAD_FORMS lists the other forms tried.
3. steep share: `steep_m`, `steep_power` from steep / (gentle + steep), using the inside
   spread the model would predict.

`river_length`, `reach_power`, `rain_gain` and `shore_km` stay as they are. "Cold" is left
out, as the maps have no temperature.

Run (the maps are never committed; pass their folders):

    .venv\\Scripts\\python.exe scripts\\fit_shares.py fit --dem C:\\Projects\\Data\\realland\\dem ^
        --rivers C:\\Projects\\Data\\realland\\rivers --cache <scratch folder> --write
    .venv\\Scripts\\python.exe scripts\\fit_shares.py check --dem ... --holdout ^
        C:\\Projects\\Data\\realland\\dem_holdout --rivers ... --world C:\\Projects\\Data\\world_42_e ^
        --cache <scratch folder> --write
    .venv\\Scripts\\python.exe scripts\\fit_shares.py table --dem ... --rivers ... ^
        --cache <scratch folder> --write

`table` writes scripts/share_floor_tiles.json: the fit tiles' true floor by class of
neighbour spread and drainage area, which scripts/check_earth.py compares a world's floor
with like for like, without reading the maps.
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
HEX_KM2 = 1.5 * math.sqrt(3.0) * (HEX_KM / math.sqrt(3.0)) ** 2
RANKS = 5                    # fifths of a hexagon's ground, for the profile's shape
MIN_PROFILE_SPREAD_M = 5.0   # flatter hexagons say nothing about the profile's shape
NO_COLD_C = 1e9              # a warmest month so warm no ground is cold
NOTES: dict[str, str] = {}   # what the last fit could not settle
TILE_LIST = ROOT / "scripts" / "realland_tiles.json"
RULES_PATH = ROOT / "terrain" / "share_rules.json"
TABLE_PATH = ROOT / "scripts" / "share_floor_tiles.json"
# Classes for the floor table, as scripts/check_earth.py reads them: class k holds
# edges[k] <= value < edges[k + 1], the end classes everything beyond.
TABLE_SPREAD_EDGES_M = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 1e12)
TABLE_DRAINAGE_EDGES_KM2 = (0.0, 300.0, 1_000.0, 3_000.0, 10_000.0, 100_000.0, 1e12)
TABLE_MIN_HEXAGONS = 5       # a class with fewer says too little to compare with
CACHE_VERSION = "b1"         # bump when the measure changes

# The forms tried for each rule; FORMS[...][0] is the one chosen (see task-10b-report).
FLOOR_FORMS = {             # free numbers besides `reach_m`; settings held fixed
    # Drainage area alone sizes every floor (km^2 in place of m3/s).
    "area": (("width_km", "width_power", "confine_m"), {"floor_by": "area"}),
    # The river's own flow.
    "flow": (("width_km", "width_power", "confine_m"), {"floor_by": "flow"}),
    # The larger of the flow and least_flow (m3/s per km^2) x the area.
    "flow_or_area": (("width_km", "width_power", "confine_m", "least_flow"),
                     {"floor_by": "flow_or_area"}),
}
SPREAD_FORMS = {
    "power_floor": ("spread_gain", "spread_power", "spread_floor_m"),
    "gain": ("spread_gain",),
    "power": ("spread_gain", "spread_power"),
    "floor": ("spread_gain", "spread_floor_m"),
}
FLOOR_FORM = "area"
SPREAD_FORM = "floor"


def fitted_names(floor_form=None, spread_form=None):
    return (FLOOR_FORMS[floor_form or FLOOR_FORM][0] + ("reach_m", "profile_power")
            + SPREAD_FORMS[spread_form or SPREAD_FORM] + ("steep_m", "steep_power"))


FITTED = fitted_names()

# Bounds: name -> (in logs, low, high).
BOUNDS = {
    "width_km": (True, 1e-4, 100.0), "width_power": (False, 0.0, 1.5),
    "confine_m": (True, 0.1, 1e5), "least_flow": (True, 1e-7, 1.0),
    "spread_gain": (True, 1e-2, 1e2), "spread_power": (False, 0.05, 2.0),
    "spread_floor_m": (False, 0.0, 300.0),
    "steep_m": (True, 1.0, 1e5), "steep_power": (True, 0.1, 10.0),
}

# The 12 tiles of Task 10: name, Copernicus tile, HydroRIVERS region, kind of land.
OLD_TILES = (
    ("Kansas plains", "N40_00_W098_00", "na", "plains"),
    ("southern Germany hills", "N49_00_E009_00", "eu", "hills"),
    ("Swiss Alps", "N46_00_E007_00", "eu", "mountains"),
    ("Everest", "N27_00_E086_00", "as", "mountains"),
    ("Sahara (Tassili)", "N24_00_E010_00", "af", "desert"),
    ("Amazon near Manaus", "S04_00_W061_00", "sa", "floodplain"),
    ("lower Mississippi", "N31_00_W092_00", "na", "floodplain"),
    ("Sierra Nevada", "N37_00_W119_00", "na", "mountains"),
    ("Don steppe", "N51_00_E039_00", "eu", "plains"),
    ("central Andes", "S33_00_W070_00", "sa", "mountains"),
    ("Brahmaputra floodplain", "N24_00_E089_00", "as", "floodplain"),
    ("Alice Springs desert hills", "S24_00_E133_00", "au", "desert"),
)

PLAINS_BELOW_M = 500.0       # Task 10 Step 5: plains and mountains by mean height
MOUNTAINS_ABOVE_M = 1_500.0
# Hexagons by landform, from their true inside spread. Local relief over ~10 km is about
# 4x the SD; Hammond-style classes put plains under ~90 m of relief and mountains over
# ~300 m. Fixed before the held-back tiles were read.
LANDFORM_SD_M = (22.0, 75.0)
# Land by side of the continent (draw_tiles.py, by river catchment area), for Part 4.
SIDE_SHARE = {"west": 0.21, "interior": 0.57, "east": 0.20}
WORLD_LAT = (-56.0, 60.0)
PCTS = (10, 25, 50, 75, 90)


@dataclasses.dataclass
class Tile:
    name: str
    cut: realland.CutTile
    ranks: np.ndarray | None     # (M, RANKS) mean standardised height of each fifth
    grid: object = dataclasses.field(default=None, repr=False)
    receiver: np.ndarray | None = dataclasses.field(default=None, repr=False)
    meta: dict = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------------------
# The tile list
# --------------------------------------------------------------------------------------


def _tile_id(short):
    """'N06W011' -> 'N06_00_W011_00'."""
    return f"{short[:3]}_00_{short[3:]}_00"


def tile_list(path=TILE_LIST):
    """Every tile: name, tile (Copernicus id), region, use (fit / check), group (old, land,
    river), side, coastal, wind, belt, kind."""
    out = [dict(name=n, tile=t, region=r, use="fit", group="old", side="-", coastal=None,
                wind="-", belt="-", kind=k) for n, t, r, k in OLD_TILES]
    for r in json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["rows"]:
        out.append(dict(name=f"{r['tile']} {r['group']}", tile=_tile_id(r["tile"]),
                        region=r["region"], use=r["use"], group=r["group"], side=r["side"],
                        coastal=bool(r["coastal"]), wind=r["wind"], belt=r["belt"],
                        kind=r["group"], note=r.get("note", "")))
    return out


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

    Cells are the kept hexagons first, then the rim (`cut.rim_*`: hexagons cut by the
    window's edge or over 5% sea), so every kept hexagon sees its true neighbours, sea
    included. Neighbours are the cells whose centres lie within 1.2 hex spacings. Also
    gives each cell's mean height `z`, `dry` (land the floor may cover), `flow_m3s` and
    `drainage_km2` (the largest mapped reach area, at least the hexagon's own).
    """
    lat, lon = np.asarray(cut.lat, float), np.asarray(cut.lon, float)
    z = np.asarray(cut.z, float)
    dry = np.ones(len(lat), bool)
    q = np.asarray(cut.flow_m3s, float)
    up = (np.zeros(len(lat)) if cut.upstream_km2 is None
          else np.asarray(cut.upstream_km2, float))
    if cut.rim_lat is not None and len(cut.rim_lat):
        lat = np.concatenate([lat, cut.rim_lat])
        lon = np.concatenate([lon, cut.rim_lon])
        z = np.concatenate([z, cut.rim_z])
        dry = np.concatenate([dry, cut.rim_land])
        q = np.concatenate([q, cut.rim_flow_m3s])
        up = np.concatenate([up, cut.rim_upstream_km2])
    la, lo = np.radians(lat), np.radians(lon)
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
    if (fill[:len(cut.lat)] == 0).any():
        raise ValueError("a hexagon with no neighbours")
    s = hex_km / math.sqrt(3.0)
    return types.SimpleNamespace(
        cell_count=m, xyz=xyz, radius_km=R_EARTH_KM, neighbours=nbr, arc_dist=arc,
        area=np.full(m, 1.5 * math.sqrt(3.0) * s * s), edge_len=np.full((m, 6), s, np.float32),
        lat=lat, z=z, dry=dry, flow_m3s=q, drainage_km2=np.maximum(up, HEX_KM2),
        kept=len(cut.lat))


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
        tile.receiver = _receivers(tile.grid, tile.grid.z)


def floor_of(rules, tile):
    """The model's floor on the kept hexagons."""
    _prepare(tile)
    g = tile.grid
    share, _, _ = shares.valley_floor(
        g, g.z, g.dry, np.zeros(g.cell_count, bool), tile.receiver,
        g.flow_m3s / shares.KM3_PER_YR_TO_M3_PER_S, rules, drainage_km2=g.drainage_km2)
    return share[:g.kept]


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


def tile_parts(pred, tile, mix):
    """Per-hexagon pieces of the score for one tile, from predictions `pred`."""
    true = _true(tile)
    mix = np.asarray(mix, dtype=np.float64)[:, None]
    w = _wrong(np.stack([pred["floor"], pred["gentle"], pred["steep"]]), true)
    wm = _wrong(np.broadcast_to(mix, true.shape), true)
    ti = np.asarray(tile.cut.inside_spread_m, dtype=np.float64)
    ok = ti > 0
    se = np.full(len(ti), np.nan)
    se[ok] = np.abs(pred["inside"][ok] - ti[ok]) / ti[ok]
    return {"wrong": w, "mix_wrong": wm, "spread_err": se, "floor_pred": pred["floor"],
            "floor_true": true[0]}


def combine(parts) -> dict:
    """Gate numbers from per-tile parts, every hexagon counted alike (they are equal area).

    wrong         share of the area in the wrong kind (floor, gentle, steep)
    mix_wrong     the same for the average mix everywhere
    less_wrong    1 - wrong / mix_wrong
    spread_error  median |predicted - true| / true inside spread (true > 0)
    floor_error   (predicted - true) / true total floor
    """
    if not parts:
        return {}
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    se = cat["spread_err"][np.isfinite(cat["spread_err"])]
    w, wm = float(cat["wrong"].mean()), float(cat["mix_wrong"].mean())
    fp, ft = float(cat["floor_pred"].sum()), float(cat["floor_true"].sum())
    return {"hexagons": int(cat["wrong"].size), "wrong": w, "mix_wrong": wm,
            "less_wrong": 1.0 - w / wm if wm > 0 else float("nan"),
            "spread_error": float(np.median(se)) if se.size else float("nan"),
            "floor_true": ft / cat["wrong"].size, "floor_pred": fp / cat["wrong"].size,
            "floor_error": (fp - ft) / ft if ft > 0 else float("nan")}


def score(rules, tiles, mix=None) -> dict:
    """How far the rules are from the tiles: `combine` over all, and per tile under "tiles"."""
    mix = average_mix(tiles) if mix is None else mix
    parts = {t.name: tile_parts(predict(rules, t), t, mix) for t in tiles}
    out = combine(list(parts.values()))
    out["mix"] = [float(v) for v in mix]
    out["tiles"] = {k: combine([v]) for k, v in parts.items()}
    return out


# --------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------


def _to_x(rules, names):
    return np.array([math.log(getattr(rules, n)) if BOUNDS[n][0] else getattr(rules, n)
                     for n in names])


def _from_x(base, names, x):
    return dataclasses.replace(base, **{n: float(math.exp(v) if BOUNDS[n][0] else v)
                                        for n, v in zip(names, x)})


def _lsq(res, base, names, **kw):
    lo = [math.log(BOUNDS[n][1]) if BOUNDS[n][0] else BOUNDS[n][1] for n in names]
    hi = [math.log(BOUNDS[n][2]) if BOUNDS[n][0] else BOUNDS[n][2] for n in names]
    x0 = np.clip(_to_x(base, names), np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    x = optimize.least_squares(lambda x: res(_from_x(base, names, x)), x0, bounds=(lo, hi),
                               **kw).x
    return _from_x(base, names, x)


def _floor_residuals(rules, tiles):
    out = []
    for t in tiles:
        f = floor_of(rules, t)
        w = 1.0 / math.sqrt(len(f))                       # every tile weighs alike
        out.append(w * (f - t.cut.floor))
        out.append([f.mean() - float(np.mean(t.cut.floor))])
    return np.concatenate(out)


def _floor_cost(rules, tiles):
    return float(np.sum(_floor_residuals(rules, tiles) ** 2))


REACH_SCAN = (0.01, 1_000.0)
REACH_START_M = 0.631        # realland.FLOOR_REACH_A, as written in terrain/share_rules.json


def _scan_reach(rules, tiles, lo, hi, count):
    """`reach_m` from a log-spaced scan of the cost: (reach, scan, lowest stretch).

    The current `reach_m` is kept where it lies in the first unbroken stretch of lowest cost
    (spill is all-or-nothing in height, so the cost is a staircase with flat treads), else
    the middle of that stretch in logs.
    """
    grid = np.geomspace(lo, hi, count)
    cost = np.array([_floor_cost(dataclasses.replace(rules, reach_m=float(r)), tiles)
                     for r in grid])
    best = cost.min()
    at = np.flatnonzero(cost <= best * (1.0 + 1e-9) + 1e-12)
    run = at[:np.argmax(np.diff(np.append(at, at[-1] + 2)) > 1) + 1]   # first unbroken stretch
    stretch = (float(grid[run[0]]), float(grid[run[-1]]))
    if stretch[0] / (1.0 + 1e-9) <= rules.reach_m <= stretch[1] * (1.0 + 1e-9):
        return float(rules.reach_m), grid, stretch
    return float(np.exp(np.log(grid[run]).mean())), grid, stretch


def fit_floor(tiles, base, form=None, rounds=3):
    names, fixed = FLOOR_FORMS[form or FLOOR_FORM]
    rules = dataclasses.replace(base, **fixed)
    if "least_flow" in names and rules.least_flow <= 0.0:
        rules = dataclasses.replace(rules, least_flow=1e-3)
    lsq = dict(x_scale=0.3, diff_step=1e-3)
    for _ in range(rounds):
        rules = _lsq(lambda r: _floor_residuals(r, tiles), rules, names, **lsq)
        reach, grid, _ = _scan_reach(rules, tiles, *REACH_SCAN, 25)
        step = grid[1] / grid[0]
        reach, _, _ = _scan_reach(dataclasses.replace(rules, reach_m=reach), tiles,
                                  reach / step, reach * step, 15)
        rules = dataclasses.replace(rules, reach_m=reach)
    rules = _lsq(lambda r: _floor_residuals(r, tiles), rules, names, **lsq)
    _, grid, (lo, hi) = _scan_reach(rules, tiles, *REACH_SCAN, 25)
    if lo <= grid[0] and hi >= grid[-1]:
        NOTES["reach_m"] = "unconstrained: no floor spills at the fitted widths; kept"
    elif hi >= grid[-1]:
        NOTES["reach_m"] = (f"bounded below only: every value from {lo:.2g} m up fits the same "
                            "(spill is limited by width, not height); kept where it lay")
    elif lo <= grid[0]:
        NOTES["reach_m"] = "at the low end of the scan: any spill makes the floors worse"
    else:
        NOTES.pop("reach_m", None)
    return rules


def fit_profile(tiles, base):
    rows, wts = [], []
    for t in tiles:
        if t.ranks is None:
            continue
        r = t.ranks[np.asarray(t.cut.inside_spread_m) >= MIN_PROFILE_SPREAD_M]
        r = r[np.isfinite(r).all(axis=1)]
        if len(r):
            rows.append(r)
            wts.append(np.full(len(r), 1.0 / math.sqrt(len(r))))
    if not rows:
        return base
    ranks, w = np.concatenate(rows), np.concatenate(wts)[:, None]
    edges = np.linspace(0.0, 1.0, RANKS + 1)

    def res(x):
        return (w * (shares.profile_mean(edges[:-1], edges[1:], math.exp(x[0]))[None, :]
                     - ranks)).ravel()

    x = optimize.least_squares(res, [math.log(base.profile_power)],
                               bounds=([math.log(0.1)], [math.log(20.0)])).x
    return dataclasses.replace(base, profile_power=float(math.exp(x[0])))


def _spread_data(tiles):
    out = []
    for t in tiles:
        z, sp = np.asarray(t.cut.z, float), np.asarray(t.cut.neighbour_spread_m, float)
        ti = np.asarray(t.cut.inside_spread_m, float)
        ok = (ti > 1.0) & (sp > 0.0)
        out.append((z[ok], sp[ok], ti[ok], np.full(ok.sum(), 1.0 / math.sqrt(max(ok.sum(), 1)))))
    return [np.concatenate(v) for v in zip(*out)]


def fit_spread(tiles, base, form=None):
    names = SPREAD_FORMS[form or SPREAD_FORM]
    rules = base
    for n in ("spread_power", "spread_floor_m"):
        if n not in names:
            rules = dataclasses.replace(rules, **{n: ShareRules.__dataclass_fields__[n].default})
    z, sp, ti, w = _spread_data(tiles)

    def res(r):
        return w * (np.log(np.maximum(shares._inside_spread(z, sp, r), 1e-3)) - np.log(ti))

    return _lsq(res, rules, names)


def fit_steep(tiles, base):
    z, sp, frac, w = [], [], [], []
    for t in tiles:
        rest = t.cut.gentle + t.cut.steep
        ok = rest > 0.05
        z.append(t.cut.z[ok]), sp.append(t.cut.neighbour_spread_m[ok])
        frac.append(t.cut.steep[ok] / rest[ok])
        w.append(np.sqrt(rest[ok]) / math.sqrt(max(ok.sum(), 1)))
    z, sp, frac, w = (np.concatenate(v) for v in (z, sp, frac, w))
    inside = shares._inside_spread(z, sp, base)

    def res(r):
        k = 1.0 - np.exp(-(inside / r.steep_m) ** r.steep_power)
        return w * (k - frac)

    return _lsq(res, base, ("steep_m", "steep_power"))


def fit(tiles, start: ShareRules | None = None, floor_form=None, spread_form=None,
        rounds=3) -> ShareRules:
    """Fit the floor, profile, inside spread and steep rules, each on its own."""
    NOTES.clear()
    rules = start or ShareRules()
    rules = fit_floor(tiles, rules, floor_form, rounds)
    rules = fit_profile(tiles, rules)
    rules = fit_spread(tiles, rules, spread_form)
    return fit_steep(tiles, rules)


def leave_one_out(tiles, rules, floor_form=None, spread_form=None, mix=None):
    """Fit on all tiles but one and predict that one, for each tile in turn.

    Returns (gate numbers over the left-out predictions, per-tile numbers, per-tile fitted
    rules). The fits start from `rules` (the fit on all tiles) to save time.
    """
    mix = average_mix(tiles) if mix is None else mix
    parts, per, fits = [], {}, {}
    for i, t in enumerate(tiles):
        rest = tiles[:i] + tiles[i + 1:]
        r = fit(rest, rules, floor_form, spread_form, rounds=1)
        p = tile_parts(predict(r, t), t, mix)
        parts.append(p)
        per[t.name] = combine([p])
        fits[t.name] = r
    return combine(parts), per, fits


def movers(rules, fits, names, limit=0.20):
    """Tiles whose leaving out moves a fitted number by more than `limit`."""
    out = {}
    for tile, r in fits.items():
        moved = {}
        for n in names:
            a, b = getattr(rules, n), getattr(r, n)
            if abs(a) > 1e-12 and abs(b - a) / abs(a) > limit:
                moved[n] = [a, b]
        if moved:
            out[tile] = moved
    return out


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


def load_tile(meta, dem_dir, rivers_dir, cache=None):
    """Cut one real tile, cached as an .npz when `cache` is a folder."""
    tile_id = meta["tile"]
    path = None
    if cache is not None:
        path = pathlib.Path(cache) / f"{tile_id}_{CACHE_VERSION}.npz"
        if path.exists():
            with np.load(path) as d:
                cut = realland.CutTile(**{f.name: d[f.name] for f in dataclasses.fields(
                    realland.CutTile)})
                return _drop_lonely(Tile(meta["name"], cut, d["ranks"], meta=meta))
    z, lat, lon = read_dem(pathlib.Path(dem_dir) / f"Copernicus_DSM_COG_10_{tile_id}_DEM.tif")
    w, s, e, n = _box(tile_id)
    reaches = read_reaches(_shp(rivers_dir, meta["region"]),
                           (w - 0.01, s - 0.01, e + 0.01, n + 0.01))
    cut = realland.cut_tile(z, lat, lon, reaches, HEX_KM)
    ranks = profile_ranks(z, lat, lon, cut)
    if path is not None:
        np.savez(path, ranks=ranks, **dataclasses.asdict(cut))
    return _drop_lonely(Tile(meta["name"], cut, ranks, meta=meta))


def _drop_lonely(tile, hex_km=HEX_KM):
    """Hexagons with no kept neighbour cannot take part in the model's rules: drop them."""
    c = tile.cut
    la, lo = np.radians(c.lat), np.radians(c.lon)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    pairs = cKDTree(xyz * R_EARTH_KM).query_pairs(1.2 * hex_km, output_type="ndarray")
    keep = np.bincount(pairs.ravel(), minlength=len(la)) > 0
    if keep.all():
        return tile
    cut = dataclasses.replace(c, **{f: getattr(c, f)[keep] for f in realland.CutTile.MAIN
                                    if getattr(c, f) is not None})
    return Tile(tile.name, cut, None if tile.ranks is None else tile.ranks[keep], meta=tile.meta)


def load_tiles(metas, dem_dir, rivers_dir, cache=None):
    out = []
    for m in metas:
        t0 = time.time()
        out.append(load_tile(m, dem_dir, rivers_dir, cache))
        c = out[-1].cut
        print(f"  {m['name']:28s} {m['use']:5s} {len(c.z):4d} hexagons  floor "
              f"{c.floor.mean():6.1%} gentle {c.gentle.mean():6.1%} steep {c.steep.mean():6.1%}"
              f"  inside SD {np.median(c.inside_spread_m):6.0f} m  nbr SD "
              f"{np.median(c.neighbour_spread_m):5.0f} m  ({time.time() - t0:.0f} s)", flush=True)
    return out


def _pct(x):
    return f"{100.0 * x:6.1f}%"


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------


def floor_anchor(tiles):
    """Area-weighted floor on the random land tiles, split at 1,000 km^2 (Part 1)."""
    land = [t for t in tiles if t.meta.get("group") == "land"]
    if not land:
        return {}
    f = np.concatenate([t.cut.floor for t in land])
    big = np.concatenate([t.cut.floor_big for t in land])
    out = {"tiles": len(land), "hexagons": int(f.size), "floor": float(f.mean()),
           "floor_big": float(big.mean()), "floor_small": float((f - big).mean())}
    w = _side_weights(land)
    if w is not None:
        out["floor_by_side_weight"] = float((w * f).sum() / w.sum())
        out["floor_big_by_side_weight"] = float((w * big).sum() / w.sum())
    return out


def _side_weights(tiles):
    """Per-hexagon weights: land share of the tile's side / tiles on that side / hexagons."""
    sides = [t.meta.get("side") for t in tiles]
    if any(s not in SIDE_SHARE for s in sides):
        return None
    total = sum(SIDE_SHARE.values())
    count = {s: sides.count(s) for s in SIDE_SHARE}
    return np.concatenate([np.full(len(t.cut.z), SIDE_SHARE[s] / total / count[s] / len(t.cut.z))
                           for t, s in zip(tiles, sides)])


def _wpct(v, w, q):
    o = np.argsort(v)
    v, c = v[o], np.cumsum(w[o])
    c = (c - 0.5 * w[o]) / c[-1]
    return [float(np.interp(p / 100.0, c, v)) for p in q]


def landform(inside_m):
    a, b = LANDFORM_SD_M
    s = np.asarray(inside_m, float)
    return np.where(s < a, "plains", np.where(s <= b, "hills", "mountains"))


def form_comparison(fit_tiles, rules_all, floor_forms, spread_forms, mix):
    """Leave-one-tile-out numbers for each rule form."""
    out = {"floor": {}, "spread": {}}
    for f in floor_forms:
        t0 = time.time()
        r = fit(fit_tiles, ShareRules(), f, SPREAD_FORM)
        all_score = score(r, fit_tiles, mix)
        g, per, fits = leave_one_out(fit_tiles, r, f, SPREAD_FORM, mix)
        names = FLOOR_FORMS[f][0] + ("reach_m",)
        out["floor"][f] = {"numbers": {n: getattr(r, n) for n in names},
                           "in_sample": {k: all_score[k] for k in ("wrong", "floor_error")},
                           "leave_one_out": g, "per_tile": per,
                           "movers": movers(r, fits, names)}
        print(f"  floor form {f:13s} LOTO wrong {g['wrong']:.3f} (mix {g['mix_wrong']:.3f}), "
              f"floor {g['floor_error']:+.1%}; numbers "
              + ", ".join(f"{n} {getattr(r, n):.4g}" for n in names)
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    for f in spread_forms:
        names = SPREAD_FORMS[f]
        r = fit_spread(fit_tiles, rules_all, f)
        errs, per, fits = [], {}, {}
        for i, t in enumerate(fit_tiles):
            ri = fit_spread(fit_tiles[:i] + fit_tiles[i + 1:], r, f)
            ti = np.asarray(t.cut.inside_spread_m, float)
            ok = ti > 0
            e = np.abs(shares._inside_spread(t.cut.z, t.cut.neighbour_spread_m, ri)[ok]
                       - ti[ok]) / ti[ok]
            errs.append(e)
            per[t.name] = float(np.median(e))
            fits[t.name] = ri
        pooled = float(np.median(np.concatenate(errs)))
        out["spread"][f] = {"numbers": {n: getattr(r, n) for n in names},
                            "leave_one_out_median": pooled,
                            "leave_one_out_tile_median": float(np.median(list(per.values()))),
                            "per_tile": per, "movers": movers(r, fits, names)}
        print(f"  spread form {f:12s} LOTO median error {pooled:.1%} (tile median "
              f"{np.median(list(per.values())):.1%}); "
              + ", ".join(f"{n} {getattr(r, n):.4g}" for n in names), flush=True)
    return out


def world_spread(world_dir, rules):
    """Neighbour spread on a saved world's dry land between WORLD_LAT: (spread, z, inside)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from generate_world import load_world_grid

    grid = load_world_grid(world_dir)
    with np.load(pathlib.Path(world_dir) / "world.npz", allow_pickle=False) as d:
        z = d["field_elevation"].astype(np.float64)
        land = d["field_land_mask"].astype(bool)
        lake = d["field_lake_mask"].astype(bool)
    spread = shares.neighbour_spread_m(z, grid.neighbours)
    lat = np.asarray(grid.lat, float)
    dry = land & ~lake & (lat >= WORLD_LAT[0]) & (lat <= WORLD_LAT[1])
    inside = shares._inside_spread(z[dry], spread[dry], rules)
    return spread[dry], z[dry], inside, float(grid.radius_km)


def _spread_rows(spread, z):
    out = {}
    for kind, sel in (("plains", z < PLAINS_BELOW_M), ("mountains", z > MOUNTAINS_ABOVE_M)):
        v = spread[sel]
        out[kind] = {"cells": int(v.size), "median": float(np.median(v)) if v.size else None,
                     "p90": float(np.percentile(v, 90)) if v.size else None}
    return out


def part4(all_tiles, rules, world_dir):
    """Is the model's land like real land? Task 10's Step 5, then whole distributions on the
    30 random land tiles weighted by side, against the world between 56 S and 60 N."""
    out = {}
    sp = np.concatenate([t.cut.neighbour_spread_m for t in all_tiles])
    zz = np.concatenate([t.cut.z for t in all_tiles])
    out["step5_tiles"] = _spread_rows(sp, zz)
    land = [t for t in all_tiles if t.meta.get("group") == "land"]
    w = _side_weights(land)
    lsp = np.concatenate([t.cut.neighbour_spread_m for t in land])
    lin = np.concatenate([t.cut.inside_spread_m for t in land])
    lz = np.concatenate([t.cut.z for t in land])
    out["land_tiles"] = len(land)
    out["tiles_pct"] = dict(zip(map(str, PCTS), _wpct(lsp, w, PCTS)))
    out["tiles_pct_unweighted"] = dict(zip(map(str, PCTS), np.percentile(lsp, PCTS).tolist()))
    lf = landform(lin)
    out["tiles_landform"] = {k: float(w[lf == k].sum() / w.sum())
                             for k in ("plains", "hills", "mountains")}
    for kind, sel in (("below_500m", lz < PLAINS_BELOW_M), ("above_1500m", lz > MOUNTAINS_ABOVE_M)):
        if sel.any():
            out[f"tiles_pct_{kind}"] = dict(zip(map(str, PCTS), _wpct(lsp[sel], w[sel], PCTS)))
    if world_dir:
        ws, wz, winside, radius = world_spread(world_dir, rules)
        out["world"] = pathlib.Path(world_dir).name
        out["world_radius_km"] = radius
        out["world_cells"] = int(ws.size)
        out["step5_world"] = _spread_rows(ws, wz)
        out["world_pct"] = dict(zip(map(str, PCTS), np.percentile(ws, PCTS).tolist()))
        wl = landform(winside)
        out["world_landform_from_rule"] = {k: float((wl == k).mean())
                                           for k in ("plains", "hills", "mountains")}
        for kind, sel in (("below_500m", wz < PLAINS_BELOW_M),
                          ("above_1500m", wz > MOUNTAINS_ABOVE_M)):
            out[f"world_pct_{kind}"] = dict(zip(map(str, PCTS),
                                                np.percentile(ws[sel], PCTS).tolist()))
        out["ratio_pct"] = {k: out["world_pct"][k] / out["tiles_pct"][k] for k in out["tiles_pct"]}
        st = {}
        for kind in ("plains", "mountains"):
            a, b = out["step5_world"][kind]["median"], out["step5_tiles"][kind]["median"]
            st[kind] = a / b
        out["step5_ratio"] = st
        out["step5_pass"] = bool(all(0.5 <= v <= 1.5 for v in st.values()))
    return out


def bootstrap(parts_by_tile, draws=2000, seed=1):
    """5th-95th percentile of each gate number over tiles drawn with replacement."""
    rng = np.random.default_rng(seed)
    names = list(parts_by_tile)
    vals = {k: [] for k in ("less_wrong", "spread_error", "floor_error")}
    for _ in range(draws):
        pick = rng.integers(0, len(names), len(names))
        c = combine([parts_by_tile[names[i]] for i in pick])
        for k in vals:
            vals[k].append(c[k])
    return {k: [float(np.nanpercentile(v, 5)), float(np.nanpercentile(v, 95))]
            for k, v in vals.items()}


def breakdown(parts_by_tile, tiles):
    """The check's numbers by side, wind, coast, group and landform."""
    by = {t.name: t for t in tiles}
    out = {}
    for key in ("side", "wind", "coastal", "group"):
        out[key] = {}
        for val in sorted({str(t.meta.get(key)) for t in tiles}):
            sel = [p for n, p in parts_by_tile.items() if str(by[n].meta.get(key)) == val]
            out[key][val] = dict(combine(sel), tiles=len(sel))
    out["landform"] = {}
    for kind in ("plains", "hills", "mountains"):
        sel = []
        for n, p in parts_by_tile.items():
            m = landform(by[n].cut.inside_spread_m) == kind
            if m.any():
                sel.append({k: v[m] for k, v in p.items()})
        out["landform"][kind] = dict(combine(sel), tiles=len(sel))
    return out


def _print_gate(label, g):
    print(f"  {label:28s} {g['hexagons']:5d} hex  wrong {_pct(g['wrong'])}  mix "
          f"{_pct(g['mix_wrong'])}  less {_pct(g['less_wrong'])}  inside off "
          f"{_pct(g['spread_error'])}  floor {_pct(g['floor_true'])} -> {_pct(g['floor_pred'])}"
          f" ({g['floor_error']:+.1%})")


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def run_fit(args):
    t0 = time.time()
    metas = [m for m in tile_list() if m["use"] == "fit"]
    print(f"cutting {len(metas)} fit tiles")
    tiles = load_tiles(metas, args.dem, args.rivers, args.cache)
    print(f"cut in {time.time() - t0:.0f} s")

    anchor = floor_anchor(tiles)
    print(f"\nfloor on the {anchor['tiles']} random land fit tiles: {anchor['floor']:.1%} "
          f"({anchor['floor_big']:.1%} from rivers of 1,000 km^2 or more, "
          f"{anchor['floor_small']:.1%} from smaller ones)")

    # Started at the measure's own reach, which the scan keeps: it cannot choose one
    # (every value from 0.46 m up fits the same), and ShareRules()'s 2 is a placeholder.
    start = dataclasses.replace(ShareRules(), reach_m=REACH_START_M)
    t1 = time.time()
    rules = fit(tiles, start)
    notes = dict(NOTES)
    print(f"\nfitted in {time.time() - t1:.0f} s")
    for k in FITTED:
        print(f"  {k:14s} {getattr(start, k):10.4g} -> {getattr(rules, k):10.4g}  "
              f"{notes.get(k, '')}")
    mix = average_mix(tiles)
    s_fit = score(rules, tiles, mix)
    print("\nin sample:")
    for name, v in s_fit["tiles"].items():
        _print_gate(name, v)
    _print_gate("all fit tiles", s_fit)

    forms = None
    if args.forms:
        print("\nforms, leave one tile out:")
        forms = form_comparison(tiles, rules, list(FLOOR_FORMS), list(SPREAD_FORMS), mix)
    print("\nleave one tile out, chosen forms:")
    loto, per, fits = leave_one_out(tiles, rules, mix=mix)
    for name, v in per.items():
        _print_gate(name, v)
    _print_gate("all, left out", loto)
    moved = movers(rules, fits, FITTED)
    for tile, m in moved.items():
        print(f"  leaving out {tile} moves " + ", ".join(
            f"{k} {a:.4g} -> {b:.4g}" for k, (a, b) in m.items()))

    if args.write:
        out = {
            "rules": dataclasses.asdict(rules),
            "fitted": list(FITTED),
            "kept": ["river_length", "reach_power", "shore_km", "rain_gain"],
            "forms": {"floor": FLOOR_FORM, "spread": SPREAD_FORM},
            "notes": notes,
            "fit_tiles": [{k: m[k] for k in ("name", "tile", "kind", "side", "coastal", "wind")}
                          for m in metas],
            "check_tiles": [{k: m[k] for k in ("name", "tile", "kind", "side", "coastal", "wind")}
                            for m in tile_list() if m["use"] == "check"],
            "rivers": "HydroRIVERS v10 (UPLAND_SKM, DIS_AV_CMS)",
            "hex_km": HEX_KM,
            "measure": {"floor_reach_a_km2": realland.FLOOR_REACH_A,
                        "floor_reach_power": realland.FLOOR_REACH_POWER,
                        "floor_slope_smooth_px": realland.FLOOR_SLOPE_SMOOTH_PX,
                        "floor_slope_smooth": realland.FLOOR_SLOPE_SMOOTH,
                        "judged_against": "every channel downstream"},
            "scores": {"mix": mix, "fit": s_fit["tiles"],
                       "fit_all": {k: s_fit[k] for k in ("wrong", "mix_wrong", "less_wrong",
                                                         "spread_error", "floor_error")},
                       "leave_one_out": loto, "leave_one_out_tiles": per,
                       "leave_one_out_movers": moved, "floor_anchor": anchor},
        }
        if forms is not None:      # per-tile numbers left out to keep the file small
            out["scores"]["forms"] = {kind: {f: {k: v for k, v in d.items() if k != "per_tile"}
                                             for f, d in fs.items()}
                                      for kind, fs in forms.items()}
        RULES_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {RULES_PATH}")
    print(f"done in {time.time() - t0:.0f} s")


def floor_table(tiles) -> dict:
    """The tiles' true floor by class of neighbour spread and drainage area (the hexagon's
    largest mapped reach area, at least its own, as the model sees it), all hexagons pooled."""
    spread, drain, floor = [], [], []
    for t in tiles:
        _prepare(t)
        spread.append(np.asarray(t.cut.neighbour_spread_m, float))
        drain.append(np.asarray(t.grid.drainage_km2[:t.grid.kept], float))
        floor.append(np.asarray(t.cut.floor, float))
    spread, drain, floor = (np.concatenate(x) for x in (spread, drain, floor))
    i = np.searchsorted(np.asarray(TABLE_SPREAD_EDGES_M)[1:-1], spread, side="right")
    j = np.searchsorted(np.asarray(TABLE_DRAINAGE_EDGES_KM2)[1:-1], drain, side="right")
    shape = (len(TABLE_SPREAD_EDGES_M) - 1, len(TABLE_DRAINAGE_EDGES_KM2) - 1)
    count = np.zeros(shape, dtype=np.int64)
    total = np.zeros(shape)
    np.add.at(count, (i, j), 1)
    np.add.at(total, (i, j), floor)
    mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    return {"spread_edges_m": list(TABLE_SPREAD_EDGES_M),
            "drainage_edges_km2": list(TABLE_DRAINAGE_EDGES_KM2),
            "floor": mean.round(6).tolist(), "hexagons": count.tolist(),
            "min_hexagons": TABLE_MIN_HEXAGONS,
            "tiles": [t.name for t in tiles],
            "floor_all": float(floor.mean()),
            "measure": {"floor_reach_a_km2": realland.FLOOR_REACH_A,
                        "floor_reach_power": realland.FLOOR_REACH_POWER,
                        "judged_against": "every channel downstream"},
            "made_by": "scripts/fit_shares.py table (the 32 fit tiles; the held-back ones are "
                       "not read)"}


def run_table(args):
    metas = [m for m in tile_list() if m["use"] == "fit"]
    tiles = load_tiles(metas, args.dem, args.rivers, args.cache)
    table = floor_table(tiles)
    print(f"{len(tiles)} tiles, {np.sum(table['hexagons'])} hexagons, floor "
          f"{table['floor_all']:.1%}")
    print("  floor (hexagons), rows by neighbour spread from, m; columns by drainage area "
          "from, km^2: " + " ".join(f"{e:g}" for e in TABLE_DRAINAGE_EDGES_KM2[:-1]))
    for k, e in enumerate(TABLE_SPREAD_EDGES_M[:-1]):
        print(f"  {e:5.0f}  " + " ".join(f"{f:6.1%} ({h:3d})" for f, h in
                                         zip(table["floor"][k], table["hexagons"][k])))
    if args.write:
        TABLE_PATH.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {TABLE_PATH}")


def run_check(args):
    """Once, after the rules are committed: the held-back tiles, the gate and Part 4."""
    t0 = time.time()
    data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    if "check" in data["scores"]:
        raise SystemExit("the check has been run already: it is run once")
    rules = ShareRules.fitted(RULES_PATH)
    mix = data["scores"]["mix"]
    fit_metas = [m for m in tile_list() if m["use"] == "fit"]
    chk_metas = [m for m in tile_list() if m["use"] == "check"]
    fit_tiles = load_tiles(fit_metas, args.dem, args.rivers, args.cache)
    print(f"cutting {len(chk_metas)} held-back tiles")
    chk = load_tiles(chk_metas, args.holdout, args.rivers, args.cache)

    parts = {t.name: tile_parts(predict(rules, t), t, mix) for t in chk}
    g = combine(list(parts.values()))
    ci = bootstrap(parts)
    gate = {"less_wrong_than_mix": g["less_wrong"], "spread_error": g["spread_error"],
            "floor_error": g["floor_error"],
            "pass": bool(g["less_wrong"] >= 1.0 / 3.0 and g["spread_error"] <= 0.30
                         and abs(g["floor_error"]) <= 0.25),
            "range_5_95": ci}
    print("\nheld-back tiles:")
    per = {}
    for name, p in parts.items():
        per[name] = combine([p])
        _print_gate(name, per[name])
    _print_gate("all held back", g)
    print(f"\n  {g['less_wrong']:.1%} less area wrong than the mix (need >= 33.3%; 5-95% "
          f"{ci['less_wrong'][0]:.1%} to {ci['less_wrong'][1]:.1%}), inside SD off "
          f"{g['spread_error']:.1%} (<= 30%; {ci['spread_error'][0]:.1%} to "
          f"{ci['spread_error'][1]:.1%}), total floor {g['floor_error']:+.1%} (within 25%; "
          f"{ci['floor_error'][0]:+.1%} to {ci['floor_error'][1]:+.1%})  -> "
          f"{'PASS' if gate['pass'] else 'FAIL'}")
    br = breakdown(parts, chk)
    for key, groups in br.items():
        print(f"\n  by {key}:")
        for val, v in groups.items():
            if v:
                _print_gate(f"{val} ({v['tiles']} tiles)", v)
    p4 = part4(fit_tiles + chk, rules, args.world)
    print("\nPart 4:", json.dumps(p4, indent=1))
    if args.write:
        data["scores"]["check"] = {"all": g, "tiles": per, "gate": gate, "breakdown": br,
                                   "anchor_all_land": floor_anchor(fit_tiles + chk)}
        data["scores"]["part4"] = p4
        RULES_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {RULES_PATH}")
    print(f"done in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("fit", "check", "table"))
    ap.add_argument("--dem", required=True, help="folder of the fit tiles")
    ap.add_argument("--holdout", help="folder of the held-back tiles (check only)")
    ap.add_argument("--rivers", required=True, help="folder of the extracted HydroRIVERS")
    ap.add_argument("--world", help="a saved Earth-size world for Part 4 (check only)")
    ap.add_argument("--cache", help="folder for cut tiles, so a rerun skips the cutting")
    ap.add_argument("--forms", action="store_true", help="compare rule forms (fit only)")
    ap.add_argument("--write", action="store_true",
                    help="write terrain/share_rules.json (table: scripts/share_floor_tiles.json)")
    args = ap.parse_args()
    if args.command == "fit":
        run_fit(args)
    elif args.command == "table":
        run_table(args)
    else:
        if not args.holdout:
            raise SystemExit("check needs --holdout")
        run_check(args)


if __name__ == "__main__":
    main()
