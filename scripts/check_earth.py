"""An Earth-size world against the targets of the Earth-scale design.

Every numeric row of the targets table in
docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md, with its bounds, plus how
the erosion loop ended. Rows that rest on the land shares inside each cell print "not yet"
on a world that has none, unless `--compute-shares` makes them from the world's saved
fields (read only; the time and peak memory are printed). `--baseline` names the
small-planet world made with the same seed and settings (a `_v3` world), and adds the
land-share row and each resource's coverage against it, which passes between half and
twice. The run time is not in the world's files,
so it is passed in from the generation log with `--minutes`.

How each is measured, as in spikes/earth_rain.py where that script has the same row:

    highest peak, mean and SD of land height    over land, mean and SD weighted by area
    total river flow                            runoff (hydrology.runoff_mm) x area, over land
    largest river                               largest discharge on land
    land cells with a river                     share of land cells with a river width
    neighbours whose rain differs 2x or more    share of land-land edges
    wettest 1% gets at least                    99th percentile of land cells' rain
    dry climates                                Koppen B, share of land area
    starting land > 100 m below the sea         recorded by generate_world for Earth worlds
    land share against the small planet's       land share minus the baseline's, of the globe
    floor of rivers draining >= 1,000 km^2      as the real 5-8% was measured: a cell's floor
                                                counts if its floor height is within
                                                0.631 x A^0.3 m above the floor height of a
                                                cell on its own flow path, itself included,
                                                draining A >= 1,000 km^2; share of dry land
    all valley floor against the tiles          the world's floor over the fitted tiles' true
                                                floor in the same classes of neighbour spread
                                                and drainage area, weighted by the world's
                                                own mix (dry land 56 S to 60 N); the tiles'
                                                table is scripts/share_floor_tiles.json
    rainfall check                              land median / land mean of the year's rain

Also reported, not judged: how straight rivers run on the grid (`metrics.river_paths`, on
cells draining 50 cells or more), beside real rivers (HydroRIVERS) laid on the same grid;
total floor, the floor with enough water to farm, and of mountain cells (neighbour spread >= 300 m,
dry land) the share with some floor and with more than a fifth floor. "Dry land" is land
that is not lake, where the shares live.

Reported, not judged: neighbour spread (`shares.neighbour_spread_m`, the SD of height over
a cell and its neighbours) at the 10th to 90th percentiles, on dry land between 56 S and
60 N, for all of it, under 500 m and over 1,500 m, beside the same on real land.

Reported, not judged: temperature by latitude, the annual mean and the warmest and coldest
month (koppen.monthly_from_seasons of the saved seasons) on dry land under 300 m by 10-degree
band, beside CRU CL 2.0 on real land under 300 m (REAL_LOWLAND_C, committed here, so the
check needs no climate files); the share of land whose warmest month is under 10 C, beside
CRU's 7.8%; and the Koppen groups A to E as shares of land.

Run:  .venv\\Scripts\\python.exe scripts\\check_earth.py data/world_42_f
      .venv\\Scripts\\python.exe scripts\\check_earth.py data/world_42_f
            --baseline C:\\Projects\\Data\\world_42_v3 --minutes 64
"""

import argparse
import dataclasses
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from numba import njit  # noqa: E402

from terrain import climate, export, hydrology, koppen, metrics, realland, shares  # noqa: E402

INF = math.inf

# The design's targets table, row by row, as (low, high). "At most" has a low of 0, since
# none of those can go below it.
TARGETS: dict[str, tuple[float, float]] = {
    "peak_m": (6000.0, 10000.0),
    "mean_land_m": (400.0, 1000.0),
    "sd_land_m": (500.0, 1000.0),
    "total_flow_km3_yr": (30000.0, 60000.0),
    "largest_river_km3_yr": (1000.0, 10000.0),
    "river_cell_share": (0.10, 0.25),
    "rain_jump_share": (0.0, 0.05),
    "wettest1_mm": (0.0, 7000.0),
    "koppen_b_share": (0.20, 0.40),
    "sunk_start_land_share": (0.0, 0.01),
    "land_share_change": (-0.03, 0.03),           # within 3 points
    "big_river_floor_share": (0.05, 0.08),
    "floor_vs_tiles": (0.75, 1.25),               # within a quarter of the fitted tiles
    "rain_anchor_ratio": (climate.MIN_ANCHOR_RATIO, INF),   # the rainfall check passes
    "run_minutes": (0.0, 120.0),                  # about 60, never over 120
}

LABELS = {
    "peak_m": "highest peak, m",
    "mean_land_m": "mean land height, m",
    "sd_land_m": "spread of land heights (SD), m",
    "total_flow_km3_yr": "total river flow, km3/yr",
    "largest_river_km3_yr": "largest river, km3/yr",
    "river_cell_share": "land cells with a river",
    "rain_jump_share": "neighbours whose rain differs 2x or more",
    "wettest1_mm": "wettest 1% of land gets at least, mm",
    "koppen_b_share": "dry climates (Koppen B), share of land",
    "sunk_start_land_share": "starting land more than 100 m below the sea",
    "land_share_change": "land share, against the small planet's",
    "big_river_floor_share": "floor of rivers draining 1,000 km2 or more",
    "floor_vs_tiles": "all valley floor, against the fitted tiles",
    "rain_anchor_ratio": "rainfall check (land median / mean)",
    "run_minutes": "run time, minutes",
}

PERCENT = {"river_cell_share", "rain_jump_share", "koppen_b_share", "sunk_start_land_share",
           "land_share_change", "big_river_floor_share"}

# "Peaks, rivers, rain and floor hold", and no run is over 2 hours (the owner's limit).
MUST_HOLD = ("peak_m", "total_flow_km3_yr", "largest_river_km3_yr", "river_cell_share",
             "rain_jump_share", "wettest1_mm", "rain_anchor_ratio", "big_river_floor_share",
             "floor_vs_tiles", "run_minutes")
# If targets conflict, these give way, first to last.
GIVES_WAY = ("mean_land_m", "sd_land_m", "koppen_b_share")
# Rows that rest on the land shares inside each cell, which come later.
NEEDS_SHARES = ("big_river_floor_share", "floor_vs_tiles")

# A resource covers a cell where its score is above this: the measure generate_world prints.
RESOURCE_SCORE = 0.1
MINERAL_BOUNDS = (0.5, 2.0)   # coverage against the small planet's, with the same seed
SHARE_FULL = 65535            # u16 shares: parts of 65,535
BIG_RIVER_KM2 = 1000.0        # SHIFT (2024): floodplains of rivers draining this or more
MOUNTAIN_SPREAD_M = 300.0     # mountain cells: neighbour spread at least this
MOUNTAIN_FLOOR = 0.2          # "few are more than a fifth floor"
TILE_TABLE = pathlib.Path(__file__).with_name("share_floor_tiles.json")

# Neighbour spread, reported beside real land. Dry land in this band of latitude, by the
# cell's own height (Task 10b Part 4, scripts/fit_shares.py WORLD_LAT and its classes).
SPREAD_LAT = (-56.0, 60.0)
SPREAD_PCTS = (10, 25, 50, 75, 90)
SPREAD_KINDS = {"all": "spread, all dry land", "below_500m": "spread, land under 500 m",
                "above_1500m": "spread, land over 1,500 m"}
# The 30 random land tiles of Task 10b, weighted by side of the continent, metres.
REAL_SPREAD_M = {"all": (5.7, 9.4, 20.8, 61.7, 144.2),
                 "below_500m": (5.3, 8.1, 13.7, 30.0, 61.9),
                 "above_1500m": (24.5, 36.0, 64.4, 159.4, 230.7)}

# Temperature by latitude, reported beside the real Earth (Task 5d). CRU CL 2.0, 1961-90
# monthly means on its 566,262 land points (Antarctica is not in it), land under 300 m,
# weighted by cos(latitude); each 10-degree band by its southern edge: (annual, warmest
# month, coldest month), C. The world's side is dry land under 300 m, weighted by area.
LOWLAND_M = 300.0
REAL_LOWLAND_C = {
    -60: (6.2, 10.4, 1.6), -50: (11.2, 16.7, 5.6), -40: (16.9, 23.5, 10.4),
    -30: (22.4, 28.2, 15.5), -20: (25.9, 28.5, 22.1), -10: (26.3, 27.1, 25.4),
    0: (26.7, 28.0, 25.6), 10: (27.7, 31.5, 23.5), 20: (24.5, 31.4, 15.8),
    30: (17.1, 27.9, 5.6), 40: (8.6, 22.6, -6.4), 50: (2.3, 17.3, -13.8),
    60: (-6.3, 13.2, -24.6), 70: (-14.0, 7.2, -32.1), 80: (-17.1, 1.9, -31.4)}
# Share of all land whose warmest month is under 10 C (Koppen's polar line), same data.
REAL_POLAR_SHARE = 0.078
POLAR_WARMEST_C = 10.0
KOPPEN_GROUPS = "ABCDE"
TEMPERATURE_KINDS = ("annual", "warm", "cold")


def land_edges(neighbours, land):
    """Each land-land edge once, as two index arrays."""
    nbr = np.asarray(neighbours)
    i = np.repeat(np.arange(nbr.shape[0]), nbr.shape[1])
    j = nbr.ravel()
    ok = (j >= 0) & (i < j)
    i, j = i[ok], j[ok]
    ok = land[i] & land[j]
    return i[ok], j[ok]


@njit(cache=True)
def _depth(rec):
    """Steps from each cell to the end of its flow path (a cell that is its own receiver)."""
    n = rec.shape[0]
    depth = np.full(n, -1, dtype=np.int64)
    path = np.empty(n, dtype=np.int64)
    for i in range(n):
        k = 0
        j = i
        while depth[j] < 0:
            r = rec[j]
            if r == j or r < 0:
                depth[j] = 0
                break
            path[k] = j
            k += 1
            j = r
        d = depth[j]
        for m in range(k - 1, -1, -1):
            d += 1
            depth[path[m]] = d
    return depth


@njit(cache=True)
def _highest_on_path(order, rec, land, level):
    """realland._highest_reach on the mesh: the highest `level` on each cell's flow path,
    itself included, carried only through land (lakes included)."""
    out = level.copy()
    for k in range(order.shape[0]):
        i = order[k]
        r = rec[i]
        if r != i and r >= 0 and land[r] and out[r] > out[i]:
            out[i] = out[r]
    return out


def big_river_floor(floor_share, floor_height_m, drainage_km2, receiver, land, lake):
    """(N,) bool: dry cells whose floor counts as floor of a river draining 1,000 km^2 or more.

    As the real 5-8% was measured (realland.cut_tile, `_highest_reach`): a cell's floor counts
    if its floor height is at or below floor height + `realland.floor_reach_m(A)` of some dry
    cell on its own flow path, itself included, that drains A >= BIG_RIVER_KM2.
    """
    land = np.asarray(land, dtype=bool)
    dry = land & ~np.asarray(lake, dtype=bool)
    drain = np.asarray(drainage_km2, dtype=np.float64)
    h = np.asarray(floor_height_m, dtype=np.float64)
    rec = np.asarray(receiver, dtype=np.int64)
    level = np.where(dry & (drain >= BIG_RIVER_KM2), h + realland.floor_reach_m(
        np.maximum(drain, 0.0)), -np.inf)
    order = np.argsort(_depth(rec), kind="stable")          # receivers before donors
    top = _highest_on_path(order, rec, land, level)
    return dry & (np.asarray(floor_share) > 0) & (h <= top)


def _class_of(values, edges):
    """Class k where edges[k] <= value < edges[k + 1]; the end classes take what is beyond."""
    return np.searchsorted(np.asarray(edges, dtype=np.float64)[1:-1],
                           np.asarray(values, dtype=np.float64), side="right")


def load_tile_table(path=TILE_TABLE) -> dict:
    """The fitted tiles' true floor by class of neighbour spread and drainage area."""
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def floor_against_tiles(floor_share, spread_m, drainage_km2, area, table):
    """(world floor / the tiles' floor like for like, share of the area compared).

    Each cell falls in a class of neighbour spread and drainage area. The tiles' side is the
    tiles' mean true floor in each cell's class, weighted by the cell's area, so it is the
    floor the tiles would have with the world's mix of relief and rivers. Cells in a class
    with fewer than `min_hexagons` tile hexagons are left out of both sides.
    """
    i = _class_of(spread_m, table["spread_edges_m"])
    j = _class_of(drainage_km2, table["drainage_edges_km2"])
    tile_floor = np.asarray(table["floor"], dtype=np.float64)[i, j]
    known = np.asarray(table["hexagons"])[i, j] >= table["min_hexagons"]
    a = np.asarray(area, dtype=np.float64)
    expect = (a * tile_floor)[known].sum()
    world = (a * np.asarray(floor_share, dtype=np.float64))[known].sum()
    covered = a[known].sum() / a.sum() if a.sum() > 0 else math.nan
    return (float(world / expect) if expect > 0 else math.nan), float(covered)


def mountain_floor(spread_m, floor_share, dry):
    """Of dry cells with neighbour spread >= MOUNTAIN_SPREAD_M: (share with some floor, share
    more than MOUNTAIN_FLOOR floor, how many there are). Shares by cell count."""
    m = np.asarray(dry, dtype=bool) & (np.asarray(spread_m) >= MOUNTAIN_SPREAD_M)
    f = np.asarray(floor_share, dtype=np.float64)[m]
    if not f.size:
        return math.nan, math.nan, 0
    return float((f > 0).mean()), float((f > MOUNTAIN_FLOOR).mean()), int(f.size)


def compute_shares(grid, fields, meta):
    """The land-share fields of a world saved without them, from its saved fields alone,
    with the fitted rules, as generate_world makes them."""
    return shares.compute(
        grid, fields["elevation"], np.asarray(fields["land_mask"]).astype(bool),
        np.asarray(fields["lake_mask"]).astype(bool), fields["flow_receiver"],
        fields["discharge_km3_per_yr"], fields["temperature_season_c"],
        fields["precipitation_season_mm"], fields["precipitation_mm"],
        shares.ShareRules.fitted(), drainage_km2=fields["drainage_km2"],
        lapse_c_per_km=((meta.get("params") or {}).get("climate") or {}).get(
            "lapse_rate_c_per_km", shares.LAPSE_C_PER_KM), hydro=_hydrology_params(meta))


def _process_peak_gb():
    """The process's peak memory so far, GB; nan where it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            c = Counters()
            c.cb = ctypes.sizeof(c)
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = wintypes.HANDLE
            info = k.K32GetProcessMemoryInfo
            info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            ok = info(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.PeakWorkingSetSize / 1e9 if ok else math.nan
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # KB on Linux
    except Exception:  # noqa: BLE001 -- a report line, never worth failing the check over
        return math.nan


def _hydrology_params(meta):
    rec = (meta.get("params") or {}).get("hydrology") or {}
    known = {f.name for f in dataclasses.fields(hydrology.HydrologyParams)}
    return hydrology.HydrologyParams(**{k: v for k, v in rec.items() if k in known})


def _covered(score):
    return np.asarray(score, dtype=np.float64) / SHARE_FULL > RESOURCE_SCORE


def measure(grid, fields, meta, baseline=None) -> dict[str, float]:
    """The measures of the targets table, nan where the world lacks what one rests on.

    `baseline` is the fields of the small-planet world (land_mask and resource_*), on the
    same mesh as `grid`. The two differ only in radius, which scales every area alike, so
    shares are the same on either grid's areas.

    Also returned: `land_fraction`, `passes_run`, `last_pass_mean_dz_m`, and with a baseline
    `mineral_<name>`, each resource's land coverage over the baseline's.
    """
    nan = float("nan")
    area = grid.area.astype(np.float64)
    land = np.asarray(fields["land_mask"]).astype(bool)
    land_area = area[land].sum()
    z = np.asarray(fields["elevation"], dtype=np.float64)[land]
    a = area[land]
    out = dict.fromkeys(TARGETS, nan)

    def has(name):
        return fields.get(name) is not None

    out["peak_m"] = float(z.max())
    mean = float((z * a).sum() / land_area)
    out["mean_land_m"] = mean
    out["sd_land_m"] = float(math.sqrt(((z - mean) ** 2 * a).sum() / land_area))

    if has("precipitation_mm"):
        rain = np.asarray(fields["precipitation_mm"], dtype=np.float64)
        if has("temperature_c"):
            runoff = hydrology.runoff_mm(rain, fields["temperature_c"], _hydrology_params(meta))
            out["total_flow_km3_yr"] = float((runoff[land] * 1e-6 * a).sum())
        i, j = land_edges(grid.neighbours, land)
        if i.size:
            jump = np.abs(np.log(np.maximum(rain[i], 1e-3) / np.maximum(rain[j], 1e-3)))
            out["rain_jump_share"] = float((jump >= np.log(2.0)).mean())
        out["wettest1_mm"] = float(np.percentile(rain[land], 99))
        out["rain_anchor_ratio"] = float(climate._area_median(rain, area, land)
                                         / ((rain[land] * a).sum() / land_area))
    if has("discharge_km3_per_yr"):
        out["largest_river_km3_yr"] = float(np.max(fields["discharge_km3_per_yr"][land]))
    if has("river_width_m"):
        out["river_cell_share"] = float((fields["river_width_m"][land] > 0).mean())
    if has("koppen"):
        dry = [c for c, name in koppen.NAMES.items() if name.startswith("B")]
        out["koppen_b_share"] = float(a[np.isin(fields["koppen"][land], dry)].sum()
                                      / land_area)

    erosion = (meta.get("params") or {}).get("erosion") or {}
    out["sunk_start_land_share"] = float(erosion.get("sunk_start_land_share", nan))
    out["passes_run"] = float(erosion.get("passes_run", nan))
    out["last_pass_mean_dz_m"] = float(erosion.get("last_pass_mean_dz_m", nan))
    out["settle_m"] = float(erosion.get("settle_m", nan))
    out["run_minutes"] = float(meta.get("run_minutes", nan))

    for key in ("floor_watered_share", "river_keeps_direction", "river_straight_10",
                "river_path_over_straight", "floor_share", "floor_tiles_covered",
                "mountain_some_floor", "mountain_over_fifth_floor", "mountain_cells",
                *(f"kind_{k}" for k in shares.KINDS)):
        out[key] = nan
    if has("share_floor"):
        dry = land.copy()
        if has("lake_mask"):
            dry &= ~np.asarray(fields["lake_mask"]).astype(bool)
        dry_area = area[dry].sum()
        floor = np.asarray(fields["share_floor"], dtype=np.float64) / SHARE_FULL
        out["floor_share"] = float((area * floor)[dry].sum() / dry_area)
        for k in shares.KINDS:
            if has(f"share_{k}"):
                part = np.asarray(fields[f"share_{k}"], dtype=np.float64) / SHARE_FULL
                out[f"kind_{k}"] = float((area * part)[dry].sum() / dry_area)
        if has("share_floor_watered"):
            wet = np.asarray(fields["share_floor_watered"], dtype=np.float64) / SHARE_FULL
            out["floor_watered_share"] = float((area * wet)[dry].sum() / dry_area)
        z_all = np.asarray(fields["elevation"], dtype=np.float64)
        spread = shares.neighbour_spread_m(z_all, grid.neighbours)
        some, over, count = mountain_floor(spread, floor, dry)
        out["mountain_some_floor"], out["mountain_over_fifth_floor"] = some, over
        out["mountain_cells"] = float(count)
        if has("drainage_km2"):
            drain = np.asarray(fields["drainage_km2"], dtype=np.float64)
            if has("floor_height_m") and has("flow_receiver"):
                lake = ~dry & land
                big = big_river_floor(floor, fields["floor_height_m"], drain,
                                      fields["flow_receiver"], land, lake)
                out["big_river_floor_share"] = float((area * floor)[big].sum() / dry_area)
            lat = np.asarray(grid.lat, dtype=np.float64)
            band = dry & (lat >= SPREAD_LAT[0]) & (lat <= SPREAD_LAT[1])
            ratio, covered = floor_against_tiles(floor[band], spread[band], drain[band],
                                                 area[band], load_tile_table())
            out["floor_vs_tiles"], out["floor_tiles_covered"] = ratio, covered

    if has("flow_receiver") and has("drainage_km2"):
        river = land & (np.asarray(fields["drainage_km2"]) > 50.0 * np.median(area))
        out.update({f"river_{k}": v for k, v in metrics.river_paths(
            grid, np.asarray(fields["flow_receiver"]), river).items()})
    out.update(spread_percentiles(grid, fields))
    out.update(temperature_by_latitude(grid, fields))

    out["land_fraction"] = float(land_area / area.sum())
    if baseline is not None:
        base_land = np.asarray(baseline["land_mask"]).astype(bool)
        if base_land.shape != land.shape:
            raise ValueError("the baseline is on a different mesh")
        out["land_share_change"] = float((land_area - area[base_land].sum()) / area.sum())
        base_area = area[base_land].sum()
        for key in sorted(k for k in fields if k.startswith("resource_")):
            if key not in baseline:
                continue
            share = area[land & _covered(fields[key])].sum() / land_area
            base = area[base_land & _covered(baseline[key])].sum() / base_area
            out["mineral_" + key[len("resource_"):]] = float(share / base) if base > 0 else nan
    return out


def spread_percentiles(grid, fields) -> dict[str, float]:
    """`spread_<kind>_p<pct>` for SPREAD_KINDS and SPREAD_PCTS, nan for an empty class.

    Dry land is land less lakes when the world has a lake mask."""
    z = np.asarray(fields["elevation"], dtype=np.float64)
    land = np.asarray(fields["land_mask"]).astype(bool)
    if fields.get("lake_mask") is not None:
        land &= ~np.asarray(fields["lake_mask"]).astype(bool)
    lat = np.asarray(grid.lat, dtype=np.float64)
    dry = land & (lat >= SPREAD_LAT[0]) & (lat <= SPREAD_LAT[1])
    sp = shares.neighbour_spread_m(z, grid.neighbours)
    out = {}
    for kind, sel in (("all", dry), ("below_500m", dry & (z < 500.0)),
                      ("above_1500m", dry & (z > 1500.0))):
        v = sp[sel]
        for p in SPREAD_PCTS:
            out[f"spread_{kind}_p{p}"] = float(np.percentile(v, p)) if v.size else math.nan
    return out


def temperature_by_latitude(grid, fields) -> dict[str, float]:
    """Reported beside REAL_LOWLAND_C: `t_lowland_<band>_<annual|warm|cold>` for each band of
    REAL_LOWLAND_C (nan where the world has no dry land under LOWLAND_M there), and
    `polar_share`, from the seasonal temperatures; `koppen_<group>_share` from the classes.
    Empty for a world without them."""
    out = {}
    land = np.asarray(fields["land_mask"]).astype(bool)
    area = grid.area.astype(np.float64)
    if fields.get("koppen") is not None:
        kop = np.asarray(fields["koppen"])[land]
        for grp in KOPPEN_GROUPS:
            codes = [c for c, name in koppen.NAMES.items() if name.startswith(grp)]
            out[f"koppen_{grp}_share"] = float(area[land][np.isin(kop, codes)].sum()
                                               / area[land].sum())
    if fields.get("temperature_season_c") is None:
        return out
    idx = np.flatnonzero(land)
    months = koppen.monthly_from_seasons(np.asarray(fields["temperature_season_c"])[:, idx])
    kinds = dict(zip(TEMPERATURE_KINDS, (months.mean(0), months.max(0), months.min(0))))
    a = area[idx]
    out["polar_share"] = float(a[kinds["warm"] < POLAR_WARMEST_C].sum() / a.sum())
    dry = np.ones(idx.size, bool)
    if fields.get("lake_mask") is not None:
        dry = ~np.asarray(fields["lake_mask"]).astype(bool)[idx]
    low = dry & (np.asarray(fields["elevation"], dtype=np.float64)[idx] < LOWLAND_M)
    lat = np.asarray(grid.lat, dtype=np.float64)[idx]
    for band in REAL_LOWLAND_C:
        k = low & (lat >= band) & (lat < band + 10)
        for kind, v in kinds.items():
            out[f"t_lowland_{band}_{kind}"] = (float((v[k] * a[k]).sum() / a[k].sum())
                                               if k.any() else math.nan)
    return out


def _fmt(key, v):
    if math.isnan(v):
        return "-"
    if key in PERCENT:
        return f"{v:.1%}"
    if key in ("rain_anchor_ratio", "floor_vs_tiles"):
        return f"{v:.3f}"
    if key == "run_minutes":
        return f"{v:,.1f}"
    return f"{v:,.0f}"


def _target(key):
    lo, hi = TARGETS[key]
    if key in PERCENT:
        return f"{lo:.0%} to {hi:.0%}" if lo > 0 or key == "land_share_change" else f"<= {hi:.0%}"
    if hi == INF:
        return f">= {lo:g}"
    if key == "floor_vs_tiles":
        return f"{lo:g}x to {hi:g}x"
    return f"{lo:,.0f} to {hi:,.0f}" if lo > 0 else f"<= {hi:,.0f}"


def verdict(key, value):
    if math.isnan(value):
        if key in NEEDS_SHARES:
            return "not yet"
        return {"land_share_change": "needs --baseline", "run_minutes": "needs --minutes",
                "sunk_start_land_share": "not recorded"}.get(key, "not measured")
    lo, hi = TARGETS[key]
    return "ok" if lo <= value <= hi else "MISSES"


def report(m) -> str:
    lines = [f"{'measure':46s} {'value':>10s} {'target':>16s}  verdict"]
    for key in TARGETS:
        note = ("  (must hold)" if key in MUST_HOLD
                else f"  (gives way {GIVES_WAY.index(key) + 1})" if key in GIVES_WAY else "")
        lines.append(f"{LABELS[key]:46s} {_fmt(key, m[key]):>10s} {_target(key):>16s}  "
                     f"{verdict(key, m[key])}{note}")
    if not math.isnan(m.get("floor_share", math.nan)):
        lines.append("dry land by kind: " + ", ".join(
            f"{k} {m.get(f'kind_{k}', math.nan):.1%}" for k in shares.KINDS))
        lines.append(f"floor, reported: all of it {m['floor_share']:.2%} of dry land, with "
                     f"enough water to farm {m['floor_watered_share']:.2%}; tiles compared on "
                     f"{m['floor_tiles_covered']:.0%} of dry land 56 S to 60 N")
        lines.append(f"mountain cells (neighbour spread >= {MOUNTAIN_SPREAD_M:g} m, "
                     f"{m['mountain_cells']:,.0f} of them): {m['mountain_some_floor']:.1%} have "
                     f"some floor (most should), {m['mountain_over_fifth_floor']:.1%} are more "
                     f"than a fifth floor (few should)")
    if not math.isnan(m.get("river_keeps_direction", math.nan)):
        lines.append(f"rivers on the grid (real rivers in brackets): "
                     f"{m['river_keeps_direction']:.0%} of steps keep direction (25-35%), "
                     f"{m['river_straight_10']:.2%} start ten dead-straight steps "
                     f"(0.03-0.15%), path over straight line "
                     f"{m['river_path_over_straight']:.2f} (1.26-1.46)")
    dz, settle = m.get("last_pass_mean_dz_m", math.nan), m.get("settle_m", math.nan)
    if not math.isnan(dz):
        state = ("settled" if not math.isnan(settle) and dz <= settle
                 else f"NOT SETTLED (limit {settle:g} m)")
        lines.append(f"erosion: {m['passes_run']:.0f} passes, the last moved land "
                     f"{dz:.1f} m on average: {state}")
    if any(k.startswith("spread_") for k in m):
        head = "/".join(map(str, SPREAD_PCTS))
        lines.append(f"neighbour spread, m, dry land {-SPREAD_LAT[0]:g} S to {SPREAD_LAT[1]:g} N, "
                     f"percentiles {head} (reported; real = 30 random land tiles):")
        for kind, label in SPREAD_KINDS.items():
            world = " ".join(f"{m.get(f'spread_{kind}_p{p}', math.nan):6.1f}"
                             for p in SPREAD_PCTS)
            real = " ".join(f"{v:6.1f}" for v in REAL_SPREAD_M[kind])
            lines.append(f"    {label:28s} {world}   real {real}")
    if "polar_share" in m:
        lines.append(f"temperature by latitude, C, dry land under {LOWLAND_M:g} m (reported; "
                     f"real = CRU CL 2.0 1961-90, land under {LOWLAND_M:g} m):")
        lines.append(f"    {'band':9s} {'annual':>15s} {'warmest month':>15s} "
                     f"{'coldest month':>15s}")
        for band in sorted(REAL_LOWLAND_C, reverse=True):
            name = (f"{band}-{band + 10} N" if band >= 0 else f"{-band - 10}-{-band} S")
            cells = []
            for kind, real in zip(TEMPERATURE_KINDS, REAL_LOWLAND_C[band]):
                v = m.get(f"t_lowland_{band}_{kind}", math.nan)
                cells.append(f"{'-' if math.isnan(v) else f'{v:.1f}':>7s} ({real:5.1f})")
            lines.append(f"    {name:9s} " + " ".join(f"{c:>15s}" for c in cells))
        lines.append(f"polar (warmest month under {POLAR_WARMEST_C:g} C): "
                     f"{m['polar_share']:.1%} of land, real {REAL_POLAR_SHARE:.1%} "
                     f"(CRU, no Antarctica)")
    if any(f"koppen_{g}_share" in m for g in KOPPEN_GROUPS):
        lines.append("Koppen groups, share of land (reported): " + ", ".join(
            f"{g} {m[f'koppen_{g}_share']:.1%}" for g in KOPPEN_GROUPS))
    minerals = sorted(k for k in m if k.startswith("mineral_"))
    if minerals:
        lo, hi = MINERAL_BOUNDS
        lines.append(f"resource coverage against the baseline, passes {lo:g}x to {hi:g}x:")
        for k in minerals:
            v = m[k]
            ok = "-" if math.isnan(v) else "ok" if lo <= v <= hi else "MISSES"
            lines.append(f"    {k[len('mineral_'):]:10s} {v:6.2f}x  {ok}")
    return "\n".join(lines)


def _baseline_fields(world_dir):
    with np.load(pathlib.Path(world_dir) / "world.npz", allow_pickle=False) as d:
        return {k[len("field_"):]: d[k] for k in d.files
                if k == "field_land_mask" or k.startswith("field_resource_")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("world", help="world directory holding world.npz and manifest.json")
    ap.add_argument("--baseline", help="the small-planet world with the same seed and settings")
    ap.add_argument("--minutes", type=float, help="the run's time, from its log")
    ap.add_argument("--json", help="also write the measures to this file")
    ap.add_argument("--compute-shares", action="store_true",
                    help="for a world saved without land shares, make them from its fields "
                         "(nothing is written to the world)")
    args = ap.parse_args()

    from generate_world import load_world_grid

    grid = load_world_grid(args.world)
    grid, fields, meta = export.load_native(pathlib.Path(args.world) / "world.npz",
                                            grid=grid, monthly=False)
    if args.minutes is not None:
        meta["run_minutes"] = args.minutes
    if args.compute_shares and "share_floor" not in fields:
        import time
        import tracemalloc

        before = _process_peak_gb()
        tracemalloc.start()
        t0 = time.perf_counter()
        fields.update(compute_shares(grid, fields, meta))
        seconds = time.perf_counter() - t0
        traced = tracemalloc.get_traced_memory()[1] / 1e9
        tracemalloc.stop()
        print(f"computed the shares from the saved fields in {seconds:.0f} s: peak "
              f"{traced:.2f} GB allocated while computing; process peak {before:.2f} GB "
              f"before, {_process_peak_gb():.2f} GB after")
    baseline = _baseline_fields(args.baseline) if args.baseline else None
    m = measure(grid, fields, meta, baseline)
    size = (meta.get("params") or {}).get("size", "small")
    print(f"{args.world}: n={meta['n']}, seed {meta['seed']}, size {size}, "
          f"radius {grid.radius_km:,.1f} km, land {m['land_fraction']:.1%}")
    print(report(m))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
