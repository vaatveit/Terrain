"""Land shares inside a cell: how much of each land cell is which kind of ground.

An Earth-size cell is about 10 km across, too coarse to show the river valleys most people
live in. So each dry land cell (land, not lake) says what share of it is valley floor, how
wide its own river's floor is, and which river made the floor. The rest of the cell is
split into cold, gentle and steep ground, and four equal-area height bands give the climb
inside it. All fields are 0 (or -1) off dry land.

`ShareRules()` holds the provisional rule numbers; `ShareRules.fitted()` the ones fitted on
real elevation maps by scripts/fit_shares.py, kept in terrain/share_rules.json with their
scores (see earth-radius.md). `ShareRules.floor_by` says what sizes a floor: the river's
flow, its drainage area, or the larger of the flow and a least flow per km^2 of area. The
fitted rules size floors by drainage area, so `valley_floor` then needs `drainage_km2` and
reads no flow at all. See the design,
docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md, Part 4.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
from numba import njit

from terrain import flow

KINDS = ("floor", "gentle", "steep", "cold")
SHARE_FULL = 65535           # u16 shares are parts of this

KM3_PER_YR_TO_M3_PER_S = 31.69
CHUNK = 500_000              # cells at a time where a whole-planet pass would hold too much
FITTED_RULES_PATH = pathlib.Path(__file__).with_name("share_rules.json")
# What sizes a floor (`ShareRules.floor_by`). With "flow" the sizing number is the river's
# flow in m3/s; with "area" it is the drainage area in km^2, read in its place, so
# `width_km` and `reach_m` are then per km^2, not per m3/s; with "flow_or_area" it is the
# larger of the flow and `least_flow` x the area, in m3/s.
FLOOR_BY = ("flow", "area", "flow_or_area")


@dataclasses.dataclass(frozen=True)
class ShareRules:             # provisional defaults; ShareRules.fitted() gives the fitted ones
    floor_by: str = "flow"    # what sizes a floor, one of FLOOR_BY: "flow", "area", "flow_or_area"
    width_km: float = 0.2     # floor width on level ground at a sizing number of 1 (see FLOOR_BY)
    width_power: float = 0.4
    confine_m: float = 100.0  # neighbour spread that halves the width
    river_length: float = 1.0  # river length in a cell over the step to its receiver
    reach_m: float = 2.0      # how far above its river a floor may lie at a sizing number of 1
    reach_power: float = 0.3
    shore_km: float = 0.5
    spread_gain: float = 0.8  # height spread inside a cell over the spread between neighbours,
    spread_power: float = 1.0  # ... as gain x 100 m x (spread / 100 m)**power ...
    spread_floor_m: float = 0.0  # ... plus this much, which flat land has too
    profile_power: float = 1.5
    steep_m: float = 150.0    # inside spread at which 63% of dry ground is steep
    steep_power: float = 1.0
    rain_gain: float = 0.9    # log-rain spread inside a cell over the spread between neighbours
    least_flow: float = 0.0   # with floor_by "flow_or_area" only: m3/s per km2 of drainage area

    def __post_init__(self):
        if self.floor_by not in FLOOR_BY:
            raise ValueError(f"floor_by must be one of {FLOOR_BY}, not {self.floor_by!r}")

    @classmethod
    def fitted(cls, path=None) -> "ShareRules":
        """The rules fitted on real land by scripts/fit_shares.py, from its JSON.

        `path` defaults to terrain/share_rules.json beside this module. Values the maps
        cannot fit (`rain_gain`, `shore_km`) are written there unchanged from the defaults.
        Numbers the JSON does not name keep their defaults.
        """
        path = pathlib.Path(path) if path is not None else FITTED_RULES_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: v if isinstance(v, str) else float(v)
                      for k, v in data["rules"].items()})


def neighbour_spread_m(z, nbr) -> np.ndarray:
    """Standard deviation of height over a cell and its neighbours, sea counted as 0 m.

    Padding slots (-1, the pentagons' sixth) are skipped. Population SD, f64. Worked CHUNK
    cells at a time, which changes no cell's answer.
    """
    h_all = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
    nbr_all = np.asarray(nbr)
    out = np.empty(h_all.size)
    for a in range(0, h_all.size, CHUNK):
        h = h_all[a:a + CHUNK]
        nbr = nbr_all[a:a + CHUNK]
        ok = nbr >= 0
        hn = np.where(ok, h_all[np.where(ok, nbr, 0)], 0.0)
        count = 1.0 + ok.sum(axis=1)
        mean = (h + hn.sum(axis=1)) / count
        var = ((h - mean) ** 2
               + (np.where(ok, hn - mean[:, None], 0.0) ** 2).sum(axis=1)) / count
        out[a:a + CHUNK] = np.sqrt(var)
    return out


SPREAD_REF_M = 100.0         # the neighbour spread at which `spread_power` pivots


def floor_sizing(flow_m3s, drainage_km2, rules: ShareRules) -> np.ndarray:
    """The number a floor is sized by, as `rules.floor_by` says (see FLOOR_BY).

    "flow": the river's own flow, m3/s. "area": the drainage area, km^2, and no flow.
    "flow_or_area": the flow, but at least `least_flow` per km^2 of drainage area, so a dry
    channel (an ephemeral desert river) still has a floor. The last two need
    `drainage_km2`.
    """
    if rules.floor_by != "flow" and drainage_km2 is None:
        raise ValueError(f"rules with floor_by={rules.floor_by!r} size floors by drainage "
                         "area: pass drainage_km2")
    if rules.floor_by == "area":
        return np.maximum(np.asarray(drainage_km2, dtype=np.float64), 0.0)
    q = np.maximum(np.asarray(flow_m3s, dtype=np.float64), 0.0)
    if rules.floor_by == "flow":
        return q
    return np.maximum(q, rules.least_flow * np.asarray(drainage_km2, dtype=np.float64))


def floor_width_km(flow_m3s, spread_m, rules: ShareRules) -> np.ndarray:
    """Valley floor width: a power of the sizing number (`floor_sizing`: flow in m3/s, or
    drainage area in km^2), halved where the neighbours spread `confine_m`."""
    q = np.asarray(flow_m3s, dtype=np.float64)
    s = np.asarray(spread_m, dtype=np.float64)
    return rules.width_km * q ** rules.width_power / (1.0 + s / rules.confine_m)


@njit(cache=True)
def _great_circle_km(xyz, a, b, radius_km):
    dx = xyz[a, 0] - xyz[b, 0]
    dy = xyz[a, 1] - xyz[b, 1]
    dz = xyz[a, 2] - xyz[b, 2]
    chord = np.sqrt(dx * dx + dy * dy + dz * dz)
    return 2.0 * radius_km * np.arcsin(min(chord * 0.5, 1.0))


@njit(cache=True)
def _spill(order, half_w, top, spacing, xyz, radius_km, nbr, dry, z, spilled, source,
           stamp, stack):
    """Spread each wide floor over connected low dry land, in the order given.

    `order` lists the sources largest first, so where two floors cover a cell
    equally the first (larger) keeps it. Serial on purpose: the result must not depend on
    the thread count.
    """
    for k in range(order.shape[0]):
        c = order[k]
        hw = half_w[c]
        s = spacing[c]
        stamp[c] = c
        stack[0] = c
        sp = 1
        while sp > 0:
            sp -= 1
            j = stack[sp]
            d = _great_circle_km(xyz, c, j, radius_km)
            cover = (hw - (d - 0.5 * s)) / s
            if cover <= 0.0:
                continue                        # the floor ends here: go no further
            if cover > 1.0:
                cover = 1.0
            if cover > spilled[j]:
                spilled[j] = cover
                source[j] = c
            for t in range(nbr.shape[1]):
                m = nbr[j, t]
                if m >= 0 and stamp[m] != c and dry[m] and z[m] <= top[c]:
                    stamp[m] = c
                    stack[sp] = m
                    sp += 1


def _step_km(grid, receiver):
    """Great-circle distance from each cell to its receiver; the cell's spacing if none."""
    n = grid.cell_count
    rec = np.asarray(receiver)
    own = (rec < 0) | (rec == np.arange(n))
    r = np.where(own, np.arange(n), rec)
    chord = np.linalg.norm(grid.xyz - grid.xyz[r], axis=1)
    step = 2.0 * grid.radius_km * np.arcsin(np.minimum(chord * 0.5, 1.0))
    return np.where(own, _spacing_km(grid), step)


def _spacing_km(grid):
    """Mean centre-to-centre distance to a cell's neighbours, km."""
    ok = grid.neighbours >= 0
    return (np.where(ok, grid.arc_dist, 0.0).sum(axis=1, dtype=np.float64) / ok.sum(axis=1))


def valley_floor(grid, z, land, lake, receiver, discharge_km3, rules: ShareRules | None = None,
                 drainage_km2=None, spread_m=None):
    """Valley floor in every dry land cell: (share, width_m, river).

    share    (N,) f64 0..1   floor's share of the cell
    width_m  (N,) f32        the cell's OWN river's floor width in metres, before
                             spilling; 0 where its sizing number is 0 (no flow of its own,
                             with floors sized by flow), so a cell that only gets floor
                             spilled from a neighbour reports 0 here and names the source
                             in `river`
    river    (N,) i32        the cell whose river (or lake) made the floor; -1 if none

    Own floor = width x `river_length` x step to the receiver / area, for every dry cell
    with a sizing number Q above 0 (`floor_sizing`: its own discharge in m3/s, or its
    drainage area in km^2, itself included, as `rules.floor_by` says; rules that read the
    area need `drainage_km2`); plus a `shore_km` strip along every edge shared
    with a lake cell. A floor wider than its cell (width/2 > spacing/2) spills over
    connected dry land no higher than its river plus `reach_m * Q**reach_power`, covering
    each cell by how far the half width reaches past it. Spilled and own floor combine as
    spilled + (1 - spilled) * min(own, 1). `river` names the spill source where spilled
    floor is the larger part, else the cell itself, or the lake cell (the one sharing the
    longest edge, ties to the lower id) where the shore strip outweighs the river's floor.
    """
    rules = rules or ShareRules()
    n = grid.cell_count
    z = np.ascontiguousarray(z, dtype=np.float32)
    lake = np.asarray(lake, dtype=bool)
    dry = np.ascontiguousarray(np.asarray(land, dtype=bool) & ~lake)
    nbr = np.ascontiguousarray(grid.neighbours)
    area = grid.area.astype(np.float64)
    idx = np.arange(n)

    q = np.where(dry, np.asarray(discharge_km3, dtype=np.float64), 0.0)
    q = np.maximum(q, 0.0) * KM3_PER_YR_TO_M3_PER_S
    q = np.where(dry, floor_sizing(q, drainage_km2, rules), 0.0)    # flow or area
    spread = neighbour_spread_m(z, nbr) if spread_m is None else spread_m
    width = np.where(q > 0, floor_width_km(q, spread, rules), 0.0)
    river_part = width * rules.river_length * _step_km(grid, receiver) / area

    # Lakeshore: a strip along every edge shared with a lake cell.
    ok = nbr >= 0
    safe = np.where(ok, nbr, 0)
    on_lake = ok & lake[safe] & dry[:, None]
    edge = np.where(on_lake, grid.edge_len.astype(np.float64), 0.0)
    shore_part = edge.sum(axis=1) * rules.shore_km / area
    # Longest shared edge, ties to the lower id.
    longest = np.where(on_lake, edge, -1.0).max(axis=1)
    best = on_lake & (edge == longest[:, None])
    shore_lake = np.where(best, safe, n).min(axis=1)

    own = np.minimum(river_part + shore_part, 1.0)

    # Spilling, greatest sizing number first, ties to the lower id.
    spacing = _spacing_km(grid)
    half_w = 0.5 * width
    sources = np.flatnonzero(dry & (half_w > 0.5 * spacing))
    sources = sources[np.lexsort((sources, -q[sources]))]
    top = (z.astype(np.float64) + rules.reach_m * q ** rules.reach_power)
    spilled = np.zeros(n, dtype=np.float64)
    source = np.full(n, -1, dtype=np.int64)
    if sources.size:
        _spill(sources.astype(np.int64), half_w, top, spacing,
               np.ascontiguousarray(grid.xyz, dtype=np.float64), float(grid.radius_km),
               nbr, dry, z, spilled, source, np.full(n, -1, dtype=np.int64),
               np.empty(n, dtype=np.int64))

    share = spilled + (1.0 - spilled) * own
    share = np.where(dry, np.clip(share, 0.0, 1.0), 0.0)

    own_id = np.where(river_part >= shore_part, idx, shore_lake)
    river = np.where((spilled > 0) & (spilled >= (1.0 - spilled) * own), source, own_id)
    river = np.where(share > 0, river, -1).astype(np.int32)
    width_m = np.where(dry, width * 1000.0, 0.0).astype(np.float32)
    return share, width_m, river


# --------------------------------------------------------------------------------------
# Heights inside a cell, and the other three kinds
# --------------------------------------------------------------------------------------


LAPSE_C_PER_KM = 6.5          # unless the caller's climate cools at another rate
TREE_LINE_C = 10.0
FULL_FLOOR = 0.999            # floor share above which the bands sit at the floor


def _profile_scale(p):
    return np.sqrt(1.0 / (2.0 * p + 1.0) - 1.0 / (p + 1.0) ** 2)


def profile_mean(a, b, power) -> np.ndarray:
    """Mean of the height profile over ground ranks a..b (0 lowest, 1 highest).

    The profile is q(u) = (u**p - 1/(p+1)) / s with s = sqrt(1/(2p+1) - 1/(p+1)**2): over
    all ranks its mean is 0 and its standard deviation 1. Where a == b it is q(a).
    """
    p = float(power)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s = _profile_scale(p)
    width = b - a
    level = width <= 0.0
    span = (b ** (p + 1.0) - a ** (p + 1.0)) / ((p + 1.0) * np.where(level, 1.0, width))
    mean_power = np.where(level, a ** p, span)
    return (mean_power - 1.0 / (p + 1.0)) / s


def _inside_spread(z, spread_m, rules):
    """Height spread inside a cell from the neighbour spread s:
    `spread_floor_m` + `spread_gain` x 100 m x (s / 100 m)**`spread_power` (gain x s with the
    defaults), limited so the lowest ground (rank 0) of a cell at or above the sea does not
    fall below it."""
    p = rules.profile_power
    s = np.asarray(spread_m, dtype=np.float64)
    if rules.spread_power == 1.0:
        inside = rules.spread_gain * s
    else:
        inside = rules.spread_gain * SPREAD_REF_M * (s / SPREAD_REF_M) ** rules.spread_power
    inside = inside + rules.spread_floor_m
    limit = np.maximum(z, 0.0) * (p + 1.0) * _profile_scale(p)    # z + inside*q(0) >= 0
    return np.where(z >= 0.0, np.minimum(inside, limit), inside)


def _dry(dry, n):
    return np.ones(n, dtype=bool) if dry is None else np.asarray(dry, dtype=bool)


def heights_inside(z, spread_m, floor_share, rules: ShareRules | None = None, dry=None):
    """Height of the floor and of four equal-area bands of the rest: ((N,), (4, N)) f32.

    Ground ranks run 0 (lowest) to 1 (highest), heights z + inside x q(rank), where
    inside is `_inside_spread`. The floor takes ranks 0..share and the bands split
    share..1 into four equal parts, lowest first; each height is the profile's mean over
    its ranks, so share x floor + (1 - share) x mean(bands) = z. Where share is 0 the floor
    height is the cell's lowest ground, z + inside x q(0); where share >= 0.999 the floor
    and all four bands are z. A cell at or above the sea has no ground below 0 m. Where
    `dry` is given, both are 0 off dry land (sea and lake).
    """
    rules = rules or ShareRules()
    p = rules.profile_power
    z = np.asarray(z, dtype=np.float64)
    f = np.clip(np.asarray(floor_share, dtype=np.float64), 0.0, 1.0)
    inside = _inside_spread(z, spread_m, rules)
    floor = z + inside * profile_mean(0.0, f, p)
    step = (1.0 - f) / 4.0
    bands = np.stack([z + inside * profile_mean(f + k * step, f + (k + 1) * step, p)
                      for k in range(4)])
    full = f >= FULL_FLOOR
    floor = np.where(full, z, floor)
    bands = np.where(full, z, bands)
    # Where the sea limit binds, rounding leaves the lowest ground a hair (~1e-14 m) below 0.
    floor = np.where(z >= 0.0, np.maximum(floor, 0.0), floor)
    bands = np.where(z >= 0.0, np.maximum(bands, 0.0), bands)
    on = _dry(dry, z.size)
    return (np.where(on, floor, 0.0).astype(np.float32),
            np.where(on, bands, 0.0).astype(np.float32))


def _steep_of(inside, rules):
    return 1.0 - np.exp(-(inside / rules.steep_m) ** rules.steep_power)


def steep_fraction(z, spread_m, rules: ShareRules | None = None) -> np.ndarray:
    """Steep part of the ground outside the floor, before cold ground is taken out, (N,) f64:
    1 - exp(-(inside / steep_m)**steep_power), inside being `_inside_spread`.

    `split_dry_ground` gives steep this part of what cold leaves. Read it, not
    share_steep / (1 - share_floor), for how steep a cell's ground is: above the tree line
    cold ground takes nearly everything, so share_steep is about 0 on the steepest mountains.
    Earth-size soil reads it (`soil.classify`'s `steep_share`).
    """
    rules = rules or ShareRules()
    z = np.asarray(z, dtype=np.float64)
    return _steep_of(_inside_spread(z, spread_m, rules), rules)


def split_dry_ground(z, spread_m, floor_share, warmest_month_c, rules: ShareRules | None = None,
                     dry=None, lapse_c_per_km=LAPSE_C_PER_KM):
    """Split the ground outside the floor into (gentle, steep, cold), each (N,) f64.

    Cold ground is where the warmest month averages below 10 C: from height
    z + (warmest_month_c - 10) / lapse up, turned into a rank u_cold by inverting the
    profile. Floor takes the lowest ranks and stays floor even where cold, so
    cold = 1 - max(u_cold, floor). Where the cell is below 10 C even at its lowest ground
    u_cold is 0; where it has no inside spread (a one-cell island) it is level, so cold is
    all or nothing. Gentle and steep share what is left, steep taking
    `steep_fraction` of it. floor + gentle + steep + cold = 1 on
    dry land. `warmest_month_c` is the warmest month's mean at height z. Where `dry` is
    given, all three are 0 off dry land.
    """
    rules = rules or ShareRules()
    p = rules.profile_power
    z = np.asarray(z, dtype=np.float64)
    f = np.clip(np.asarray(floor_share, dtype=np.float64), 0.0, 1.0)
    warm = np.asarray(warmest_month_c, dtype=np.float64)
    inside = _inside_spread(z, spread_m, rules)

    above_m = (warm - TREE_LINE_C) / (lapse_c_per_km / 1000.0)      # tree line over the cell's mean
    level = inside <= 0.0
    q = above_m / np.where(level, 1.0, inside)
    base = np.clip(q * _profile_scale(p) + 1.0 / (p + 1.0), 0.0, 1.0)
    u_cold = np.where(level, np.where(above_m >= 0.0, 1.0, 0.0), base ** (1.0 / p))
    cold = np.clip(1.0 - np.maximum(u_cold, f), 0.0, 1.0)

    rest = np.clip(1.0 - f - cold, 0.0, 1.0)
    steep = rest * _steep_of(inside, rules)
    gentle = rest - steep
    on = _dry(dry, z.size)
    return np.where(on, gentle, 0.0), np.where(on, steep, 0.0), np.where(on, cold, 0.0)


def to_u16(parts, total: int = 65535) -> np.ndarray:
    """Whole-number shares from (K, N) fractions: each column sums to exactly `total`.

    Rows are kinds, columns cells; each column is scaled to sum to `total`, rounded down,
    and the units left over go to the largest remainders, ties to the lower row. A column
    of zeros (sea, lake) stays zeros. u16 by default; u8 where `total` fits in a byte.
    """
    x = np.asarray(parts, dtype=np.float64)
    col = x.sum(axis=0)
    x = np.where(col > 0, x / np.where(col > 0, col, 1.0), 0.0) * total
    base = np.floor(x)
    left = np.where(col > 0, total - base.sum(axis=0), 0.0).astype(np.int64)
    order = np.argsort(-(x - base), axis=0, kind="stable")    # ties keep the lower row first
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(x.shape[0])[:, None], axis=0)
    out = base + (rank < left)
    dtype = np.uint8 if total <= 255 else np.uint16
    return out.astype(dtype)


# --------------------------------------------------------------------------------------
# Climate zones inside a cell
# --------------------------------------------------------------------------------------


def _rain_spread(neighbours, dry, precipitation_mm):
    """SD of log annual rain over each cell and its dry land neighbours; 0 with none.

    Worked CHUNK cells at a time: done whole, the (N, 6) temporaries came to about 1 GB at
    6.2 million cells. Each cell's answer is its own row's, so the pieces change nothing.
    """
    nbr_all = np.asarray(neighbours)
    log_p = np.log(np.maximum(np.asarray(precipitation_mm, dtype=np.float64), 1.0))
    out = np.zeros(log_p.size)
    for a in range(0, log_p.size, CHUNK):
        nbr = nbr_all[a:a + CHUNK]
        own = log_p[a:a + CHUNK]
        ok = (nbr >= 0) & dry[np.where(nbr >= 0, nbr, 0)]
        ln = np.where(ok, log_p[np.where(ok, nbr, 0)], 0.0)
        count = 1.0 + ok.sum(axis=1)
        mean = (own + ln.sum(axis=1)) / count
        var = ((own - mean) ** 2
               + (np.where(ok, ln - mean[:, None], 0.0) ** 2).sum(axis=1)) / count
        out[a:a + CHUNK] = np.where(ok.any(axis=1), np.sqrt(var), 0.0)
    return out


def zones(grid, z, land, lake, floor_share, floor_height_m, band_height_m, temperature_season,
          precipitation_season, precipitation_mm, rules: ShareRules | None = None,
          lapse_c_per_km=LAPSE_C_PER_KM):
    """Up to three Koppen zones in each dry land cell: (zone_code (3, N) i8, zone_share (3, N) u8).

    Each dry cell is split into 5 heights x 3 rain levels = 15 parts. The heights are the
    floor and the four bands (weights floor share, then (1 - floor share) / 4 each), with
    temperature shifted `lapse_c_per_km` from the cell's height `z`. The rain levels scale every
    season's rain and the annual total by exp(-sqrt(3) s), 1, exp(+sqrt(3) s) (weights 1/6,
    2/3, 1/6), divided by their weighted mean so the cell keeps its rain; s is `rain_gain`
    x the SD of log annual rain over the cell and its dry land neighbours (0 with none).
    Each part is classified by `koppen.classify`, weights are summed by zone, and the three
    largest are kept (ties to the lower code), renormalised and rounded to sum to 255,
    largest first. Zones past the third are dropped. Empty slots, and every slot off dry land
    (sea, lake), are code -1, share 0; a zone whose share rounds to 0 is dropped too.
    """
    from terrain import koppen

    rules = rules or ShareRules()
    n = grid.cell_count
    dry = np.asarray(land, dtype=bool) & ~np.asarray(lake, dtype=bool)
    z = np.asarray(z, dtype=np.float64)
    f = np.clip(np.asarray(floor_share, dtype=np.float64), 0.0, 1.0)
    floor_h = np.asarray(floor_height_m, dtype=np.float64)
    band_h = np.asarray(band_height_m, dtype=np.float64)
    t_season = np.asarray(temperature_season)
    p_season = np.asarray(precipitation_season)
    p_annual = np.asarray(precipitation_mm, dtype=np.float64)

    spread = rules.rain_gain * _rain_spread(grid.neighbours, dry, p_annual)

    rain_w = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    n_zone = max(koppen.NAMES) + 1
    code = np.full((3, n), -1, dtype=np.int8)
    share = np.zeros((3, n), dtype=np.uint8)
    cells = np.flatnonzero(dry)
    step = max(1, koppen.CHUNK // 15)
    for a in range(0, cells.size, step):
        c = cells[a:a + step]
        m = c.size
        h = np.concatenate([floor_h[c][None, :], band_h[:, c]])             # (5, m)
        hw = np.concatenate([f[c][None, :], np.repeat(((1.0 - f[c]) / 4.0)[None, :], 4, 0)])
        k = np.sqrt(3.0) * spread[c]
        factor = np.stack([np.exp(-k), np.ones(m), np.exp(k)])               # (3, m)
        factor /= (rain_w[:, None] * factor).sum(axis=0)
        # Parts ordered (height, rain, cell); seasons first as koppen takes them.
        t = (t_season[:, c][:, None, None, :]
             - lapse_c_per_km / 1000.0 * (h - z[c])[None, :, None, :])
        t = np.broadcast_to(t, (t_season.shape[0], 5, 3, m)).reshape(-1, 15 * m)
        p = (p_season[:, c][:, None, None, :] * factor[None, None, :, :])
        p = np.broadcast_to(p, (p_season.shape[0], 5, 3, m)).reshape(-1, 15 * m)
        pa = np.broadcast_to(p_annual[c][None, :] * factor, (5, 3, m)).reshape(-1)
        lat = np.broadcast_to(np.asarray(grid.lat)[c], (15, m)).reshape(-1)
        k15 = koppen.classify(t, p, np.ones(15 * m, dtype=bool), lat, annual_precip_mm=pa)
        w15 = (hw[:, None, :] * rain_w[None, :, None]).reshape(-1)
        cell = np.broadcast_to(np.arange(m), (15, m)).reshape(-1)
        acc = np.bincount(cell * n_zone + k15.astype(np.int64), weights=w15,
                          minlength=m * n_zone).reshape(m, n_zone)
        acc = np.round(acc, 12)                     # sums in another order tie exactly
        top = np.argsort(-acc, axis=1, kind="stable")[:, :3]                  # ties: lower code
        top_w = np.take_along_axis(acc, top, axis=1).T                       # (3, m)
        top_w = np.where(top_w > 0, top_w, 0.0)
        s8 = to_u16(top_w, total=255)
        share[:, c] = s8
        code[:, c] = np.where(s8 > 0, top.T, -1).astype(np.int8)
    return code, share


# --------------------------------------------------------------------------------------
# All of it: what an Earth-size world ships
# --------------------------------------------------------------------------------------


def warmest_month_c(temperature_season) -> np.ndarray:
    """The warmest month's mean, (N,) f64: the peak of the twelve months
    `koppen.monthly_from_seasons` makes from the (4, N) seasons, the months Koppen
    classifies on. Worked CHUNK cells at a time."""
    from terrain import koppen

    t = np.asarray(temperature_season)
    out = np.empty(t.shape[1])
    for a in range(0, t.shape[1], CHUNK):
        out[a:a + CHUNK] = koppen.monthly_from_seasons(t[:, a:a + CHUNK]).max(axis=0)
    return out


DRY_FLOOR_RATIO = 0.5      # a floor needs this much of what the air could take from it
RIVER_USE = 0.1            # ...and may draw this part of its river's flow to get it


@njit(cache=True)
def _share_out(order, rec, want, allowed, give):
    """Walk every river from its springs down: each cell takes what it wants of what is
    allowed there, less what was taken above it."""
    taken = np.zeros(rec.shape[0])
    for k in range(order.shape[0] - 1, -1, -1):
        i = order[k]
        give[i] = min(want[i], max(allowed[i] - taken[i], 0.0))
        if rec[i] != i:
            taken[rec[i]] += taken[i] + give[i]


def watered_floor(grid, floor_share, floor_river, discharge_km3, lake, precipitation_mm,
                  pet_mm, receiver) -> np.ndarray:
    """(N,) f64: the part of each cell that is valley floor with enough water to farm.

    Valley floors are sized by drainage area, not flow, because flood plains outlive their
    rivers: a desert wadi has a wide floor and no water. A floor is watered where a year's
    water reaches `DRY_FLOOR_RATIO` of potential evaporation, the dry edge of rain-fed
    farming (the UNEP aridity index calls less than 0.5 semi-arid). What rain leaves short
    has to come from the river that made the floor: at any point, all that is taken there and
    upstream of it is at most `RIVER_USE` of the flow there (`discharge_km3`, down the flow
    tree `receiver`). Water goes to the upper reaches first, so a small stream waters the top
    of its valley and a river that gathers more on its way waters more below. Cells whose
    floor one river cell made share alike. Floor made by a lake is watered, at no cost to the
    river.
    """
    floor = np.asarray(floor_share, dtype=np.float64)
    river = np.asarray(floor_river)
    has = (floor > 0.0) & (river >= 0)
    at = np.maximum(river, 0)
    short_mm = np.maximum(DRY_FLOOR_RATIO * np.asarray(pet_mm, dtype=np.float64)
                          - np.asarray(precipitation_mm, dtype=np.float64), 0.0)
    by_lake = np.asarray(lake, dtype=bool)[at]
    want = np.where(has & ~by_lake, short_mm * 1e-6 * floor * grid.area, 0.0)      # km^3/yr
    n = floor.size
    wanted = np.bincount(at, weights=want, minlength=n)
    rec = np.ascontiguousarray(receiver, dtype=np.int32)
    order, give = np.empty(n, dtype=np.int32), np.empty(n)
    flow.build_order(rec, np.empty(n, dtype=np.int32), np.empty(n + 1, dtype=np.int64),
                     np.empty(n, dtype=np.int32), order)
    _share_out(order, rec, wanted, RIVER_USE * np.maximum(
        np.asarray(discharge_km3, dtype=np.float64), 0.0), give)
    part = (give / np.where(wanted > 0.0, wanted, 1.0))[at]
    part = np.where((short_mm <= 0.0) | by_lake, 1.0, part)
    return np.where(has, floor * part, 0.0)


def compute(grid, z, land, lake, receiver, discharge_km3, temperature_season,
            precipitation_season, precipitation_mm, rules: ShareRules | None = None,
            drainage_km2=None, lapse_c_per_km=LAPSE_C_PER_KM, spread_m=None,
            hydro=None) -> dict[str, np.ndarray]:
    """Every land-share field of the design's Part 5, keyed by its field name.

    share_floor, share_gentle, share_steep, share_cold  (N,) u16, parts of 65,535 adding up
                                    to exactly 65,535 on dry land (land, not lake)
    share_floor_watered (N,) u16    the part of share_floor with enough water to farm
                                    (`watered_floor`); not a fifth kind of ground
    floor_width_m   (N,) f32   the cell's own river's floor width, before spilling
    floor_height_m  (N,) f32   height of the floor
    floor_river     (N,) i32   the cell whose river (or lake) made most of the floor; -1 none
    band_height_m   (4, N) f32 mean height of four equal-area bands outside the floor
    zone_code       (3, N) i8  Koppen zones, largest first; -1 for an empty slot
    zone_share      (3, N) u8  their shares, adding up to 255 on dry land

    All are 0 off dry land, except floor_river and zone_code, which are -1. `receiver` is
    each cell's flow receiver (`flow.route(...).rec`), `discharge_km3` its river flow in
    km^3/yr and `drainage_km2` its drainage area, itself included, which rules that size
    floors by area need. The cold rule reads the warmest month (`warmest_month_c`) at the
    cell's height, cooling by `lapse_c_per_km`, which is the climate's own rate
    (`ClimateParams.lapse_rate_c_per_km`). `spread_m` is `neighbour_spread_m` of
    `z`, where the caller has it already, and `hydro` the `HydrologyParams` whose potential
    evaporation the watered floor reads. `rules` defaults to ShareRules(); Earth-size worlds
    use ShareRules.fitted().
    """
    from terrain import hydrology

    rules = rules or ShareRules()
    n = grid.cell_count
    z = np.asarray(z)
    dry = np.asarray(land, dtype=bool) & ~np.asarray(lake, dtype=bool)
    spread = neighbour_spread_m(z, grid.neighbours) if spread_m is None else spread_m
    floor, width_m, river = valley_floor(grid, z, land, lake, receiver, discharge_km3, rules,
                                         drainage_km2=drainage_km2, spread_m=spread)
    pet = hydrology.potential_evapotranspiration(
        np.mean(temperature_season, axis=0, dtype=np.float64),
        hydro or hydrology.HydrologyParams())
    watered = watered_floor(grid, floor, river, discharge_km3, lake, precipitation_mm, pet,
                            receiver)
    floor_h, bands = heights_inside(z, spread, floor, rules, dry=dry)
    gentle, steep, cold = split_dry_ground(z, spread, floor, warmest_month_c(temperature_season),
                                           rules, dry=dry, lapse_c_per_km=lapse_c_per_km)
    kinds = {"floor": np.where(dry, floor, 0.0), "gentle": gentle, "steep": steep,
             "cold": cold}
    u16 = np.empty((len(KINDS), n), dtype=np.uint16)
    for a in range(0, n, CHUNK):
        u16[:, a:a + CHUNK] = to_u16(np.stack([kinds[k][a:a + CHUNK] for k in KINDS]))
    del kinds, gentle, steep, cold
    code, share8 = zones(grid, z, land, lake, floor, floor_h, bands, temperature_season,
                         precipitation_season, precipitation_mm, rules, lapse_c_per_km)
    out = {f"share_{k}": u16[i].copy() for i, k in enumerate(KINDS)}
    # As a part of the stored floor, so rounding can never put it above.
    out["share_floor_watered"] = np.round(
        out["share_floor"] * (watered / np.where(floor > 0.0, floor, 1.0))).astype(np.uint16)
    out.update(floor_width_m=width_m, floor_height_m=floor_h, floor_river=river,
               band_height_m=bands, zone_code=code, zone_share=share8)
    return out
