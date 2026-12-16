"""Land shares inside a cell: how much of each land cell is which kind of ground.

An Earth-size cell is about 10 km across, too coarse to show the river valleys most people
live in. So each dry land cell (land, not lake) says what share of it is valley floor, how
wide its own river's floor is, and which river made the floor. The other kinds -- cold,
gentle and steep ground -- follow in later steps. All fields are 0 (or -1) off dry land.

The rule numbers are provisional, to be fitted on real elevation maps. See the design,
docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md, Part 4.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit

KINDS = ("floor", "gentle", "steep", "cold")

KM3_PER_YR_TO_M3_PER_S = 31.69


@dataclasses.dataclass(frozen=True)
class ShareRules:             # provisional until Task 10 replaces them
    width_km: float = 0.2     # floor width at 1 m3/s on level ground
    width_power: float = 0.4
    confine_m: float = 100.0  # neighbour spread that halves the width
    river_length: float = 1.0  # river length in a cell over the step to its receiver
    reach_m: float = 2.0      # how far above its river a floor may lie at 1 m3/s
    reach_power: float = 0.3
    shore_km: float = 0.5
    spread_gain: float = 0.8  # height spread inside a cell over the spread between neighbours
    profile_power: float = 1.5
    steep_m: float = 150.0    # inside spread at which 63% of dry ground is steep
    steep_power: float = 1.0
    rain_gain: float = 0.9    # log-rain spread inside a cell over the spread between neighbours


def neighbour_spread_m(z, nbr) -> np.ndarray:
    """Standard deviation of height over a cell and its neighbours, sea counted as 0 m.

    Padding slots (-1, the pentagons' sixth) are skipped. Population SD, f64.
    """
    h = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
    nbr = np.asarray(nbr)
    ok = nbr >= 0
    hn = np.where(ok, h[np.where(ok, nbr, 0)], 0.0)
    count = 1.0 + ok.sum(axis=1)
    mean = (h + hn.sum(axis=1)) / count
    var = ((h - mean) ** 2 + (np.where(ok, hn - mean[:, None], 0.0) ** 2).sum(axis=1)) / count
    return np.sqrt(var)


def floor_width_km(flow_m3s, spread_m, rules: ShareRules) -> np.ndarray:
    """Valley floor width: a power of flow, halved where the neighbours spread `confine_m`."""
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

    `order` lists the sources greatest flow first, so where two floors cover a cell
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


def valley_floor(grid, z, land, lake, receiver, discharge_km3, rules: ShareRules | None = None):
    """Valley floor in every dry land cell: (share, width_m, river).

    share    (N,) f64 0..1   floor's share of the cell
    width_m  (N,) f32        the cell's OWN river's floor width in metres, before
                             spilling; 0 where the cell has no flow of its own, so a cell
                             that only gets floor spilled from a neighbour reports 0 here
                             and names the source in `river`
    river    (N,) i32        the cell whose river (or lake) made the floor; -1 if none

    Own floor = width x `river_length` x step to the receiver / area, for every dry cell
    with flow, using its own discharge; plus a `shore_km` strip along every edge shared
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
    spread = neighbour_spread_m(z, nbr)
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

    # Spilling, greatest flow first, ties to the lower id.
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
