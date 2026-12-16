"""Land shares inside a cell: the valley floor.

Every world here is a small Goldberg grid stretched so its cells are Earth-sized (~9.8 km
apart, ~83 km^2), with heights, land, lakes, receivers and flow set by hand so each answer
is known.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import shares  # noqa: E402
from terrain.grid import build_goldberg, radius_for_cell_km  # noqa: E402

KM3_TO_M3S = 31.69
RULES = shares.ShareRules()


@pytest.fixture(scope="module")
def g():
    return build_goldberg(16, radius_km=radius_for_cell_km(16, 9.8))


def _centre(g):
    """The cell furthest from any pentagon, so its rings are whole hexagons."""
    d = g.xyz @ g.xyz[:12].T
    return int(np.argmin(d.max(axis=1)))


def _rings(g, c, k):
    """Cells by hop count from c: rings[0] = [c], rings[1] = its neighbours, ..."""
    hop = np.full(g.cell_count, -1)
    hop[c] = 0
    rings = [np.array([c])]
    for r in range(1, k + 1):
        nxt = g.neighbours[rings[-1]].ravel()
        nxt = np.unique(nxt[nxt >= 0])
        nxt = nxt[hop[nxt] < 0]
        hop[nxt] = r
        rings.append(nxt)
    return rings


def _km(g, a, b):
    dot = np.clip(g.xyz[b] @ g.xyz[a], -1.0, 1.0)
    return g.radius_km * np.arccos(dot)


def _plain(g, z0=10.0):
    """Flat dry land everywhere, no lakes, no flow; each cell drains to its first neighbour."""
    n = g.cell_count
    z = np.full(n, z0, dtype=np.float32)
    land = np.ones(n, dtype=bool)
    lake = np.zeros(n, dtype=bool)
    receiver = g.neighbours[:, 0].astype(np.int32)
    discharge = np.zeros(n, dtype=np.float32)
    return z, land, lake, receiver, discharge


def _km3_for_width(width_km):
    """Discharge giving `width_km` of floor on level ground."""
    q = (width_km / RULES.width_km) ** (1.0 / RULES.width_power)
    return q / KM3_TO_M3S


def _run(g, z, land, lake, receiver, discharge, rules=RULES):
    return shares.valley_floor(g, z, land, lake, receiver, discharge, rules)


# --------------------------------------------------------------------------------------
# Width
# --------------------------------------------------------------------------------------


def test_neighbour_spread_counts_sea_as_zero_and_skips_padding():
    nbr = np.array([[1, 2, -1], [0, -1, -1], [0, -1, -1]], dtype=np.int32)
    z = np.array([30.0, -500.0, 60.0], dtype=np.float32)
    s = shares.neighbour_spread_m(z, nbr)
    assert s[0] == pytest.approx(np.std([30.0, 0.0, 60.0]), rel=1e-6)
    assert s[1] == pytest.approx(np.std([0.0, 30.0]), rel=1e-6)


def test_more_flow_never_narrows_a_floor():
    q = np.logspace(-2, 5, 200)
    for spread in (0.0, 50.0, 500.0):
        w = shares.floor_width_km(q, np.full_like(q, spread), RULES)
        assert (w > 0).all()
        assert (np.diff(w) > 0).all(), f"narrower with more flow at spread {spread}"


def test_steep_country_narrows_a_floor():
    q = np.full(3, 100.0)
    w = shares.floor_width_km(q, np.array([0.0, 50.0, 500.0]), RULES)
    assert (np.diff(w) < 0).all()
    assert w[0] == pytest.approx(RULES.width_km * 100.0 ** RULES.width_power, rel=1e-9)
    half = shares.floor_width_km(q[:1], np.array([RULES.confine_m]), RULES)
    assert half[0] == pytest.approx(w[0] / 2.0, rel=1e-9)


# --------------------------------------------------------------------------------------
# Own share and spilling
# --------------------------------------------------------------------------------------


def test_a_small_streams_share_is_width_times_length_over_area(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = 2.0                                  # ~63 m3/s, about 1 km of floor
    share, width_m, river = _run(g, z, land, lake, rec, q)

    width = RULES.width_km * (2.0 * KM3_TO_M3S) ** RULES.width_power
    step = _km(g, c, rec[c])
    expect = width * RULES.river_length * step / g.area[c]
    assert share[c] == pytest.approx(expect, rel=1e-6)
    assert width_m[c] == pytest.approx(width * 1000.0, rel=1e-5)
    assert river[c] == c
    others = np.arange(g.cell_count) != c
    assert (share[others] == 0).all() and (river[others] == -1).all()
    assert (width_m[others] == 0).all()


def test_a_wide_floor_spills_onto_low_ground(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = _km3_for_width(30.0)
    share, width_m, river = _run(g, z, land, lake, rec, q)

    assert width_m[c] == pytest.approx(30_000.0, rel=1e-4)
    assert share[c] == 1.0 and river[c] == c
    ring1 = _rings(g, c, 1)[1]
    assert (share[ring1] > 0).all()
    assert (river[ring1] == c).all()
    assert (width_m[ring1] == 0).all(), "a spilled-on cell has no river of its own"
    # Nothing past where the floor reaches: half the width plus half a cell.
    spacing = g.arc_dist[c][g.neighbours[c] >= 0].mean()
    far = _km(g, c, np.arange(g.cell_count)) > 15.0 + spacing / 2.0 + 1e-3
    assert (share[far] == 0).all()


def test_spilled_cover_is_how_far_the_half_width_reaches_past_the_cell(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    j = _rings(g, c, 1)[1][0]
    d = float(_km(g, c, j))
    q[c] = _km3_for_width(2.0 * d)              # half width reaches j's centre: cover ~0.5
    share, _, river = _run(g, z, land, lake, rec, q)

    w = RULES.width_km * (float(q[c]) * KM3_TO_M3S) ** RULES.width_power
    s = g.arc_dist[c][g.neighbours[c] >= 0].astype(np.float64).mean()
    expect = np.clip((w / 2 - (d - s / 2)) / s, 0.0, 1.0)
    assert 0.2 < expect < 0.8
    assert share[j] == pytest.approx(expect, rel=1e-6)
    assert river[j] == c


def test_a_floor_covers_at_most_its_whole_cell(g):
    """Cover stops at 1: a larger river covering a cell wholly is not outdone by a smaller one
    whose unclipped cover there would be greater."""
    z, land, lake, rec, q = _plain(g)
    big = _centre(g)
    small = int(g.neighbours[big, 0])
    q[big] = _km3_for_width(60.0)               # covers `small` by ~2.6 cells unclipped
    q[small] = _km3_for_width(50.0)             # covers itself by ~3.0 cells unclipped
    share, _, river = _run(g, z, land, lake, rec, q)
    assert share[small] == 1.0
    assert river[small] == big


def test_a_cell_that_is_its_own_receiver_uses_its_spacing(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    rec[c] = c
    q[c] = 2.0
    share, _, river = _run(g, z, land, lake, rec, q)
    width = RULES.width_km * (2.0 * KM3_TO_M3S) ** RULES.width_power
    s = g.arc_dist[c][g.neighbours[c] >= 0].astype(np.float64).mean()
    assert share[c] == pytest.approx(width * RULES.river_length * s / g.area[c], rel=1e-6)
    assert river[c] == c


def test_spill_stays_below_its_height_limit(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = _km3_for_width(30.0)
    limit = RULES.reach_m * (q[c] * KM3_TO_M3S) ** RULES.reach_power
    ring1 = _rings(g, c, 1)[1]
    high, low = ring1[0], ring1[1]
    z[high] = z[c] + limit + 1.0
    z[low] = z[c] + limit - 1.0
    share, _, river = _run(g, z, land, lake, rec, q)
    assert share[high] == 0 and river[high] == -1
    assert share[low] > 0 and river[low] == c


def test_spill_never_enters_water(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = _km3_for_width(40.0)
    rings = _rings(g, c, 2)

    share, _, _ = _run(g, z, land, lake, rec, q)
    assert (share[rings[2]] > 0).all(), "control: ring 2 is reached over land"

    # A moat of sea around the river cell: nothing beyond it gets floor.
    land_m = land.copy()
    land_m[rings[1]] = False
    z_m = z.copy()
    z_m[rings[1]] = -50.0
    share, _, river = _run(g, z_m, land_m, lake, rec, q)
    assert share[c] == 1.0
    assert (share[rings[1]] == 0).all() and (river[rings[1]] == -1).all()
    assert (share[rings[2]] == 0).all()

    # A moat of lake (still land): ring 2 gets only its own lakeshore strip, no spill.
    lake_m = lake.copy()
    lake_m[rings[1]] = True
    share, _, river = _run(g, z, land, lake_m, rec, q)
    assert (share[rings[1]] == 0).all() and (river[rings[1]] == -1).all()
    for j in rings[2]:
        on_lake = lake_m[np.where(g.neighbours[j] >= 0, g.neighbours[j], 0)] & (g.neighbours[j] >= 0)
        shore = g.edge_len[j][on_lake].astype(np.float64).sum() * RULES.shore_km / g.area[j]
        assert share[j] == pytest.approx(shore, rel=1e-6), "floor passed on through a lake"
        assert river[j] in rings[1]

    # A lake beside it stays 0 too.
    lake_l = lake.copy()
    lake_l[rings[1][0]] = True
    share, width_m, river = _run(g, z, land, lake_l, rec, q)
    assert share[rings[1][0]] == 0 and river[rings[1][0]] == -1
    assert width_m[rings[1][0]] == 0


def test_spill_is_connected(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = _km3_for_width(60.0)
    rings = _rings(g, c, 3)

    share, _, _ = _run(g, z, land, lake, rec, q)
    assert (share[rings[3]] > 0).any(), "control: ring 3 is reached on open ground"

    z[rings[2]] = z[c] + 1000.0                 # a ridge all the way round
    share, _, _ = _run(g, z, land, lake, rec, q)
    assert (share[rings[1]] > 0).all()
    assert (share[rings[2]] == 0).all()
    assert (share[rings[3]] == 0).all(), "floor jumped the ridge"


def test_the_larger_river_names_a_shared_floor(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    ring1 = _rings(g, c, 1)[1]
    # Two rivers either side of c, both far too wide for a cell: c is wholly floor from both.
    a = ring1[0]
    b = next(j for j in ring1 if j not in g.neighbours[a] and j != a)
    # The larger river has the higher id, so its win cannot come from the id tie-break.
    large, small = max(a, b), min(a, b)
    q[large] = _km3_for_width(100.0)
    q[small] = _km3_for_width(80.0)
    share, _, river = _run(g, z, land, lake, rec, q)
    assert share[c] == 1.0
    assert river[c] == large
    assert river[small] == large, "the smaller river's own cell lies in the larger's floor"


def test_a_desert_cell_keeps_a_through_rivers_floor(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    q[c] = 10.0                                  # a river from wetter country upstream
    share, _, river = _run(g, z, land, lake, rec, q)
    assert share[c] > 0.1 and river[c] == c

    q[c] = 1e-4                                  # the desert's own trickle
    share, _, _ = _run(g, z, land, lake, rec, q)
    assert 0 < share[c] < 0.005


def test_a_lakeshore_has_a_strip_of_floor(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    s = 2
    L = g.neighbours[c, s]
    lake[L] = True
    q[L] = 5.0                                   # the lake carries flow; it is still water
    share, width_m, river = _run(g, z, land, lake, rec, q)
    expect = g.edge_len[c, s] * RULES.shore_km / g.area[c]
    assert share[c] == pytest.approx(expect, rel=1e-6)
    assert river[c] == L
    assert width_m[c] == 0
    assert share[L] == 0 and river[L] == -1 and width_m[L] == 0


def test_share_stays_within_the_cell(g):
    rng = np.random.default_rng(7)
    n = g.cell_count
    for _ in range(5):
        z = rng.normal(100.0, 300.0, n).astype(np.float32)
        land = z > 0
        lake = land & (rng.random(n) < 0.1)
        rec = g.neighbours[np.arange(n), rng.integers(0, 5, n)].astype(np.int32)
        q = (10.0 ** rng.uniform(-5, 5, n)).astype(np.float32)
        q[rng.random(n) < 0.1] = 0.0
        share, width_m, river = _run(g, z, land, lake, rec, q)
        dry = land & ~lake
        assert np.isfinite(share).all()
        assert (share >= 0).all() and (share <= 1).all()
        assert (share[~dry] == 0).all() and (river[~dry] == -1).all()
        assert (width_m[~dry] == 0).all()
        assert ((river >= 0) == (share > 0)).all()
        assert share.dtype == np.float64 and width_m.dtype == np.float32
        assert river.dtype == np.int32


def test_a_cell_ringed_by_lake_and_a_world_with_no_lakes(g):
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    ring1 = _rings(g, c, 1)[1]
    lake[ring1] = True
    share, _, river = _run(g, z, land, lake, rec, q)
    expect = g.edge_len[c].sum() * RULES.shore_km / g.area[c]
    assert share[c] == pytest.approx(expect, rel=1e-6)
    e = g.edge_len[c]
    longest = g.neighbours[c][e == e.max()]
    assert river[c] == longest.min(), "the lake with the longest shore, ties to the lower id"

    lake[:] = False
    q[:] = 0.01
    share, _, river = _run(g, z, land, lake, rec, q)
    assert (share > 0).all() and (river == np.arange(g.cell_count)).all()
