"""Land shares inside a cell: the valley floor.

Every world here is a small Goldberg grid stretched so its cells are Earth-sized (~9.8 km
apart, ~83 km^2), with heights, land, lakes, receivers and flow set by hand so each answer
is known.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import dataclasses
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


def test_a_dry_channel_gets_a_least_flow_from_its_drainage_area(g):
    """Sized by the larger of flow and area, a channel with no flow (an ephemeral desert
    river) still gets a floor, from `least_flow` x its drainage area; a wetter river keeps
    its own flow."""
    rules = dataclasses.replace(RULES, floor_by="flow_or_area", least_flow=0.002)
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    area = np.full(g.cell_count, 83.0)
    area[c] = 50_000.0                           # 100 m3/s at the least flow
    share, width_m, river = shares.valley_floor(g, z, land, lake, rec, q, rules,
                                                drainage_km2=area)
    width = rules.width_km * 100.0 ** rules.width_power
    assert width_m[c] == pytest.approx(width * 1000.0, rel=1e-5)
    assert river[c] == c and share[c] > 0
    small = shares.floor_width_km(0.002 * 83.0, 0.0, rules)
    others = np.arange(g.cell_count) != c
    np.testing.assert_allclose(width_m[others], small * 1000.0, rtol=1e-5)

    q[c] = 500.0 / KM3_TO_M3S                    # more than the least flow: its own counts
    _, width_m, _ = shares.valley_floor(g, z, land, lake, rec, q, rules, drainage_km2=area)
    assert width_m[c] == pytest.approx(rules.width_km * 500.0 ** rules.width_power * 1000.0,
                                       rel=1e-5)
    # Sized by flow, a dry channel has no floor; rules that read the area need it.
    q[c] = 0.0
    assert shares.valley_floor(g, z, land, lake, rec, q, RULES, drainage_km2=area)[0][c] == 0.0
    with pytest.raises(ValueError, match="drainage"):
        shares.valley_floor(g, z, land, lake, rec, q, rules)


def test_floors_sized_by_drainage_area_ignore_the_flow(g):
    """`floor_by="area"`: width and spill height read the drainage area in km^2 where the
    flow rules read m3/s, so `width_km` is the width at 1 km^2. The flow plays no part."""
    rules = dataclasses.replace(RULES, floor_by="area")
    z, land, lake, rec, q = _plain(g)
    c = _centre(g)
    area = np.full(g.cell_count, 83.0)
    area[c] = 2_000.0
    for flow in (0.0, 3.0, 3_000.0):             # km3/yr: none, some, far more than the area
        q[:] = flow
        share, width_m, river = shares.valley_floor(g, z, land, lake, rec, q, rules,
                                                    drainage_km2=area)
        assert width_m[c] == pytest.approx(
            rules.width_km * 2_000.0 ** rules.width_power * 1000.0, rel=1e-5)
        assert width_m[0] == pytest.approx(
            rules.width_km * 83.0 ** rules.width_power * 1000.0, rel=1e-5)
        assert river[c] == c
    # The same floors as flow rules handed the area as if it were the flow.
    as_flow = shares.valley_floor(g, z, land, lake, rec, area / KM3_TO_M3S,
                                  dataclasses.replace(RULES, floor_by="flow"))
    got = shares.valley_floor(g, z, land, lake, rec, q, rules, drainage_km2=area)
    for a, b in zip(got, as_flow):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    with pytest.raises(ValueError, match="drainage"):
        shares.valley_floor(g, z, land, lake, rec, q, rules)


def test_an_unknown_floor_size_is_refused():
    with pytest.raises(ValueError, match="floor_by"):
        shares.ShareRules(floor_by="width")


def test_the_fitted_rules_size_floors_by_area_and_reach_as_the_measure():
    """The fit sized floors by drainage area; `reach_m` is the measure's own coefficient
    (realland.FLOOR_REACH_A, 0.631 m per km^0.6), since the fit is flat from 0.46 m up."""
    from terrain import realland

    got = shares.ShareRules.fitted()
    assert got.floor_by == "area"
    assert got.reach_m == pytest.approx(realland.FLOOR_REACH_A, abs=5e-4)
    assert got.reach_power == realland.FLOOR_REACH_POWER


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


# --------------------------------------------------------------------------------------
# Heights inside a cell, and the other three kinds
# --------------------------------------------------------------------------------------

P = RULES.profile_power


def _q(u, p=P):
    """The height profile by ground rank, written out from the design."""
    s = np.sqrt(1.0 / (2 * p + 1) - 1.0 / (p + 1) ** 2)
    return (u ** p - 1.0 / (p + 1)) / s


def _cells(n, **cols):
    return {k: np.full(n, v, dtype=np.float64) for k, v in cols.items()}


def test_the_profile_has_mean_zero_and_unit_spread():
    edges = np.linspace(0.0, 1.0, 20001)
    for p in (0.5, 1.0, 1.5, 3.0):
        m = shares.profile_mean(edges[:-1], edges[1:], p)
        assert abs(m.mean()) < 1e-9
        assert np.sqrt((m ** 2).mean()) == pytest.approx(1.0, abs=1e-3)
        assert (np.diff(m) > 0).all(), "higher ranks stand higher"
        assert shares.profile_mean(0.0, 1.0, p) == pytest.approx(0.0, abs=1e-12)
        # A mean over a span matches the profile sampled across it.
        u = np.linspace(0.2, 0.7, 200001)
        assert shares.profile_mean(0.2, 0.7, p) == pytest.approx(_q(u, p).mean(), abs=1e-4)
        # An empty span is the profile at that rank.
        assert shares.profile_mean(0.0, 0.0, p) == pytest.approx(_q(0.0, p), abs=1e-12)


def test_bands_rise_and_average_back_to_the_cell():
    z = np.array([50.0, 300.0, 1200.0, 2500.0, 4000.0])
    spread = np.array([10.0, 80.0, 300.0, 600.0, 900.0])
    for f in (0.0, 0.1, 0.5, 1.0):
        share = np.full(z.size, f)
        floor, bands = shares.heights_inside(z, spread, share, RULES)
        assert floor.shape == z.shape and bands.shape == (4, z.size)
        assert floor.dtype == np.float32 and bands.dtype == np.float32
        assert (np.diff(bands, axis=0) >= 0).all()
        assert (floor <= bands[0] + 1e-3).all()
        back = f * floor.astype(np.float64) + (1 - f) * bands.astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(back, z, atol=0.01)
        if f < 1.0:
            assert (bands[3] > bands[0]).all(), "real spread gives real bands"
    # A cell (almost) all floor: the bands sit at the floor height, which is z.
    for f in (1.0, 0.9995):
        floor, bands = shares.heights_inside(z, spread, np.full(z.size, f), RULES)
        np.testing.assert_array_equal(floor, z.astype(np.float32))
        np.testing.assert_array_equal(bands, np.broadcast_to(floor, (4, z.size)))


def test_low_coasts_and_ground_below_the_sea_stay_finite_and_ordered():
    z = np.array([-5.0, 0.0, 1.0])
    spread = np.full(3, 200.0)
    for f in (0.0, 0.3):
        floor, bands = shares.heights_inside(z, spread, np.full(3, f), RULES)
        assert np.isfinite(floor).all() and np.isfinite(bands).all()
        assert (np.diff(bands, axis=0) >= 0).all()
        assert (floor <= bands[0] + 1e-3).all()
        above = z >= 0
        assert (floor[above] >= 0).all() and (bands[:, above] >= 0).all()
        back = f * floor.astype(np.float64) + (1 - f) * bands.astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(back, z, atol=0.01)
        assert bands[0, 0] < -5.0, "ground below the sea keeps its spread"
    floor, _ = shares.heights_inside(z, spread, np.zeros(3), RULES)
    assert floor[2] == pytest.approx(0.0, abs=1e-3), "the lowest ground of a 1 m cell is at the sea"
    # Many low cells where the limit binds: none of their ground dips below 0 m.
    z = np.linspace(0.0, 50.0, 5001)
    for f in (0.0, 0.2):
        floor, bands = shares.heights_inside(z, np.full(z.size, 500.0), np.full(z.size, f), RULES)
        assert (floor >= 0).all() and (bands >= 0).all()


def test_a_one_cell_island_has_level_bands():
    z = np.array([5.0, 700.0, 300.0])
    for f in (0.0, 0.4):
        floor, bands = shares.heights_inside(z, np.zeros(3), np.full(3, f), RULES)
        np.testing.assert_allclose(floor, z)
        np.testing.assert_allclose(bands, np.broadcast_to(z, (4, 3)))
    _, _, cold = shares.split_dry_ground(z, np.zeros(3), np.zeros(3),
                                         np.array([9.9, 10.1, 10.0]), RULES)
    np.testing.assert_allclose(cold, [1.0, 0.0, 0.0])    # exactly 10 C is not cold


def test_cold_ground_is_the_part_above_the_tree_line():
    # Warmest month 16.5 C at 1000 m: the 10 C line is at 2000 m.
    spread = 900.0
    inside = RULES.spread_gain * spread
    u = (np.arange(400000) + 0.5) / 400000
    expect = ((1000.0 + inside * _q(u)) > 2000.0).mean()
    assert 0.02 < expect < 0.5
    c = _cells(1, z=1000.0, spread=spread, f=0.0, w=16.5)
    gentle, steep, cold = shares.split_dry_ground(c["z"], c["spread"], c["f"], c["w"], RULES)
    assert cold[0] == pytest.approx(expect, abs=1e-4)
    assert gentle[0] + steep[0] + cold[0] == pytest.approx(1.0)
    # All warm: no cold ground.
    _, _, cold = shares.split_dry_ground(c["z"], c["spread"], c["f"], c["w"] + 20.0, RULES)
    assert cold[0] == 0.0
    # Below 10 C even at the lowest ground: all of it is cold.
    gentle, steep, cold = shares.split_dry_ground(c["z"], c["spread"], c["f"], np.full(1, 2.0),
                                                  RULES)
    assert cold[0] == pytest.approx(1.0) and gentle[0] == 0.0 and steep[0] == 0.0


def test_floor_in_a_cold_cell_stays_floor():
    c = _cells(1, z=1000.0, spread=900.0, w=2.0)
    for f in (0.0, 0.4, 1.0):
        gentle, steep, cold = shares.split_dry_ground(c["z"], c["spread"], np.full(1, f), c["w"],
                                                      RULES)
        assert cold[0] == pytest.approx(1.0 - f)
        assert gentle[0] == 0.0 and steep[0] == 0.0
    # Part cold: floor takes the lowest ranks, so a floor reaching past the tree line
    # leaves only the ranks above it as cold.
    w = np.full(1, 16.5)
    _, _, cold0 = shares.split_dry_ground(c["z"], c["spread"], np.zeros(1), w, RULES)
    u_cold = 1.0 - cold0[0]
    f = np.full(1, u_cold + 0.5 * cold0[0])
    gentle, steep, cold = shares.split_dry_ground(c["z"], c["spread"], f, w, RULES)
    assert cold[0] == pytest.approx(1.0 - f[0])
    assert gentle[0] == 0.0 and steep[0] == 0.0


def test_inside_spread_is_a_power_of_neighbour_spread_plus_a_floor():
    """inside = spread_floor_m + spread_gain x 100 m x (spread / 100 m) ** spread_power,
    which is spread_gain x spread with the defaults."""
    s = np.array([0.0, 1.0, 10.0, 100.0, 1000.0])
    z = np.full(s.size, 5_000.0)                 # high enough that the sea limit never binds
    np.testing.assert_allclose(shares._inside_spread(z, s, RULES), RULES.spread_gain * s)
    r = dataclasses.replace(RULES, spread_gain=1.2, spread_power=0.7, spread_floor_m=4.0)
    np.testing.assert_allclose(shares._inside_spread(z, s, r),
                               4.0 + 1.2 * 100.0 * (s / 100.0) ** 0.7)
    # The sea limit still holds: a low coast's lowest ground stays at or above 0 m.
    floor, _ = shares.heights_inside(np.array([2.0]), np.array([300.0]), np.zeros(1), r)
    assert floor[0] >= 0.0


def test_steeper_country_has_more_steep_ground():
    spread = np.array([0.0, 20.0, 100.0, 300.0, 1000.0])
    n = spread.size
    z = np.full(n, 3000.0)
    f = np.full(n, 0.2)
    w = np.full(n, 40.0)                                    # warm everywhere: no cold
    gentle, steep, cold = shares.split_dry_ground(z, spread, f, w, RULES)
    assert (cold == 0).all()
    assert (np.diff(steep / (gentle + steep)) > 0).all()
    inside = RULES.spread_gain * spread
    expect = 0.8 * (1.0 - np.exp(-(inside / RULES.steep_m) ** RULES.steep_power))
    np.testing.assert_allclose(steep, expect, rtol=1e-12)
    np.testing.assert_allclose(gentle + steep, 0.8)


def test_the_steep_fraction_is_the_one_split_dry_ground_applies():
    """`steep_fraction` is the steep part of the ground outside the floor before cold ground
    is taken out, 1 - exp(-(inside / steep_m)**steep_power). `split_dry_ground` gives steep
    exactly that part of what cold leaves, so the formula lives in one place."""
    rng = np.random.default_rng(11)
    n = 50_000
    z = rng.uniform(-50, 5000, n)
    spread = rng.uniform(0, 1500, n) * (rng.random(n) > 0.05)
    f = rng.random(n) ** 3
    w = rng.uniform(-20, 35, n)
    for rules in (RULES, shares.ShareRules.fitted()):
        gentle, steep, cold = shares.split_dry_ground(z, spread, f, w, rules)
        frac = shares.steep_fraction(z, spread, rules)
        inside = shares._inside_spread(z, spread, rules)
        np.testing.assert_array_equal(
            frac, 1.0 - np.exp(-(inside / rules.steep_m) ** rules.steep_power))
        np.testing.assert_array_equal(steep, np.clip(1.0 - f - cold, 0.0, 1.0) * frac)


def test_a_cold_steep_cell_is_still_steep_outside_its_floor():
    """Above the tree line cold ground takes nearly everything, so `share_steep` is about 0
    there, but the ground is as steep as ever. `steep_fraction` does not see the cold."""
    c = _cells(1, z=3000.0, spread=900.0, f=0.05, w=2.0)          # cold all the way down
    gentle, steep, cold = shares.split_dry_ground(c["z"], c["spread"], c["f"], c["w"], RULES)
    assert cold[0] == pytest.approx(0.95) and steep[0] == 0.0 and gentle[0] == 0.0
    frac = shares.steep_fraction(c["z"], c["spread"], RULES)
    assert frac[0] > 0.9
    # The same cell warm: steep is that fraction of the ground outside the floor.
    _, steep, _ = shares.split_dry_ground(c["z"], c["spread"], c["f"], c["w"] + 40.0, RULES)
    assert steep[0] == pytest.approx(0.95 * frac[0], rel=1e-12)


def test_shares_add_up_exactly():
    rng = np.random.default_rng(7)
    n = 100_000
    z = rng.uniform(-50, 5000, n)
    spread = rng.uniform(0, 1500, n) * (rng.random(n) > 0.05)
    f = rng.random(n) ** 3
    f[rng.random(n) < 0.05] = 1.0
    f[rng.random(n) < 0.05] = 0.0
    w = rng.uniform(-20, 35, n)
    dry = rng.random(n) > 0.1
    gentle, steep, cold = shares.split_dry_ground(z, spread, f, w, RULES, dry=dry)
    parts = np.stack([np.where(dry, f, 0.0), gentle, steep, cold])
    assert (parts >= 0).all()
    np.testing.assert_allclose(parts[:, dry].sum(axis=0), 1.0, atol=1e-12)
    assert (parts[:, ~dry] == 0).all()

    u = shares.to_u16(parts)
    assert u.dtype == np.uint16 and u.shape == parts.shape
    total = u.astype(np.int64).sum(axis=0)
    assert (total[dry] == 65535).all()
    assert (total[~dry] == 0).all(), "a column of zeros stays zeros"
    assert (np.abs(u - parts * 65535) < 1.0).all()

    # Largest remainder, ties to the lower row; and a total of 255 for byte shares.
    third = np.full((3, 1), 1.0 / 3.0)
    np.testing.assert_array_equal(shares.to_u16(third, total=255)[:, 0], [85, 85, 85])
    quarters = np.array([[0.25], [0.25], [0.25], [0.25]])
    np.testing.assert_array_equal(shares.to_u16(quarters, total=255)[:, 0], [64, 64, 64, 63])
    np.testing.assert_array_equal(shares.to_u16(np.array([[0.1], [0.9]]), total=255)[:, 0],
                                  [26, 229])

    floor, bands = shares.heights_inside(z, spread, f, RULES, dry=dry)
    assert (floor[~dry] == 0).all() and (bands[:, ~dry] == 0).all()


# --------------------------------------------------------------------------------------
# Climate zones inside a cell
# --------------------------------------------------------------------------------------

from terrain import koppen  # noqa: E402

# A warm, wet climate: four seasons, rate in mm per year like the annual field.
WARM_T = np.array([22.0, 28.0, 24.0, 18.0])
WET_P = np.array([1500.0, 1700.0, 1500.0, 1300.0])


def _climate(n, t=WARM_T, p=WET_P):
    ts = np.repeat(np.asarray(t, dtype=np.float64)[:, None], n, axis=1)
    ps = np.repeat(np.asarray(p, dtype=np.float64)[:, None], n, axis=1)
    return ts, ps, ps.mean(axis=0)


def _flat_world(g, z0=200.0, f=0.2):
    n = g.cell_count
    z = np.full(n, z0)
    land = np.ones(n, dtype=bool)
    lake = np.zeros(n, dtype=bool)
    share = np.full(n, f)
    floor = np.full(n, z0, dtype=np.float32)
    bands = np.full((4, n), z0, dtype=np.float32)
    return z, land, lake, share, floor, bands


def _check_layout(code, share):
    assert code.dtype == np.int8 and share.dtype == np.uint8
    assert code.shape == share.shape and code.shape[0] == 3


def test_a_uniform_cell_has_one_zone_the_cells_own(g):
    z, land, lake, f, floor, bands = _flat_world(g)
    ts, ps, pa = _climate(g.cell_count)
    code, share = shares.zones(g, z, land, lake, f, floor, bands, ts, ps, pa, RULES)
    _check_layout(code, share)
    own = koppen.classify(ts, ps, land, g.lat, annual_precip_mm=pa)
    np.testing.assert_array_equal(code[0], own)
    assert (share[0] == 255).all()
    assert (code[1:] == -1).all() and (share[1:] == 0).all()


def test_a_tall_cell_mixes_zones_by_height(g):
    c = _centre(g)
    z, land, lake, f, floor, bands = _flat_world(g, z0=1700.0, f=0.2)
    floor[c] = 300.0
    bands[:, c] = [900.0, 1500.0, 2400.0, 4000.0]          # the climb inside the cell
    ts, ps, pa = _climate(g.cell_count)
    code, share = shares.zones(g, z, land, lake, f, floor, bands, ts, ps, pa, RULES)
    zc, sc = code[:, c], share[:, c]
    assert (zc[:2] >= 0).all() and zc[0] != zc[1], "two or more zones"
    assert (np.diff(sc.astype(int)) <= 0).all(), "largest first"
    # Expected weights from classifying the five heights by hand at 6.5 C per km.
    h = np.array([300.0, 900.0, 1500.0, 2400.0, 4000.0])
    w = np.array([0.2] + [0.2] * 4)
    t5 = WARM_T[:, None] - 0.0065 * (h[None, :] - 1700.0)
    p5 = np.repeat(WET_P[:, None], 5, axis=1)
    k5 = koppen.classify(t5, p5, np.ones(5, bool), np.full(5, g.lat[c]),
                         annual_precip_mm=p5.mean(axis=0))
    assert len(set(k5.tolist())) >= 2
    weight = {k: w[k5 == k].sum() for k in set(k5.tolist())}
    assert zc[0] == max(sorted(weight), key=lambda k: weight[k])
    # The base is warm and wet, the top is cold.
    assert k5[0] in (koppen.AF, koppen.AM, koppen.AW, koppen.CFA)
    assert k5[-1] in (koppen.ET, koppen.EF, koppen.DFC, koppen.CFB, koppen.DFB)


def test_uneven_rain_mixes_zones_on_flat_ground(g):
    c = _centre(g)
    n = g.cell_count
    z, land, lake, f, floor, bands = _flat_world(g, z0=100.0, f=0.0)
    # Mild all year, rain near the dry line (20 x 15 + 140 = 440 mm).
    t = np.array([15.0, 15.0, 15.0, 15.0])
    ts, ps, pa = _climate(n, t=t, p=np.full(4, 450.0))
    # Neighbours a world apart in rain.
    ring = _rings(g, c, 1)[1]
    scale = np.where(np.arange(ring.size) % 2 == 0, 0.15, 6.0)
    ps[:, ring] *= scale[None, :]
    pa[ring] *= scale
    code, share = shares.zones(g, z, land, lake, f, floor, bands, ts, ps, pa, RULES)
    zc, sc = code[:, c], share[:, c]
    assert (zc[:2] >= 0).all() and zc[0] != zc[1], "two or more zones"
    assert (np.diff(sc.astype(int)) <= 0).all()
    assert sc.astype(int).sum() == 255
    groups = {koppen.NAMES[k][0] for k in zc if k >= 0}
    assert "B" in groups and groups - {"B"}, "dry and not dry ground in one cell"
    # Far from the uneven ring the rain is even: one zone.
    far = _rings(g, c, 4)[4][0]
    assert share[0, far] == 255 and (code[1:, far] == -1).all()


def test_zone_shares_add_up_to_255(g, monkeypatch):
    rng = np.random.default_rng(3)
    n = g.cell_count
    z = rng.uniform(-200, 4000, n)
    land = rng.random(n) > 0.3
    lake = land & (rng.random(n) < 0.1)
    dry = land & ~lake
    f = rng.random(n) ** 2
    f[rng.random(n) < 0.1] = 0.0
    spread = rng.uniform(0, 1200, n)
    floor, bands = shares.heights_inside(z, spread, f, RULES, dry=dry)
    lat = np.abs(g.lat.astype(np.float64))
    base = 30.0 - 0.5 * lat - 0.0065 * np.maximum(z, 0.0)
    swing = rng.uniform(0, 20, n)
    ts = base[None, :] + swing[None, :] * np.array([0.0, 1.0, 0.0, -1.0])[:, None]
    ps = rng.uniform(0, 3000, n)[None, :] * rng.uniform(0.2, 1.8, (4, n))
    pa = ps.mean(axis=0)

    code, share = shares.zones(g, z, land, lake, f, floor, bands, ts, ps, pa, RULES)
    _check_layout(code, share)
    s = share.astype(np.int64)
    assert (s[:, dry].sum(axis=0) == 255).all()
    assert (code[:, ~dry] == -1).all() and (share[:, ~dry] == 0).all()
    assert (np.diff(s[:, dry], axis=0) <= 0).all(), "largest first"
    assert ((code == -1) == (share == 0)).all(), "an empty slot has code -1 and share 0"
    assert code[0, dry].min() >= 0 and code.max() <= max(koppen.NAMES)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        both = (code[a] >= 0) & (code[b] >= 0)
        assert (code[a][both] != code[b][both]).all(), "each zone once"
    assert ((code[1, dry] >= 0).mean()) > 0.1, "a rough world has mixed cells"

    # Working in pieces changes nothing.
    monkeypatch.setattr(koppen, "CHUNK", 1000)
    code2, share2 = shares.zones(g, z, land, lake, f, floor, bands, ts, ps, pa, RULES)
    np.testing.assert_array_equal(code2, code)
    np.testing.assert_array_equal(share2, share)


# --------------------------------------------------------------------------------------
# All of it together: what an Earth-size world ships
# --------------------------------------------------------------------------------------

# The spec's Part 5: name -> (dtype, rows; 0 for one row per cell).
SPEC_FIELDS = {
    "share_floor_watered": (np.uint16, 0),"share_floor": (np.uint16, 0), "share_gentle": (np.uint16, 0),
               "share_steep": (np.uint16, 0), "share_cold": (np.uint16, 0),
               "floor_width_m": (np.float32, 0), "floor_height_m": (np.float32, 0),
               "floor_river": (np.int32, 0), "band_height_m": (np.float32, 4),
               "zone_code": (np.int8, 3), "zone_share": (np.uint8, 3)}


def _rough_world(g, seed=5):
    """Hills, a lake or two, sea, flow down a lowest-neighbour tree, a seasonal climate."""
    rng = np.random.default_rng(seed)
    n = g.cell_count
    sea = g.lat < -20.0
    z = np.where(sea, -400.0, rng.uniform(1, 2500, n)).astype(np.float32)
    land = z > 0
    lake = land & (rng.random(n) < 0.03)
    nbr = g.neighbours
    zn = np.where(nbr >= 0, z[np.maximum(nbr, 0)], np.inf)
    low = nbr[np.arange(n), np.argmin(zn, axis=1)]
    rec = np.where(zn.min(axis=1) < z, low, np.arange(n)).astype(np.int64)
    area = rng.uniform(83.0, 5e4, n)
    q = (area * rng.uniform(0.0, 3e-3, n)).astype(np.float32)
    lat = np.abs(g.lat.astype(np.float64))
    base = 30.0 - 0.5 * lat - 0.0065 * np.maximum(z, 0.0)
    ts = base[None, :] + rng.uniform(0, 15, n)[None, :] * np.array([0.0, 1, 0, -1])[:, None]
    ps = rng.uniform(50, 2500, n)[None, :] * rng.uniform(0.3, 1.7, (4, n))
    return z, land, lake, rec, q, ts, ps, ps.mean(axis=0), area


def test_compute_gives_the_spec_fields(g):
    z, land, lake, rec, q, ts, ps, pa, area = _rough_world(g)
    rules = shares.ShareRules.fitted()
    out = shares.compute(g, z, land, lake, rec, q, ts, ps, pa, rules, drainage_km2=area)
    assert set(out) == set(SPEC_FIELDS)
    for name, (dtype, rows) in SPEC_FIELDS.items():
        assert out[name].dtype == dtype, name
        assert out[name].shape == ((g.cell_count,) if rows == 0 else (rows, g.cell_count)), name
    dry = land & ~lake
    kinds = np.stack([out[f"share_{k}"] for k in shares.KINDS]).astype(np.int64)
    assert (kinds[:, dry].sum(axis=0) == 65535).all()
    assert (out["zone_share"][:, dry].astype(np.int64).sum(axis=0) == 255).all()
    # The parts are the pieces of this module, put together.
    floor, width_m, river = shares.valley_floor(g, z, land, lake, rec, q, rules,
                                                drainage_km2=area)
    np.testing.assert_array_equal(out["floor_width_m"], width_m)
    np.testing.assert_array_equal(out["floor_river"], river)
    assert (np.abs(out["share_floor"] / 65535.0 - floor) <= 1.0 / 65535).all()
    assert out["share_cold"][dry].any() and out["share_steep"][dry].any()


def test_everything_is_zero_off_dry_land(g):
    """Sea and lake cells hold 0 in every field but floor_river and zone_code, which are -1."""
    z, land, lake, rec, q, ts, ps, pa, area = _rough_world(g, seed=6)
    out = shares.compute(g, z, land, lake, rec, q, ts, ps, pa, shares.ShareRules.fitted(),
                         drainage_km2=area)
    off = ~(land & ~lake)
    assert off.sum() > 100 and lake.sum() > 10
    for name, arr in out.items():
        want = -1 if name in ("floor_river", "zone_code") else 0
        assert (arr[..., off] == want).all(), name


def test_the_warmest_month_is_the_peak_of_the_months_koppen_uses(monkeypatch):
    rng = np.random.default_rng(2)
    ts = rng.uniform(-30, 35, (4, 5000))
    want = koppen.monthly_from_seasons(ts).max(axis=0)
    np.testing.assert_array_equal(shares.warmest_month_c(ts), want)
    monkeypatch.setattr(shares, "CHUNK", 777)                 # in pieces, the same
    np.testing.assert_array_equal(shares.warmest_month_c(ts), want)


def test_working_in_pieces_changes_nothing(g, monkeypatch):
    """Neighbour spread, rain spread, the warmest month and the rounding go CHUNK cells at
    a time, to hold less at 6.2 million cells; the answer is the same."""
    z, land, lake, rec, q, ts, ps, pa, area = _rough_world(g, seed=8)
    rules = shares.ShareRules.fitted()
    whole = shares.compute(g, z, land, lake, rec, q, ts, ps, pa, rules, drainage_km2=area)
    monkeypatch.setattr(shares, "CHUNK", 501)
    parts = shares.compute(g, z, land, lake, rec, q, ts, ps, pa, rules, drainage_km2=area)
    for name in whole:
        np.testing.assert_array_equal(parts[name], whole[name], err_msg=name)


def test_cold_ground_and_zones_follow_the_cooling_rate_they_are_given():
    """Slower cooling with height puts the tree line higher, so less ground is cold."""
    z, spread, floor = np.array([1500.0]), np.array([400.0]), np.array([0.0])
    cold = [shares.split_dry_ground(z, spread, floor, np.array([11.0]),
                                    lapse_c_per_km=k)[2][0] for k in (6.5, 4.0)]
    assert 0.0 < cold[1] < cold[0]
    assert cold[0] == shares.split_dry_ground(z, spread, floor, np.array([11.0]))[2][0]


# --------------------------------------------------------------------------------------
# Floor with enough water (`share_floor_watered`)
# --------------------------------------------------------------------------------------


def _watered(floor, river, flow, lake, rain, pet, to=(0, 1, 2, 3)):
    """Four cells of 100 km2; `to` is where each drains, by default nowhere."""
    import types

    g = types.SimpleNamespace(area=np.full(4, 100.0, dtype=np.float32))
    return shares.watered_floor(g, np.asarray(floor, float), np.asarray(river),
                                np.asarray(flow, float), np.asarray(lake, bool),
                                np.asarray(rain, float), np.asarray(pet, float),
                                np.asarray(to, dtype=np.int32))


def test_rain_alone_waters_a_floor_where_it_is_half_of_what_the_air_takes():
    w = _watered([0.4] * 4, [0, 1, 2, 3], [0.0] * 4, [0] * 4,
                 [1000.0, 500.0, 499.0, 0.0], [1000.0] * 4)
    assert w[:2] == pytest.approx([0.4, 0.4])
    assert (w[2:] == 0.0).all()                     # short of rain, and no river to help


def test_a_river_waters_what_a_tenth_of_its_flow_can():
    """40 km2 of floor each, 500 mm short: 0.02 km3/yr, so 0.2 km3/yr of flow is enough."""
    w = _watered([0.4] * 4, [0, 1, 2, 3], [0.2, 0.1, 80.0, 0.0], [0] * 4,
                 [0.0] * 4, [1000.0] * 4)
    assert w == pytest.approx([0.4, 0.2, 0.4, 0.0])


def test_cells_flooded_by_one_river_share_its_tenth():
    w = _watered([0.4] * 4, [0, 0, 2, 3], [0.2, 99.0, 0.2, 0.0], [0] * 4,
                 [0.0] * 4, [1000.0] * 4)
    assert w[:3] == pytest.approx([0.2, 0.2, 0.4])


def test_a_lakeshore_is_watered_and_no_floor_stays_none():
    w = _watered([0.0, 0.3, 0.0, 0.2], [-1, 2, -1, 3], [0.0] * 4, [0, 0, 1, 0],
                 [0.0] * 4, [1000.0] * 4)
    assert w == pytest.approx([0.0, 0.3, 0.0, 0.0])


def test_a_river_gives_its_tenth_once_however_many_cells_it_passes():
    """Four desert cells down one river of 0.2 km3/yr, each wanting 0.02: the tenth is gone
    after the first. With more flow joining on the way, the cells below get that tenth."""
    one = ([0.4] * 4, [0, 1, 2, 3])
    w = _watered(*one, [0.2] * 4, [0] * 4, [0.0] * 4, [1000.0] * 4, to=(1, 2, 3, 3))
    assert w == pytest.approx([0.4, 0.0, 0.0, 0.0])
    w = _watered(*one, [0.2, 0.3, 0.3, 80.0], [0] * 4, [0.0] * 4, [1000.0] * 4,
                 to=(1, 2, 3, 3))
    assert w == pytest.approx([0.4, 0.2, 0.0, 0.4])
