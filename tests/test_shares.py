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
