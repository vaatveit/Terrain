"""Stage 6: lakes, endorheic basins, rivers.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import coupled, flow, hydrology, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


# --------------------------------------------------------------------------------------
# Water balance
# --------------------------------------------------------------------------------------


def test_pet_rises_with_temperature():
    p = hydrology.HydrologyParams()
    pet = hydrology.potential_evapotranspiration(np.array([-10.0, 0.0, 10.0, 25.0]), p)
    assert np.all(np.diff(pet) > 0)
    assert pet[1] == pytest.approx(300.0, rel=0.01)      # ~300 mm at freezing
    assert 500 < pet[2] < 700                            # ~600 mm at 10 C
    assert pet[3] < p.pet_max_mm


def test_runoff_follows_the_budyko_curve_and_never_reaches_zero():
    """The kink is the thing being tested against.

    AET = min(P, PET) hands back exactly zero runoff everywhere drier than P = PET, which
    on a generated world was 59% of all land -- the whole subtropical belt carrying no
    rivers at all rather than thin ones. Turc-Pike approaches the same two limits but
    asymptotically, so arid ground yields a trickle instead of nothing.
    """
    p = hydrology.HydrologyParams()
    t = np.full(4, 10.0)
    pr = np.array([4000.0, 2000.0, 600.0, 100.0])
    r = hydrology.runoff_mm(pr, t, p)
    pet = hydrology.potential_evapotranspiration(t, p)[0]

    assert (r >= 0).all() and (r <= pr).all(), "runoff is bounded by 0 and P"
    assert (np.diff(r) < 0).all(), "wetter ground yields more runoff"
    # Arid: strictly positive, and far below what the wet end yields.
    assert 0.0 < r[3] < 0.05 * pr[3], f"arid runoff {r[3]:.1f} mm is not a trickle"
    # Wet: PET is satisfied and the rest runs off, so the kinked form is recovered.
    assert r[0] == pytest.approx(pr[0] - pet, rel=0.05)
    # Cold ground has no demand at all, so nearly everything runs off.
    assert hydrology.runoff_mm(np.array([600.0]), np.array([-20.0]), p)[0] > 590.0


# --------------------------------------------------------------------------------------
# The endorheic/exorheic decision, on constructed basins with known answers
# --------------------------------------------------------------------------------------


def _bowl_world(n_side=24, rain_mm=2000.0, temp_c=10.0, depth_m=500.0):
    """A single square depression in a flat plain, with a controllable climate.

    Constructed rather than generated because the emergent worlds contain very few closed
    basins, so the endorheic branch would otherwise go untested.
    """
    from terrain.dem import D8
    h = w = n_side
    n = h * w
    rows, cols = np.divmod(np.arange(n), w)
    nbr = np.full((n, 8), -1, dtype=np.int32)
    for s, (dr, dc) in enumerate(D8):
        r2, c2 = rows + dr, cols + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        nbr[ok, s] = (r2[ok] * w + c2[ok]).astype(np.int32)

    class G:
        ease = None
        cell_count = n
        neighbours = nbr
        arc_dist = np.full((n, 8), 10.0, dtype=np.float32)
        area = np.full(n, 100.0, dtype=np.float32)
        lat = np.zeros(n, dtype=np.float32)

    # A paraboloid, not a flat-floored box. With a flat floor the lake area jumps
    # discontinuously from zero to the whole floor, so the equilibrium level always lands
    # exactly on the bed and no lake of positive depth can ever be found -- a degenerate
    # case, not a realistic one. Real basins have a hypsometric curve.
    cy = cx = (n_side - 1) / 2.0
    rad = np.sqrt(((rows - cy) / cy) ** 2 + ((cols - cx) / cx) ** 2)
    z = np.where(rad < 1.0, 1000.0 - depth_m * (1.0 - rad**2), 1000.0).astype(np.float32)
    z[0] = 0.0  # one outlet cell so the domain drains somewhere
    is_ocean = np.zeros(n, dtype=bool)
    is_ocean[0] = True

    return (G, z, is_ocean, np.full(n, rain_mm, dtype=np.float32),
            np.full(n, temp_c, dtype=np.float32))


def test_a_wet_basin_fills_to_its_spill_point():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=3000.0, temp_c=5.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    assert h.lakes, "no lake found in a constructed depression"
    lake = max(h.lakes, key=lambda L: L["area_km2"])
    assert not lake["endorheic"]
    assert lake["level_m"] == pytest.approx(lake["spill_m"], abs=1.0)


def test_an_arid_basin_settles_below_its_spill_point():
    """The Caspian case: evaporation balances inflow before the water reaches the rim.

    It takes P < PET. Open water then loses more than falls on it, and the lake settles
    where that deficit over its surface equals the runoff of the rest of the basin. This
    test used 900 mm against a PET of 600, which came out endorheic only because the water
    evapotranspiration had already taken was charged to the lake a second time.
    """
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=400.0, temp_c=10.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    assert h.lakes, "no lake found in a constructed depression"
    lake = max(h.lakes, key=lambda L: L["area_km2"])
    assert lake["endorheic"], (
        f"lake filled to {lake['level_m']:.0f} m against a spill of {lake['spill_m']:.0f} m; "
        f"expected it to stop short")
    assert lake["level_m"] < lake["spill_m"]


def test_a_desert_basin_holds_no_lake_at_all():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=200.0, temp_c=28.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    assert not h.lake_mask.any(), "a basin with no runoff should stay dry"


def test_warming_the_same_basin_switches_it_from_exorheic_to_endorheic():
    """Same geometry, same rainfall, only the temperature differs."""
    params = hydrology.HydrologyParams(min_lake_area_km2=100.0)
    g, z, is_ocean, rain, _ = _bowl_world(rain_mm=500.0)

    cool = hydrology.analyse(g, z, is_ocean, rain,
                             np.full(g.cell_count, 2.0, dtype=np.float32), params)
    warm = hydrology.analyse(g, z, is_ocean, rain,
                             np.full(g.cell_count, 20.0, dtype=np.float32), params)
    cool_lake = max(cool.lakes, key=lambda L: L["area_km2"])
    warm_lake = max(warm.lakes, key=lambda L: L["area_km2"])
    assert not cool_lake["endorheic"]
    assert warm_lake["endorheic"]
    assert warm_lake["area_km2"] < cool_lake["area_km2"]


def _basin_catchment(g, z, is_ocean):
    """Cells whose water passes through a filled depression, and the depression itself."""
    fr = flow.route(z, g.neighbours, g.arc_dist, g.area, is_ocean, metrics=False)
    through = np.zeros(z.size, dtype=bool)
    for i in fr.order:
        through[i] = fr.raised[i] or (fr.rec[i] != i and through[fr.rec[i]])
    return through, fr


def test_nothing_flows_out_of_an_endorheic_lake():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=400.0, temp_c=10.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    through, fr = _basin_catchment(g, z, is_ocean)
    lake, = h.lakes
    local = h.runoff_mm.astype(np.float64) * 1e-6 * g.area
    assert lake["endorheic"] and lake["outflow_km3_per_yr"] == 0.0
    assert lake["evaporation_km3_per_yr"] == pytest.approx(local[through].sum(), rel=1e-5)
    # What reaches the sea is the runoff of the ground that never drained to the lake.
    assert h.discharge[is_ocean].sum() == pytest.approx(local[~through].sum(), rel=1e-5)
    # The route from the lake to the spill climbs, and no river is drawn up it.
    dry = fr.raised & ~h.lake_mask
    assert dry.any()
    assert (h.river_width_m[dry & (z[fr.rec] > z)] == 0).all()


def test_an_overflowing_lake_passes_on_what_it_does_not_evaporate():
    """The lake surface loses PET where the ground under it was charged only AET, so what it
    takes from the river is the difference over its area."""
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=700.0, temp_c=10.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    lake, = h.lakes
    aet = 700.0 - h.runoff_mm[~is_ocean].max()
    assert not lake["endorheic"]
    assert lake["evaporation_km3_per_yr"] == pytest.approx(
        lake["area_km2"] * (600.0 - aet) * 1e-6, rel=1e-3)
    assert lake["outflow_km3_per_yr"] == pytest.approx(
        lake["inflow_km3_per_yr"] - lake["evaporation_km3_per_yr"])


def test_one_lake_is_not_split_by_the_cells_around_its_spill():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=3000.0, temp_c=5.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=0.0))
    assert len(h.lakes) == 1


def test_a_river_into_a_closed_desert_basin_ends_there():
    """Too dry to hold a lake worth the name, and still no way for the water to climb out."""
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=200.0, temp_c=28.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    through, _ = _basin_catchment(g, z, is_ocean)
    local = h.runoff_mm.astype(np.float64) * 1e-6 * g.area
    assert not h.lakes
    assert h.evaporated_km3_per_yr == pytest.approx(local[through].sum(), rel=1e-5)
    assert h.discharge[is_ocean].sum() == pytest.approx(local[~through].sum(), rel=1e-5)


def test_a_world_without_basins_has_no_lakes():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=3000.0, temp_c=5.0)
    cone = np.arange(z.size, dtype=np.float32)        # drains to cell 0
    h = hydrology.analyse(g, cone, is_ocean, rain, temp)
    assert h.lakes == [] and h.evaporated_km3_per_yr == 0.0
    assert (h.lake_id == -1).all()


def test_lake_depth_is_never_negative():
    g, z, is_ocean, rain, temp = _bowl_world(rain_mm=900.0, temp_c=15.0)
    h = hydrology.analyse(g, z, is_ocean, rain, temp,
                          hydrology.HydrologyParams(min_lake_area_km2=100.0))
    assert (h.lake_depth_m >= 0).all()
    assert (h.lake_depth_m[~h.lake_mask] == 0).all()


# --------------------------------------------------------------------------------------
# Rivers
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(128)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=2, steps_per_pass=200)
    h = hydrology.analyse(g, res.elevation, ~crust.land_mask,
                          res.climate.precipitation_mm, res.climate.temperature_c)
    return g, crust, res, h


def test_discharge_grows_downstream_and_is_bounded(world):
    g, crust, res, h = world
    assert (h.discharge >= 0).all()
    # Total discharge reaching outlets cannot exceed total runoff generated.
    total_runoff = float((h.runoff_mm * 1e-6 * g.area).sum())
    assert h.discharge.max() <= total_runoff * 1.001


def test_rivers_follow_discharge_not_area(world):
    """Width from discharge, w = c*Q^0.5, is the standard hydraulic-geometry relation."""
    g, crust, res, h = world
    river = h.river_width_m > 0
    assert river.any()
    w, q = h.river_width_m[river], h.discharge[river]
    fit = np.polyfit(np.log10(q), np.log10(w), 1)[0]
    assert fit == pytest.approx(0.5, abs=0.02)
    assert np.allclose(w, flow.channel_width_m(q))


def test_zero_width_means_no_river_and_nothing_else(world):
    """Width IS the encoding -- there is no separate boolean to disagree with it. So the
    thing to pin is that zero is reached only the ways it is supposed to be: below
    the channel threshold, under a lake, at sea, or climbing out of a basin that never fills."""
    g, crust, res, h = world
    p = hydrology.HydrologyParams()
    dry = h.river_width_m == 0
    expected = ((h.discharge < p.channel_threshold_km3_per_yr) | h.lake_mask
                | ~crust.land_mask)
    assert dry[expected].all()
    # The rest lie between an endorheic lake and the spill it never reaches.
    fr = flow.route(res.elevation, g.neighbours, g.arc_dist, g.area, ~crust.land_mask,
                    metrics=False)
    extra = dry & ~expected
    assert fr.raised[extra].all()
    assert (res.elevation[fr.rec[extra]] > res.elevation[extra]).all()


def test_water_is_conserved_through_lakes(world):
    """Rain that runs off reaches the sea or evaporates from a closed basin or a lake."""
    g, crust, res, h = world
    local = float((h.runoff_mm.astype(np.float64) * 1e-6 * g.area).sum())
    to_sea = float(h.discharge[~crust.land_mask].astype(np.float64).sum())
    assert h.lakes and h.evaporated_km3_per_yr > 0
    assert to_sea + h.evaporated_km3_per_yr == pytest.approx(local, rel=1e-4)
    assert (sum(L["evaporation_km3_per_yr"] for L in h.lakes)
            <= h.evaporated_km3_per_yr * (1 + 1e-9))


def test_rivers_do_not_run_through_lakes_or_ocean(world):
    g, crust, res, h = world
    river = h.river_width_m > 0
    assert not (river & h.lake_mask).any()
    assert not (river & ~crust.land_mask).any()


def test_arid_ground_yields_less_runoff_than_it_receives(world):
    g, crust, res, h = world
    land = crust.land_mask
    p = res.climate.precipitation_mm
    assert (h.runoff_mm[land] <= p[land] + 1e-3).all()
    dry = land & (p < np.percentile(p[land], 25))
    assert h.runoff_mm[dry].mean() < 0.5 * h.runoff_mm[land].mean()


def test_hydrology_is_reproducible(world):
    g, crust, res, h = world
    again = hydrology.analyse(g, res.elevation, ~crust.land_mask,
                              res.climate.precipitation_mm, res.climate.temperature_c)
    assert np.array_equal(h.discharge, again.discharge)
    assert np.array_equal(h.lake_mask, again.lake_mask)


# --------------------------------------------------------------------------------------
# The year
# --------------------------------------------------------------------------------------


def _seasons(*values):
    """One cell through the four solved seasons, which start at midwinter here."""
    return np.array(values, dtype=np.float32)[:, None]


def test_monthly_shares_sum_to_one():
    rng = np.random.default_rng(0)
    t = rng.uniform(-40.0, 35.0, (4, 5000)).astype(np.float32)
    r = rng.uniform(0.0, 3000.0, (4, 5000)).astype(np.float32)
    r[:, :100] = 0.0                                       # no rain at all
    share = hydrology.monthly_runoff_share(t, r)
    assert share.shape == (12, 5000) and share.dtype == np.float32
    assert (share >= 0).all() and np.isfinite(share).all()
    assert np.allclose(share.sum(axis=0), 1.0, atol=1e-5)


def test_a_snowy_catchment_floods_in_spring():
    share = hydrology.monthly_runoff_share(_seasons(-10.0, 2.5, 15.0, 2.5),
                                           _seasons(900.0, 900.0, 900.0, 900.0))[:, 0]
    peak = int(share.argmax())
    assert peak in (3, 4), share            # months 0 to 2 are frozen, 3 to 5 are spring
    assert share[peak] > 3 * share[9:12].mean()
    assert share[0:2].max() < 0.02
    # The same rain on a place that never freezes is not a flood.
    mild = hydrology.monthly_runoff_share(_seasons(12.0, 12.0, 12.0, 12.0),
                                          _seasons(900.0, 900.0, 900.0, 900.0))[:, 0]
    assert mild.max() == pytest.approx(1 / 12, rel=1e-4)


def test_snow_that_never_melts_leaves_evenly():
    """As ice creeping to the glacier's end, which the annual total already counts."""
    share = hydrology.monthly_runoff_share(_seasons(-30.0, -30.0, -30.0, -30.0),
                                           _seasons(100.0, 400.0, 800.0, 100.0))[:, 0]
    assert np.allclose(share, 1 / 12, atol=1e-5)


def test_steady_warm_rain_gives_steady_rivers(world):
    g, crust, res, _ = world
    n = g.cell_count
    h = hydrology.analyse(g, res.elevation, ~crust.land_mask,
                          np.full(n, 1200.0, np.float32), np.full(n, 18.0, np.float32),
                          temperature_season=np.full((4, n), 18.0, np.float32),
                          precipitation_season=np.full((4, n), 1200.0, np.float32))
    land = crust.land_mask
    assert h.flow_peak_ratio[land].max() < 1.05 and h.flow_low_ratio[land].min() > 0.95
    assert (h.flow_peak_ratio[~land] == 0).all()


def test_summer_rain_floods_in_summer_and_leaves_the_year_alone(world):
    g, crust, res, _ = world
    n, land = g.cell_count, crust.land_mask
    t = np.broadcast_to(np.array([5.0, 15.0, 25.0, 15.0], np.float32)[:, None], (4, n))
    r = np.broadcast_to(np.array([200.0, 900.0, 2400.0, 900.0], np.float32)[:, None], (4, n))
    h = hydrology.analyse(g, res.elevation, ~land, r.mean(axis=0), t.mean(axis=0),
                          temperature_season=t, precipitation_season=r)
    assert (h.flow_peak_month[land] == 6).all()
    assert h.flow_peak_ratio[land].min() > 1.5 and h.flow_low_ratio[land].max() < 0.5
    plain = hydrology.analyse(g, res.elevation, ~land, r.mean(axis=0), t.mean(axis=0))
    assert plain.flow_peak_month is None
    assert np.array_equal(plain.discharge, h.discharge)


# --------------------------------------------------------------------------------------
# Wetness
# --------------------------------------------------------------------------------------


def test_flat_wet_valley_floors_are_wettest():
    #            flat valley   steep slope   flat desert
    w = hydrology.wetness_index(drainage_km2=np.array([5.0, 0.01, 5.0]),
                                slope=np.array([1e-3, 0.5, 1e-3]), cell_km=0.1,
                                precipitation_mm=np.array([1500.0, 1500.0, 100.0]),
                                pet_mm=np.array([700.0, 700.0, 1700.0]))
    assert w[0] > 15.0 and w[0] > 2 * w[1] and w[0] > 2 * w[2]
    # 5 km^2 over 100 m of cell is 50,000 m: ln(5e4 / 1e-3) at the 1.5 cap.
    assert w[0] == pytest.approx(1.5 * np.log(5e7), rel=1e-5)
    flat = hydrology.wetness_index(np.array([1.0]), np.array([0.0]), 0.1,
                                   np.array([700.0]), np.array([700.0]))
    assert np.isfinite(flat).all()


def test_lakes_and_ice_are_never_wetland():
    wet = np.full(4, 30.0)
    land, lake, ice = (np.array(v, dtype=bool) for v in ([1, 1, 1, 0], [0, 1, 0, 0],
                                                         [0, 0, 1, 0]))
    assert hydrology.wetland(wet, land, lake, ice, 12.0).tolist() == [True, False, False, False]
    assert not hydrology.wetland(wet, land, lake, ice, 31.0).any()


def test_a_coast_beside_deep_water_is_as_flat_as_its_land():
    """Ground slope stops at sea level. Measured on down to the sea bed, every beach beside
    deep water was a cliff: thin mountain soil, and never a marsh."""
    g = build_goldberg(32)
    r_km = np.arccos(np.clip(g.xyz[:, 2], -1, 1)) * g.radius_km
    shore_km = 0.5 * r_km.max()
    sea = r_km > shore_km
    z = np.where(sea, -1500.0, 1.0 + 5.0 * (shore_km - r_km)).astype(np.float32)
    fr = flow.route(z, g.neighbours, g.arc_dist, g.area, sea)
    coast = ~sea & sea[fr.rec]
    assert fr.slope[coast].min() > 5.0
    slope = flow.ground_slope(fr, sea)
    assert 0.0 < slope[coast].min() and slope[coast].max() < 0.05
    inland = ~sea & ~coast
    assert np.array_equal(slope[inland], fr.slope[inland])


# --------------------------------------------------------------------------------------
# Salt flats
# --------------------------------------------------------------------------------------


def _filled_basin(**changes):
    """A patch of sediment-covered ground around one cell, and the river crossing it."""
    g = build_goldberg(32)
    near = np.arccos(np.clip(g.xyz @ g.xyz[500], -1, 1)) * g.radius_km < 0.35
    a = dict(river_in=0.0, sediment=5.0, slope=0.001, rain=100.0, t=22.0)
    a.update(changes)
    n = g.cell_count
    # Receivers: every cell of the patch leads out at `exit`; one river comes in at `head`.
    inside = np.flatnonzero(near)
    edge = [c for c in inside if not near[g.neighbours[c][g.neighbours[c] >= 0]].all()]
    out = next(j for j in g.neighbours[edge[0]] if j >= 0 and not near[j])
    head = next(j for j in g.neighbours[edge[-1]] if j >= 0 and not near[j])
    rec = np.arange(n)
    rec[inside] = out
    rec[head] = edge[-1]
    q = np.zeros(n)
    q[head] = a["river_in"]
    land = np.ones(n, dtype=bool)
    none = np.zeros(n, dtype=bool)
    salt = hydrology.salt_flat(g, rec, q, land, none, none,
                               np.where(near, a["sediment"], 0.0), np.full(n, a["slope"]),
                               np.full(n, a["rain"]), np.full(n, a["t"]))
    return salt, near


def test_a_filled_desert_basin_is_a_salt_flat():
    salt, near = _filled_basin()
    assert np.array_equal(salt, near)


@pytest.mark.parametrize("changes", [
    dict(river_in=1.0),      # a through river washes the salt out
    dict(rain=2500.0),       # wet
    dict(sediment=0.5),      # bare rock, not a filled basin
    dict(slope=0.05),        # a fan, not a flat
    dict(t=-15.0),           # nothing evaporates
])
def test_what_is_not_a_salt_flat(changes):
    salt, _ = _filled_basin(**changes)
    assert not salt.any()


def test_lakes_ice_and_sea_are_never_salt_flats():
    g = build_goldberg(32)
    n = g.cell_count
    yes, no = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    rest = (np.full(n, 5.0), np.zeros(n), np.full(n, 100.0), np.full(n, 22.0))
    for land, lake, ice in ((no, no, no), (yes, yes, no), (yes, no, yes)):
        assert not hydrology.salt_flat(g, np.arange(n), np.zeros(n), land, lake, ice,
                                       *rest).any()
