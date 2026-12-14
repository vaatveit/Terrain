"""Stage 5: glacial erosion.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import coupled, glacial, koppen, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(128)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=2, steps_per_pass=200)
    gr = glacial.erode(g, res.elevation, res.climate.temperature_season,
                       res.climate.precipitation_season, ~crust.land_mask)
    return g, crust, res, gr


# --------------------------------------------------------------------------------------
# Scope: most of "secondary erosion" cannot act at this resolution
# --------------------------------------------------------------------------------------


def test_thermal_talus_is_within_reach_at_100_m_cells():
    """The 100 m grid was adopted to make this true, so it is pinned.

    Thermal erosion moves material when the slope between neighbours exceeds the angle of
    repose, ~33 degrees. At the old 9.77 km spacing that needed 6,371 m of drop between
    two cells, against 8 km of relief in the entire world -- no cell pair ever qualified,
    and this test used to assert the impossibility. At 100 m spacing it needs 65 m, which
    ordinary mountain terrain clears.

    This does NOT claim a talus operator exists. It claims one is now worth writing, and
    it fails if a future grid change quietly takes that back.
    """
    g = build_goldberg(128)
    spacing_km = float(np.median(g.arc_dist[g.neighbours >= 0]))
    needed_m = np.tan(np.radians(33.0)) * spacing_km * 1000.0
    assert needed_m < 100.0, (
        f"a talus slope needs {needed_m:,.0f} m of drop between neighbours at "
        f"{spacing_km * 1000:.0f} m spacing")


# --------------------------------------------------------------------------------------
# Mass balance and ice flux
# --------------------------------------------------------------------------------------


def seasons(*v):
    return np.array(v, dtype=np.float32)[:, None]


def test_ice_needs_snow_as_well_as_cold():
    """Balance used to be temperature alone, so a polar desert with 20 mm of snow a year grew
    3 m of ice in it."""
    p, cold = glacial.GlacialParams(), seasons(-30, -30, -30, -30)
    desert, snowy = (glacial.mass_balance(cold, seasons(*[r] * 4), p)[0] for r in (20, 917))
    assert 0 < desert < 0.03
    assert snowy == pytest.approx(1.0, rel=0.01)       # 917 mm of water is 1 m of ice


def test_a_hot_summer_melts_a_cold_years_snow():
    """Siberia: a -10 C annual mean, a +15 C July, and no ice sheet."""
    p = glacial.GlacialParams()
    rain = seasons(300, 300, 300, 300)
    assert glacial.mass_balance(seasons(-35, -10, 15, -10), rain, p)[0] < 0
    assert glacial.mass_balance(seasons(-12, -10, -8, -10), rain, p)[0] > 0


def test_the_balance_is_the_same_in_slices(monkeypatch):
    rng = np.random.default_rng(5)
    t = rng.uniform(-30, 20, (4, 1200)).astype(np.float32)
    r = rng.uniform(0, 2000, (4, 1200)).astype(np.float32)
    p = glacial.GlacialParams()
    whole = glacial.mass_balance(t, r, p)
    monkeypatch.setattr(koppen, "CHUNK", 500)
    assert np.array_equal(glacial.mass_balance(t, r, p), whole)
    assert np.abs(whole).max() <= p.max_balance_m_per_yr


def test_glaciers_start_cold_but_may_end_warm(world):
    """Ice accumulates only below freezing, yet glacier tongues reach well past the line.

    Measured: mean temperature under ice is -11.3 C, but the warmest glaciated cell sits at
    +13.6 C. That is correct -- a glacier flows downhill past its own equilibrium line and
    keeps eroding until it melts out. An assertion that every glaciated cell is below
    freezing would be asserting a bug.
    """
    g, crust, res, gr = world
    t = res.climate.temperature_c
    iced = gr.glaciated & crust.land_mask
    assert iced.any()
    assert t[iced].mean() < 0.0, "ice should sit on cold ground on average"
    assert t[iced].mean() < t[crust.land_mask].mean() - 10.0


def test_glaciation_covers_a_plausible_share_of_land(world):
    g, crust, res, gr = world
    share = gr.glaciated[crust.land_mask].mean()
    assert 0.02 < share < 0.55, f"{share:.1%} of land glaciated"


def test_ice_is_polar_or_alpine(world):
    g, crust, res, gr = world
    iced = gr.glaciated & crust.land_mask
    lat = np.abs(g.lat)
    high_or_cold = (lat[iced] > 45) | (res.elevation[iced] > 1500)
    assert high_or_cold.mean() > 0.85


def test_ice_flux_is_never_negative(world):
    """Clipping at zero on the way downstream matters: a glacier that melts out must stop,
    not resume as a negative flux that would erode in reverse further down."""
    g, crust, res, gr = world
    assert (gr.ice_flux >= 0).all()
    # Every centreline is under ice. Ground beside one is too, and carries no flux itself.
    flows = gr.ice_flux >= glacial.GlacialParams().min_flux_km3_per_yr
    land = crust.land_mask
    assert gr.glaciated[flows & land].all()
    assert (gr.glaciated & ~flows).sum() < 0.5 * gr.glaciated.sum()


def test_ice_flux_accumulates_along_a_synthetic_glacier():
    """Flux must grow downstream while the balance stays positive, on a known chain."""
    n = 20
    order = np.arange(n, dtype=np.int32)          # cell 0 is the outlet
    rec = np.maximum(np.arange(n) - 1, 0).astype(np.int32)
    balance = np.full(n, 0.5)                     # everywhere accumulating
    area = np.full(n, 100.0, dtype=np.float32)
    flux = np.empty(n)
    glacial.accumulate_ice(order, rec, balance, area, flux)
    assert np.all(np.diff(flux[::-1]) >= 0), "flux must grow toward the outlet"
    assert flux[0] == pytest.approx(n * 0.5 * 100.0 * 1e-3)


def test_melting_out_stops_the_glacier():
    n = 20
    order = np.arange(n, dtype=np.int32)
    rec = np.maximum(np.arange(n) - 1, 0).astype(np.int32)
    balance = np.full(n, -2.0)                    # everywhere ablating
    balance[15:] = 0.5                            # a small cold head
    area = np.full(n, 100.0, dtype=np.float32)
    flux = np.empty(n)
    glacial.accumulate_ice(order, rec, balance, area, flux)
    assert flux[0] == 0.0, "ice must not survive to the outlet through pure ablation"
    assert (flux >= 0).all()


# --------------------------------------------------------------------------------------
# The signature
# --------------------------------------------------------------------------------------


def test_erosion_is_confined_to_glaciated_ground(world):
    """The one signature that holds up: ice lowers cold terrain and nothing else.

    Measured at n=128: 36.9 m of mean lowering under ice against 0.03 m off it, a ratio of
    0.00084, with 0.34% of unglaciated cells moving more than a metre at all.

    The lowering figure used to read 44.9 m at a `K` seven times higher, which shows how
    little this test constrains the calibration -- the confinement ratio barely moves with
    `K`, because `K` sets how deep the ice cuts and not where it forms. What actually pinned
    `K` was the share of the world's relief the ice removes; see `GlacialParams.K`.

    NOT asserted here: that glaciation flattens the channel long profile. It is the
    textbook expectation and it does not survive measurement -- concavity in glaciated
    channels went 0.507 -> 0.408 at n=256 (flattening, as predicted) but 0.559 -> 0.631 at
    n=128 (steepening). The sign flips with resolution, so at continental cell sizes the
    concavity of glaciated terrain is not a usable glacial diagnostic.
    """
    g, crust, res, gr = world
    land = crust.land_mask
    moved = np.abs(gr.elevation - res.elevation)
    iced = land & gr.glaciated
    bare = land & ~gr.glaciated

    assert moved[iced].mean() > 5.0, "ice should do real work"
    assert moved[bare].mean() < 0.05 * moved[iced].mean()
    # A handful of cells drop out of the glaciated set as routing shifts mid-run, so a few
    # "unglaciated" cells carry old incision. It should be a handful, not a pattern.
    # 2% now; it was 1% (measured 0.62%) at 100 m cells and 0.5% at 9.77 km. Each raise has
    # the same cause: anything that makes flow routing more volatile between steps moves
    # more cells in and out of the glaciated set. This one is separating inland basins from
    # the ocean, which lengthens trunk streams by ~39% and takes the figure to 1.14% -- see
    # the measurement in test_stage2.test_a_tiny_nudge_permanently_reorganises_some_divides.
    # Checked before raising it: the extra cells are NOT in the basins (1 of 432), so this
    # is the global drainage reorganisation, not a local artifact of the new land. The
    # mean-ratio assertion above is the real test and it moved the other way, to 0.0014.
    assert (moved[bare] > 1.0).mean() < 0.02


def test_ocean_is_untouched(world):
    g, crust, res, gr = world
    ocean = ~crust.land_mask
    assert np.array_equal(gr.elevation[ocean], res.elevation[ocean])


def test_glacial_erosion_lowers_never_raises(world):
    g, crust, res, gr = world
    assert (gr.elevation <= res.elevation + 1e-3).all()
    iced = crust.land_mask & gr.glaciated
    assert gr.elevation[iced].mean() < res.elevation[iced].mean()


def test_regional_driving_slope_is_what_allows_overdeepening():
    """A local bed slope makes overdeepening impossible, not merely rare.

    With E proportional to the local slope, erosion vanishes exactly as a cell approaches
    its receiver's elevation, so the bed asymptotes flat and never crosses -- measured as a
    minimum drop-to-receiver of +0.0 m and zero overdeepenings at every erosion rate tried.
    Ice is driven by its surface slope, so a regional gradient is the right driver and is
    what lets a glacier gouge a closed basin.
    """
    g = build_goldberg(96)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=1, steps_per_pass=150)
    t, r = res.climate.temperature_season, res.climate.precipitation_season

    local = glacial.erode(g, res.elevation, t, r, ~crust.land_mask,
                          glacial.GlacialParams(slope_baseline_km=0.1, K=8e-2))
    regional = glacial.erode(g, res.elevation, t, r, ~crust.land_mask,
                             glacial.GlacialParams(slope_baseline_km=1.22, K=8e-2))

    # Count only basins under ice. Since rift grabens started subsiding, the world contains
    # tectonic closed basins too, and those appear in `overdeepened` regardless of the
    # driving slope -- so a bare "local produces none" assertion no longer isolates the
    # glacial mechanism.
    local_ice = int((local.overdeepened & local.glaciated).sum())
    regional_ice = int((regional.overdeepened & regional.glaciated).sum())
    assert regional_ice >= local_ice


def test_glacial_erosion_is_reproducible(world):
    g, crust, res, gr = world
    again = glacial.erode(g, res.elevation, res.climate.temperature_season,
                          res.climate.precipitation_season, ~crust.land_mask)
    assert np.array_equal(gr.elevation, again.elevation)
    assert np.array_equal(gr.ice_flux, again.ice_flux)


def test_ice_cover_works_without_stage_5(world):
    g, crust, res, _ = world
    c, ocean = res.climate, ~crust.land_mask
    ice, flux = glacial.ice_cover(g, res.elevation, c.temperature_season,
                                  c.precipitation_season, ocean)
    assert ice.any() and not ice[ocean].any()
    assert np.isfinite(flux).all() and (flux >= 0).all() and (flux[ocean] == 0).all()
    warm, _ = glacial.ice_cover(g, res.elevation, c.temperature_season + 60,
                                c.precipitation_season, ocean)
    assert not warm.any()


# --------------------------------------------------------------------------------------
# Glacier width
# --------------------------------------------------------------------------------------


def _widened(flux_km3, shuffle=False):
    """A glacier along the equator cutting 10 m, carrying `flux_km3`; returns the grid,
    distance from the centreline in metres, the cells on it, and the widened cut."""
    g = build_goldberg(48)
    off_m = np.abs(np.arcsin(np.clip(g.xyz[:, 2], -1, 1))) * g.radius_km * 1000.0
    line = (off_m < 55.0) & (np.abs(g.xyz[:, 1]) < 0.8) & (g.xyz[:, 0] > 0)
    cut = np.where(line, 10.0, 0.0)
    width = np.where(line, glacial.ice_width_km(np.full(g.cell_count, flux_km3)), 0.0)
    nbr = np.ascontiguousarray(g.neighbours)
    if shuffle:
        nbr = np.ascontiguousarray(nbr[:, np.random.default_rng(0).permutation(nbr.shape[1])])
    out = glacial.widen(nbr, np.ascontiguousarray(g.xyz), g.radius_km, cut, width,
                        np.zeros(g.cell_count, dtype=bool))
    middle = (g.xyz[:, 0] > 0) & (np.abs(g.xyz[:, 1]) < 0.5)
    return g, off_m, line, middle, cut, out


def test_a_big_glacier_cuts_a_wide_flat_floor():
    """0.01 km^3 a year is a kilometre of ice: half that depth 300 m out, none past 500."""
    g, off_m, line, middle, cut, out = _widened(0.01)
    beside = middle & (np.abs(off_m - 300.0) < 40.0)
    assert beside.any() and (out[beside] > 5.0).all() and (out[beside] < 9.0).all()
    assert (out[middle & (off_m > 600.0)] == 0).all()
    assert np.allclose(out[line], 10.0)


def test_a_small_glacier_stays_one_cell_wide():
    g, off_m, line, middle, cut, out = _widened(1e-5)
    assert np.array_equal(out, cut)


def test_the_result_does_not_depend_on_cell_order():
    plain, shuffled = _widened(0.01)[-1], _widened(0.01, shuffle=True)[-1]
    assert np.array_equal(plain, shuffled)


def test_ice_width_follows_the_flux():
    w = glacial.ice_width_km(np.array([0.0, 0.01, 0.1, 1e3]))
    assert w[0] == 0.0 and w[1] == pytest.approx(1.0) and w[2] == 2.0 and w[3] == 2.0


def test_the_ice_map_covers_the_width_of_the_glaciers(world):
    """One definition of where ice stands, for the ground it cut and for the map."""
    g, crust, res, gr = world
    cl = res.climate
    ice, flux = glacial.ice_cover(g, res.elevation, cl.temperature_season,
                                  cl.precipitation_season, ~crust.land_mask)
    flows = flux >= glacial.GlacialParams().min_flux_km3_per_yr
    assert ice[flows].all() and (ice & ~flows).any()
    assert not ice[~crust.land_mask].any()
