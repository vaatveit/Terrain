"""Stage 7: Whittaker biome classification.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import biomes, coupled, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


def _one(t, p, elev=0.0, lat=0.0):
    return int(biomes.classify(np.array([t]), np.array([p]), np.array([True]),
                               np.array([elev]), np.array([lat]))[0])


@pytest.mark.parametrize("t,p,expected", [
    (26, 3000, biomes.TROPICAL_RAINFOREST),
    (26, 2000, biomes.TROPICAL_SEASONAL_FOREST),
    (26, 800, biomes.SAVANNA),
    (26, 100, biomes.SUBTROPICAL_DESERT),
    (12, 2200, biomes.TEMPERATE_RAINFOREST),
    (12, 1200, biomes.TEMPERATE_SEASONAL_FOREST),
    (12, 600, biomes.WOODLAND_SHRUBLAND),
    (12, 200, biomes.TEMPERATE_GRASSLAND),
    (0, 500, biomes.BOREAL_FOREST),
    (0, 50, biomes.COLD_DESERT),
    (12, 60, biomes.TEMPERATE_DESERT),
    (-8, 300, biomes.TUNDRA),
    (-20, 300, biomes.ICE),
])
def test_whittaker_corners(t, p, expected):
    assert _one(t, p) == expected, (
        f"{t} C / {p} mm gave {biomes.NAMES[_one(t, p)]}, expected {biomes.NAMES[expected]}")


def test_ocean_overrides_everything():
    b = biomes.classify(np.array([26.0]), np.array([3000.0]), np.array([False]))
    assert b[0] == biomes.OCEAN


def test_lake_overrides_land_climate_and_ice():
    """Fresh water is a surface type, not a climate outcome, so it wins over both.

    Ice included: a frozen lake is still a lake. This is the only way anything downstream
    can tell fresh water from salt -- elevation cannot, because an inland basin floor sits
    below sea level exactly as the abyssal plain does.
    """
    t = np.array([26.0, -40.0, 10.0])
    p = np.array([3000.0, 500.0, 800.0])
    land = np.array([True, True, False])
    lake = np.array([True, True, False])
    b = biomes.classify(t, p, land, lake_mask=lake)
    assert b[0] == biomes.LAKE, "warm wet climate must not beat the water surface"
    assert b[1] == biomes.LAKE, "a frozen lake is a lake, not ice"
    assert b[2] == biomes.OCEAN, "salt water must stay distinguishable from fresh"
    # Omitting the mask leaves the classification exactly as it was.
    assert (biomes.classify(t, p, land) == np.array(
        [biomes.TROPICAL_RAINFOREST, biomes.ICE, biomes.OCEAN])).all()


def test_snowline_falls_from_equator_to_pole():
    assert biomes.snowline_m(0.0) > biomes.snowline_m(45.0) > biomes.snowline_m(80.0)
    assert biomes.snowline_m(90.0) == pytest.approx(0.0, abs=1.0)


def test_snowline_is_finite_at_the_poles():
    """cos(radians(90)) comes back very slightly negative, and a negative base to a
    fractional power is NaN -- which compares false against every elevation and would
    silently leave the polar caps unmarked rather than failing loudly."""
    vals = biomes.snowline_m(np.array([-90.0, -89.999, 0.0, 89.999, 90.0, 90.0001]))
    assert np.isfinite(vals).all()
    assert (vals >= 0).all()


def test_high_ground_becomes_ice_even_when_warm_at_sea_level():
    """Alpine ice is what makes mountains read as mountains."""
    warm_low = _one(24.0, 2000.0, elev=200.0, lat=5.0)
    warm_high = _one(24.0, 2000.0, elev=6000.0, lat=5.0)
    assert warm_low != biomes.ICE
    assert warm_high == biomes.ICE


def test_snowline_is_latitude_dependent():
    """3000 m is above the snowline at 60 degrees but well below it at the equator."""
    assert _one(20.0, 1000.0, elev=3000.0, lat=0.0) != biomes.ICE
    assert _one(-2.0, 1000.0, elev=3000.0, lat=60.0) == biomes.ICE


# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(96)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=2, steps_per_pass=150)
    b = biomes.classify(res.climate.temperature_c, res.climate.precipitation_mm,
                        crust.land_mask, res.elevation, g.lat)
    return g, crust, res, b


def test_deserts_are_not_a_single_latitude_band(world):
    """Aridity must be expressible outside the tropics, or the desert class becomes a
    latitude band by construction.

    With only a warm-desert category, every arid temperate region collapses into grassland
    -- 23% of land against Earth's 9% -- and the desert belt renders as a ruler-straight
    stripe. Measured by how much the belt's mean latitude wanders with longitude: 4.4
    degrees with warm desert alone, 9.9 with the temperate and cold classes added.
    """
    g, crust, res, b = world
    land = crust.land_mask
    arid = np.isin(b, [biomes.SUBTROPICAL_DESERT, biomes.TEMPERATE_DESERT,
                       biomes.COLD_DESERT]) & land
    warm_only = (b == biomes.SUBTROPICAL_DESERT) & land

    def wander(mask, nbins=16):
        if mask.sum() < 100:
            return 0.0
        la, lo = np.abs(g.lat[mask]), g.lon[mask]
        e = np.linspace(-180, 180, nbins + 1)
        i = np.clip(np.digitize(lo, e) - 1, 0, nbins - 1)
        means = [la[i == k].mean() for k in range(nbins) if (i == k).sum() > 10]
        return float(np.std(means)) if len(means) > 3 else 0.0

    assert arid.sum() > warm_only.sum(), "no arid ground outside the tropics"
    assert wander(arid) > wander(warm_only)


def test_biomes_are_ordered_sensibly_by_latitude(world):
    g, crust, res, b = world
    land = crust.land_mask
    lat = np.abs(g.lat)

    tropical = {biomes.TROPICAL_RAINFOREST, biomes.TROPICAL_SEASONAL_FOREST,
                biomes.SAVANNA, biomes.SUBTROPICAL_DESERT}
    polar = {biomes.TUNDRA, biomes.ICE}

    equatorial = b[land & (lat < 20)]
    high_lat = b[land & (lat > 70)]
    assert np.isin(equatorial, list(tropical)).mean() > 0.7
    assert np.isin(high_lat, list(polar)).mean() > 0.7
    assert not np.isin(equatorial, list(polar)).any() or \
        np.isin(equatorial, list(polar)).mean() < 0.05


def test_every_land_cell_gets_a_biome(world):
    g, crust, res, b = world
    assert (b[crust.land_mask] != biomes.OCEAN).all()
    assert (b[~crust.land_mask] == biomes.OCEAN).all()
    assert set(np.unique(b)).issubset(set(biomes.NAMES))


def test_summary_shares_sum_to_one(world):
    g, crust, res, b = world
    rows = biomes.summary(b, g.area, crust.land_mask)
    assert sum(share for _, share in rows) == pytest.approx(1.0, abs=1e-6)
    assert rows == sorted(rows, key=lambda r: -r[1])


def test_a_plausible_variety_of_biomes_appears(world):
    """A world that collapses to two or three biomes means climate has gone flat."""
    g, crust, res, b = world
    rows = biomes.summary(b, g.area, crust.land_mask)
    assert len(rows) >= 7, f"only {len(rows)} biomes present: {[r[0] for r in rows]}"
    assert rows[0][1] < 0.45, f"{rows[0][0]} dominates at {rows[0][1]:.0%}"


def test_every_biome_has_a_colour():
    assert set(biomes.COLOURS) == set(biomes.NAMES)


def test_the_ice_mask_is_the_only_ice_rule():
    """The biome map's ice and Stage 5's glaciers were two unrelated definitions."""
    t, p, land = np.array([-20.0, 3.0]), np.array([10.0, 900.0]), np.ones(2, bool)
    b = biomes.classify(t, p, land, ice_mask=np.array([False, True]))
    assert b[0] != biomes.ICE and b[1] == biomes.ICE
    # A frozen lake is still a lake.
    assert biomes.classify(t, p, land, lake_mask=np.array([False, True]),
                           ice_mask=np.array([False, True]))[1] == biomes.LAKE


# --------------------------------------------------------------------------------------
# Months
# --------------------------------------------------------------------------------------


def _months(t_mean, t_swing, wet_months, annual=1200.0):
    """One cell whose rain falls in `wet_months` equal months. Returns its biome."""
    from terrain import hydrology

    phase = 2 * np.pi * np.arange(12) / 12
    t = t_mean - t_swing * np.cos(phase)
    pet = float(hydrology.potential_evapotranspiration(t_mean, hydrology.HydrologyParams()))
    rain = np.zeros(12)
    rain[:wet_months] = annual / max(wet_months, 1) if wet_months else 0.0
    return int(biomes.from_months(t[:, None], rain[:, None], np.array([pet]))[0])


@pytest.mark.parametrize("t,swing,wet,annual,expected", [
    (26, 2, 12, 2400, biomes.TROPICAL_RAINFOREST),
    (26, 2, 8, 2400, biomes.TROPICAL_SEASONAL_FOREST),
    (26, 2, 4, 1200, biomes.SAVANNA),
    (26, 2, 7, 1200, biomes.SAVANNA),              # 5 dry months: savanna starts here
    (12, 8, 7, 1200, biomes.WOODLAND_SHRUBLAND),   # the tropics only
    (26, 2, 1, 200, biomes.SUBTROPICAL_DESERT),
    (12, 8, 12, 2400, biomes.TEMPERATE_RAINFOREST),
    (12, 8, 12, 1200, biomes.TEMPERATE_SEASONAL_FOREST),
    (12, 8, 8, 1200, biomes.WOODLAND_SHRUBLAND),
    (12, 8, 4, 800, biomes.TEMPERATE_GRASSLAND),
    (12, 8, 1, 100, biomes.TEMPERATE_DESERT),
    (20, 8, 1, 100, biomes.SUBTROPICAL_DESERT),
    (1, 11, 12, 600, biomes.BOREAL_FOREST),
    (1, 11, 8, 600, biomes.BOREAL_FOREST),
    (1, 11, 4, 300, biomes.COLD_DESERT),
    (1, 11, 1, 60, biomes.COLD_DESERT),
    (2, 20, 12, 600, biomes.BOREAL_FOREST),        # long summer, mean under 5 C
    (-8, 10, 12, 300, biomes.TUNDRA),
    (-8, 10, 8, 300, biomes.TUNDRA),
    (-8, 10, 4, 300, biomes.TUNDRA),
    (-8, 10, 1, 20, biomes.COLD_DESERT),
])
def test_warmth_and_dry_months_decide_the_biome(t, swing, wet, annual, expected):
    got = _months(t, swing, wet, annual)
    assert got == expected, f"{biomes.NAMES[got]}, expected {biomes.NAMES[expected]}"


def test_same_annual_rain_different_seasons():
    assert _months(26, 0, 12) in (biomes.TROPICAL_RAINFOREST, biomes.TROPICAL_SEASONAL_FOREST)
    assert _months(26, 0, 5) == biomes.SAVANNA


def test_classify_reads_the_seasons_when_it_has_them():
    """1,200 mm at 26 C is savanna on the annual rule, and forest when it falls evenly."""
    t, p, land = np.array([26.0]), np.array([1200.0]), np.array([True])
    assert biomes.classify(t, p, land)[0] == biomes.SAVANNA
    even = biomes.classify(t, p, land, temperature_season=np.full((4, 1), 26.0),
                           precipitation_season=np.full((4, 1), 1200.0))
    assert even[0] in (biomes.TROPICAL_RAINFOREST, biomes.TROPICAL_SEASONAL_FOREST)


# --------------------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------------------


def test_surface_classes_win_in_order():
    """Ocean, lake, ice, wetland, salt flat, riparian, climate: cell k has every surface from
    k down."""
    n = 7
    cell = np.arange(n)
    b = biomes.classify(np.full(n, 26.0), np.full(n, 100.0), cell != 0,
                        lake_mask=(cell <= 1) & (cell != 0), ice_mask=cell <= 2,
                        wetland=cell <= 3, salt_flat=cell <= 4,
                        river_width_m=np.where(cell <= 5, 5.0, 0.0),
                        neighbours=np.full((n, 6), -1))
    assert b.tolist() == [biomes.OCEAN, biomes.LAKE, biomes.ICE, biomes.WETLAND,
                          biomes.SALT_FLAT, biomes.RIPARIAN, biomes.SUBTROPICAL_DESERT]
    assert (biomes.WETLAND, biomes.RIPARIAN, biomes.SALT_FLAT) == (15, 16, 17)


def test_a_desert_river_has_green_banks():
    n = 7                                                  # a line of cells, river at 3
    cell = np.arange(n)
    nbr = np.stack([cell - 1, np.where(cell + 1 < n, cell + 1, -1)], axis=1)
    river = np.where(cell == 3, 5.0, 0.0)
    run = lambda rain, width: biomes.classify(
        np.full(n, 26.0), np.full(n, rain), np.ones(n, bool), river_width_m=width,
        neighbours=nbr)
    desert = run(100.0, river)
    assert (desert[2:5] == biomes.RIPARIAN).all()
    assert (desert[[0, 1, 5, 6]] == biomes.SUBTROPICAL_DESERT).all()
    assert not (run(3000.0, river) == biomes.RIPARIAN).any()
    assert not (run(100.0, river * 0.3) == biomes.RIPARIAN).any(), "1.5 m is a stream"


def test_a_riparian_mask_replaces_the_width_rule():
    """At Earth size riparian is dry country whose floor share is at least half, given as a
    mask; the river width and its banks then play no part."""
    n = 7
    cell = np.arange(n)
    nbr = np.stack([cell - 1, np.where(cell + 1 < n, cell + 1, -1)], axis=1)
    river = np.where(cell == 3, 5.0, 0.0)                  # would make 2..4 riparian
    mask = np.isin(cell, [0, 5])
    run = lambda rain: biomes.classify(
        np.full(n, 26.0), np.full(n, rain), np.ones(n, bool), river_width_m=river,
        neighbours=nbr, riparian=mask)
    desert = run(100.0)
    assert (desert[[0, 5]] == biomes.RIPARIAN).all()
    assert (desert[[1, 2, 3, 4, 6]] == biomes.SUBTROPICAL_DESERT).all()
    assert not (run(3000.0) == biomes.RIPARIAN).any(), "only in dry country"
