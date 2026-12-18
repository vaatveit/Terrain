"""Climate: temperature, prevailing wind, orographic precipitation.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import dataclasses
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import climate, flow, stage1, stage2  # noqa: E402
from terrain.grid import R_WORLD_KM, build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def world():
    """Terrain from the COUPLED pipeline, which is what the pipeline actually produces.

    Not an incidental choice. On uncoupled terrain the isolated orographic ratio measures
    0.92 -- no signal at all -- against 1.27 after coupling. The feedback amplifies itself:
    wet windward slopes get incised, which deepens the relief that drives the orographic
    rainfall in the first place. Testing the climate against uncoupled terrain would be
    testing a state the pipeline never emits.
    """
    from terrain import coupled
    g = build_goldberg(96)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=2, steps_per_pass=150)
    return g, res.elevation, crust.land_mask, res.climate


# Drainage whose channel is as wide as a 100 m cell: (100 / 40.5)^2 km^3/yr over 600 mm.
FULL_CELL_KM2 = (100.0 / flow.CHANNEL_WIDTH_COEFF) ** 2 / 600e-6


# --------------------------------------------------------------------------------------
# Temperature
# --------------------------------------------------------------------------------------


def test_temperature_falls_from_equator_to_pole(world):
    g, _, _, cl = world
    t = cl.temperature_c
    tropics = t[np.abs(g.lat) < 10].mean()
    polar = t[np.abs(g.lat) > 75].mean()
    assert tropics > 20.0
    assert polar < -10.0
    assert tropics - polar > 30.0


def test_lapse_rate_is_applied_exactly(world):
    """The lapse term is lapse_rate * climate_relief_gain * km, and nothing else.

    The gain is asserted at an EXPLICIT 3.0 rather than at whatever the default happens to
    be. The default is currently 1.0, which would make this test tautological if it read the
    default -- it would assert the bare lapse rate twice and pass even if the gain were
    dropped from the expression entirely.
    """
    g, z, _, cl = world
    sea = np.zeros(g.cell_count)
    high = np.full(g.cell_count, 2000.0)

    def drop(gain):
        p = climate.ClimateParams(climate_relief_gain=gain)
        t_sea, _ = climate.temperature(g, sea, cl.coast_distance_km, p)
        t_high, _ = climate.temperature(g, high, cl.coast_distance_km, p)
        return t_sea - t_high, p

    # 1.0 has to reproduce the bare lapse rate exactly: every figure recorded before the
    # gain existed was measured at that setting, and the shipped default is that setting.
    d, p = drop(1.0)
    assert np.allclose(d, 2.0 * p.lapse_rate_c_per_km, atol=1e-4)
    assert climate.ClimateParams().climate_relief_gain == 1.0

    d, p = drop(3.0)
    assert np.allclose(d, 2.0 * p.lapse_rate_c_per_km * 3.0, atol=1e-4)


def test_relief_gain_leaves_the_sea_alone(world):
    """The gain multiplies land elevation only -- ocean is clamped at zero at any gain.

    This is what keeps the ocean moisture source out of it: `precipitation` builds its
    capacity from temperature, and if the gain reached sea-surface temperature it would
    move evaporation everywhere rather than only over high ground.
    """
    g, z, _, cl = world
    depths = np.full(g.cell_count, -3000.0)
    a, _ = climate.temperature(g, depths, cl.coast_distance_km,
                               climate.ClimateParams(climate_relief_gain=1.0))
    b, _ = climate.temperature(g, depths, cl.coast_distance_km,
                               climate.ClimateParams(climate_relief_gain=7.7))
    assert np.array_equal(a, b)


def test_seasonality_grows_inland(world):
    g, _, land, cl = world
    d = cl.coast_distance_km
    near = land & (d < 200)
    far = land & (d > 800)
    if far.sum() > 10:
        assert cl.seasonality_c[far].mean() > cl.seasonality_c[near].mean()


# --------------------------------------------------------------------------------------
# Seasons
# --------------------------------------------------------------------------------------


def test_insolation_has_polar_night_and_midnight_sun():
    """The day-length term, which is the whole reason this is not cos(lat - declination).

    That shortcut gives the winter pole an ordinary winter and makes the summer pole merely
    warm. Polar night is not a small correction to it -- it is zero insolation for months,
    and Koppen's D and E classes turn on exactly that.
    """
    assert climate.daily_insolation(90.0, -23.44) == 0.0, "no polar night"
    assert climate.daily_insolation(70.0, -23.44) == 0.0, "no polar night at the circle"
    assert climate.daily_insolation(90.0, 0.0) == pytest.approx(0.0, abs=1e-9)

    # Under the midnight sun the pole receives more in a day than anywhere else on Earth.
    pole = climate.daily_insolation(90.0, 23.44)
    assert pole > climate.daily_insolation(0.0, 23.44)
    assert pole > climate.daily_insolation(45.0, 23.44)


def test_the_equinox_reproduces_the_unseasonal_profile_exactly(world):
    """Seasons are additive on top of the tuned annual profile, so a caller that does not
    ask for them gets bit-identical output to before they existed."""
    g, _, _, _ = world
    p = climate.ClimateParams()
    lat = np.radians(g.lat.astype(np.float64))
    expected = p.t_pole_c + (p.t_equator_c - p.t_pole_c) * np.cos(lat) ** 1.5
    assert np.array_equal(climate.equilibrium_temperature(g, p, 0.0), expected)


def test_the_profile_power_sets_the_shape_and_defaults_to_one_and_a_half(world):
    """`profile_power` is the exponent of cos(latitude) in the annual profile. 1.5 is the
    small planet's, kept as the default so a small world is bit-identical; Earth size fits
    1.08 to CRU CL 2.0 (Task 5d)."""
    g, _, _, _ = world
    assert climate.ClimateParams().profile_power == 1.5
    p = climate.ClimateParams(profile_power=1.0)
    lat = np.radians(g.lat.astype(np.float64))
    expected = p.t_pole_c + (p.t_equator_c - p.t_pole_c) * np.cos(lat)
    assert np.array_equal(climate.equilibrium_temperature(g, p, 0.0), expected)
    # The seasonal departure rides on the same profile, so it moves with it.
    d = 20.0
    shift = (climate.equilibrium_temperature(g, p, d)
             - climate.equilibrium_temperature(g, climate.ClimateParams(), d))
    assert np.allclose(shift, (p.t_equator_c - p.t_pole_c) * (np.cos(lat) - np.cos(lat) ** 1.5))


def test_the_seasons_average_back_to_the_annual_profile(world):
    """`t_equator_c` and `t_pole_c` are calibrated as ANNUAL MEANS, so the seasons have to
    average back to them or every downstream threshold shifts.

    This is why the seasonal term is not clipped to the profile's range. Clipping truncated
    the winter pole and left the polar annual mean about 5 C above `t_pole_c`; unclipped,
    the insolation anomaly averages to zero by construction and the mean is exact. The price
    is a winter pole below `t_pole_c`, which is the correct shape.
    """
    g, _, _, _ = world
    p = climate.ClimateParams()
    base = climate.equilibrium_temperature(g, p, 0.0)
    decls = [climate.declination_deg(f * p.days_per_year, p) for f in climate.SEASON_PHASE]
    mean = np.mean([climate.equilibrium_temperature(g, p, d) for d in decls], axis=0)
    # 0.21 C measured, on a 52 C profile. Not zero because four points cannot integrate the
    # higher harmonics of the insolation curve exactly, only the first two.
    assert np.abs(mean - base).max() < 0.3


def test_four_samples_are_four_distinct_seasons(world):
    """A steady-state model carries the date only through the declination, so two dates
    with the same sun give the same world. Sampling the solstices and equinoxes would give
    three seasons and a duplicate; SEASON_PHASE is offset from them for that reason."""
    g, _, _, _ = world
    p = climate.ClimateParams()
    decls = [climate.declination_deg(f * p.days_per_year, p) for f in climate.SEASON_PHASE]
    assert len(decls) == 4
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(decls[i] - decls[j]) > 1.0, f"samples {i} and {j} share a sun"


def test_land_takes_a_season_harder_than_sea(world):
    """Differential heating: rock follows the sun, water stores it. The contrast is the
    monsoon's engine, and without it the June land-sea contrast measured 0.58 C with land
    running COLDER than the sea -- nothing for a thermal low to form on."""
    g, z, land, cl = world
    p = climate.ClimateParams()
    warm, cold = [], []
    for decl in (23.44, -23.44):
        t, _ = climate.temperature(g, z, cl.coast_distance_km, p, decl_deg=decl,
                                   land_mask=land)
        (warm if decl > 0 else cold).append(t)
    swing = np.abs(warm[0] - cold[0])
    north = g.lat > 20
    assert swing[land & north].mean() > 1.5 * swing[~land & north].mean()


def test_seasons_keep_the_annual_fields_the_pipeline_runs_on(world):
    """Erosion has to see a year's water, and every downstream stage reads these two names.
    Seasonality is an output; it must not leak into the fields Stage 4 couples to."""
    g, z, land, _ = world
    cs = climate.compute_seasons(g, z, land)
    assert cs.temperature_season.shape == (4, g.cell_count)
    assert cs.precipitation_season.shape == (4, g.cell_count)
    assert np.allclose(cs.temperature_c, cs.temperature_season.mean(axis=0), atol=1e-4)
    assert np.allclose(cs.precipitation_mm, cs.precipitation_season.mean(axis=0), atol=1e-2)
    # And the swing is measured from the solved seasons rather than modelled from distance.
    assert cs.seasonality_c[land].mean() > 0.0


def test_the_monsoon_wind_actually_reverses(world):
    """Migrating the circulation bands gives a wet season; only the thermal low gives a
    MONSOON, and the difference is a wind that turns round.

    Measured on the term itself rather than on the fraction of coast that flips, because
    that fraction depends on how much tropical coast a world happens to have -- 32.5% to
    38.7% at n=256, but only 31.7% to 32.8% on this small fixture. What the term does is
    world-independent: it must blow ONSHORE in the local summer and OFFSHORE in the local
    winter, and reverse with the hemisphere.
    """
    g, z, land, cl = world
    p = climate.ClimateParams()

    def onshore(wind):
        out = np.zeros(g.cell_count)
        for s in range(g.neighbours.shape[1]):
            j = g.neighbours[:, s]
            jj = np.maximum(j, 0)
            d = g.xyz[jj] - np.einsum('ij,ij->i', g.xyz[jj], g.xyz)[:, None] * g.xyz
            dn = np.linalg.norm(d, axis=1)
            out += np.where((j >= 0) & ~land[jj] & (dn > 0),
                            -np.einsum('ij,ij->i', wind, d) / np.where(dn > 0, dn, 1.0), 0.0)
        return out

    added = {}
    for decl in (23.44, -23.44):
        t, _ = climate.temperature(g, z, cl.coast_distance_km, p, decl_deg=decl,
                                   land_mask=land)
        added[decl] = (onshore(climate.monsoon_wind(g, land, t, p, decl_deg=decl))
                       - onshore(climate.wind_field(g, p, decl_deg=decl)))

    north = land & (g.lat > 5) & (g.lat < 35) & (added[23.44] != 0)
    south = land & (g.lat < -5) & (g.lat > -35) & (added[23.44] != 0)
    assert north.sum() > 50 and south.sum() > 50

    # Northern summer is the June solstice, southern summer the December one.
    assert added[23.44][north].mean() > 0, "no onshore pull over a northern summer"
    assert added[-23.44][north].mean() < 0, "northern winter must blow offshore"
    assert added[-23.44][south].mean() > 0, "no onshore pull over a southern summer"
    assert added[23.44][south].mean() < 0, "southern winter must blow offshore"


# --------------------------------------------------------------------------------------
# Ocean heat transport
# --------------------------------------------------------------------------------------


def test_currents_stay_in_the_sea_and_follow_the_shore(world):
    """A current that runs into a continent stops advecting, so it must turn instead.

    Turning is not a tidiness measure -- it is the mechanism. A gyre only acquires a
    poleward western boundary because the flow cannot cross the coast.
    """
    g, _, land, _ = world
    cur = climate.current_field(g, land, climate.ClimateParams())
    speed = np.linalg.norm(cur, axis=1)

    assert np.allclose(speed[land], 0.0), "current on land"
    assert (speed[~land] > 0.99).mean() > 0.99, "sea cells should carry a unit current"
    # Tangent to the sphere, like the wind.
    assert np.abs(np.einsum('ij,ij->i', cur, g.xyz)).max() < 1e-9

    # No cell flows into land. Checked against the same tangent direction the advection
    # weights use, so this is exactly the quantity that would leak.
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        jj = np.maximum(j, 0)
        d = g.xyz[jj] - np.einsum('ij,ij->i', g.xyz[jj], g.xyz)[:, None] * g.xyz
        dn = np.linalg.norm(d, axis=1)
        into = np.einsum('ij,ij->i', cur, d) / np.where(dn > 0, dn, 1.0)
        shore = ~land & (j >= 0) & land[jj] & (dn > 0)
        if shore.any():
            assert into[shore].max() < 1e-6, "current flows into the coast"


def test_the_zonal_mean_is_continuous_in_latitude():
    """The subtracted zonal mean must not be a staircase, or every band edge is a step.

    This shipped broken and 201 tests missed it, because the step is tiny -- 0.11 C on
    average -- and no assertion looked at continuity. It was plainly visible on the globe
    instead: both classifications came out ruled with horizontal stripes, and a Fourier
    transform of class fraction against latitude put them at 2.02 degrees, which is
    `zonal_band_deg` exactly. A large desert interior sits near the arid threshold over its
    whole area, so one step flips an entire band rather than scattered cells.
    """
    lat = np.linspace(-89.9, 89.9, 20001)
    # A smooth profile plus per-cell noise, which is what a real field looks like.
    values = 10.0 * np.sin(np.radians(lat)) + np.random.default_rng(0).standard_normal(lat.size)
    _, per_cell = climate._band_mean(values, lat, np.ones_like(lat), 2.0)

    jumps = np.abs(np.diff(per_cell))
    span = per_cell.max() - per_cell.min()
    # A staircase jumps by a full band-to-band difference in one step; an interpolation
    # spreads that over a whole band. Anything above a percent of the range is a step.
    assert jumps.max() < 0.01 * span, (
        f"largest jump {jumps.max():.4f} against a range of {span:.2f} -- staircase")


def test_the_anomaly_cannot_manufacture_heat(world):
    """The sweep gathers a weighted MEAN of its upwind neighbours, so the result is bounded
    by the extremes of the equilibrium profile it started from. `_advect_step` needed a
    saturation cap to get this property for moisture; a mean has it for free.

    Tested with `strip_zonal_mean` off, because the bound belongs to the advection and
    removing the zonal mean afterwards can legitimately push a cell outside the original
    range -- measured -26.9 C against an equilibrium floor of -25.0.
    """
    import dataclasses
    g, _, land, _ = world
    p = dataclasses.replace(climate.ClimateParams(), strip_zonal_mean=False)
    eq = climate.equilibrium_temperature(g, p)
    anom = climate.sst_anomaly(g, land, eq, p)
    sst = eq + anom
    assert sst[~land].min() >= eq.min() - 1e-6
    assert sst[~land].max() <= eq.max() + 1e-6
    assert np.allclose(anom[land], 0.0), "land is not sea surface"


def test_ocean_heat_transport_switches_off_cleanly(world):
    """`ocean_heat_c = 0` must return the pre-transport climate exactly.

    Note it is the GAIN that switches this off, not `wind_speed = 0`. With no wind there is
    still the isotropic `eddy` share, so the sweep degenerates to Laplacian smoothing of a
    curved equilibrium profile and leaves a small real anomaly near the equator and poles.
    """
    import dataclasses
    g, z, land, _ = world
    off = dataclasses.replace(climate.ClimateParams(), ocean_heat_c=0.0)
    c_off = climate.compute_climate(g, z, land, off)
    assert np.allclose(c_off.sst_anomaly_c, 0.0)

    # Fully disconnected, not merely scaled to nothing: changing how far a current carries
    # its heat must make no difference at all once the gain is zero.
    other = dataclasses.replace(off, current_scale_km=off.current_scale_km * 8,
                                maritime_scale_km=off.maritime_scale_km * 8)
    assert np.array_equal(c_off.temperature_c,
                          climate.compute_climate(g, z, land, other).temperature_c)


def test_onshore_coasts_feel_the_sea_and_offshore_coasts_do_not(world):
    """Norway against Labrador, which is the whole point of the exercise.

    The contrast is not that one coast sits beside warmer water -- it is that the
    westerlies carry maritime air INTO Europe, while at the same latitude the wind leaves
    Labrador for the sea and the warm water offshore never reaches the land. So the test is
    directional, and it is the one an isotropic model cannot pass.

    Measured: an earlier version decayed the anomaly as exp(-distance) from the coast and
    scored 0.64x here -- offshore coasts came out MORE maritime than onshore ones, because
    a geometric decay carries no direction and was really just re-deriving continentality.
    """
    g, z, land, _ = world
    p = climate.ClimateParams()
    wind = climate.wind_field(g, p)
    anom = climate.sst_anomaly(g, land, climate.equilibrium_temperature(g, p), p)
    maritime = climate.maritime_anomaly(g, land, anom, wind, p)

    # How strongly the wind blows from a sea neighbour onto each coastal land cell.
    onshore = np.zeros(g.cell_count)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        jj = np.maximum(j, 0)
        d = g.xyz[jj] - np.einsum('ij,ij->i', g.xyz[jj], g.xyz)[:, None] * g.xyz
        dn = np.linalg.norm(d, axis=1)
        towards = -np.einsum('ij,ij->i', wind, d) / np.where(dn > 0, dn, 1.0)
        onshore += np.where((j >= 0) & ~land[jj] & (dn > 0), towards, 0.0)

    windward = land & (onshore > 0.2)
    leeward = land & (onshore < -0.2)
    assert windward.sum() > 100 and leeward.sum() > 100
    ratio = np.abs(maritime[windward]).mean() / np.abs(maritime[leeward]).mean()
    assert ratio > 1.1, f"onshore/offshore maritime influence {ratio:.2f}x; expected > 1.1"


# --------------------------------------------------------------------------------------
# Wind
# --------------------------------------------------------------------------------------


def test_wind_is_tangent_to_the_sphere(world):
    g, _, _, cl = world
    radial = np.einsum("ij,ij->i", cl.wind.astype(np.float64), g.xyz)
    assert np.abs(radial).max() < 1e-6


def test_wind_bands_have_the_right_sense(world):
    """Trades easterly, mid-latitude westerly, polar easterly.

    Getting this backwards would put every rain shadow on the wrong side of every range.
    """
    g, _, _, cl = world
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(np.broadcast_to(pole, g.xyz.shape), g.xyz)
    norm = np.linalg.norm(east, axis=1, keepdims=True)
    east = np.divide(east, norm, out=np.zeros_like(east), where=norm > 1e-12)
    zonal = np.einsum("ij,ij->i", cl.wind.astype(np.float64), east)

    lat = np.abs(g.lat)
    assert zonal[(lat > 5) & (lat < 25)].mean() < 0, "trades must be easterly"
    assert zonal[(lat > 35) & (lat < 55)].mean() > 0, "mid-latitudes must be westerly"
    assert zonal[(lat > 65) & (lat < 85)].mean() < 0, "polar cell must be easterly"


def test_wind_goes_slack_between_bands(world):
    """Doldrums, horse latitudes and the polar front are where the circulation stalls."""
    g, _, _, cl = world
    speed = np.linalg.norm(cl.wind.astype(np.float64), axis=1)
    lat = np.abs(g.lat)
    between = speed[(lat < 3) | ((lat > 27) & (lat < 33)) | ((lat > 57) & (lat < 63))]
    within = speed[((lat > 12) & (lat < 18)) | ((lat > 42) & (lat < 48))]
    assert between.mean() < 0.4 * within.mean()


# --------------------------------------------------------------------------------------
# Precipitation
# --------------------------------------------------------------------------------------


def test_precipitation_is_finite_and_bounded(world):
    """Anchored on the area-weighted land MEDIAN, not the mean.

    The mean is a statistic of this model's wet tail rather than of its world -- the
    wettest 5% of land takes about half of all land rain -- so pinning it put the median
    at 321 mm against Earth's ~600 and made half the world arid by construction. The mean
    is deliberately not pinned at all.

    The tolerance used to be 25% because each season normalised its own median and the
    median is not linear, so four seasons reading 600 averaged to 803. There is now a single
    anchor fitted on the year itself, so the year hits the target exactly and the loose
    tolerance would no longer be testing anything.
    """
    g, _, land, cl = world
    p = cl.precipitation_mm
    assert np.isfinite(p).all()
    assert (p >= 0).all()
    med = climate._area_median(p, g.area, land)
    target = climate.ClimateParams().target_median_precip_mm
    assert med == pytest.approx(target, rel=1e-3), (
        f"land median {med:.1f} mm against a {target:.0f} mm anchor")


def test_the_seasons_are_not_each_normalised_to_the_same_median(world):
    """A dry season has to read drier than a wet one, which is what a season IS.

    Every solve used to be scaled to `target_median_precip_mm` on its own, which pinned all
    four medians equal and threw the seasonal amplitude away. It was also how a degenerate
    solve got amplified: on the shipped n=785 world two of the four seasons anchor on
    numerical floor, and normalising each to the same median multiplied those two by ~30x
    against the sound ones, leaving an annual field that was ~96% floor noise behind a
    healthy-looking 600 mm median. Measured season medians there, one anchor on the year:
    6.0, 228.1, 8.8, 178.1 mm.
    """
    g, z, land, _ = world
    cs = climate.compute_seasons(g, z, land)
    med = [climate._area_median(cs.precipitation_season[i], g.area, land) for i in range(4)]
    assert max(med) > 1.2 * min(med), (
        f"season medians {['%.0f' % m for m in med]} are near-identical, which means "
        "something is normalising each solve separately again")


def test_a_degenerate_anchor_is_refused_rather_than_divided_by(world):
    """The anchor is a division, and on wide continents the divisor underflows.

    Found by running the pipeline at n=785 with `target_land_fraction` 0.5 and
    `continental_fraction` 0.65: a surface-only moisture model cannot carry water into the
    middle of a 65% supercontinent, so the median land cell held numerical floor rather than
    rainfall and the scale factor came out at ~2.5e7, overflowing float32 on the way out of
    `precipitation`. The same world at n=128 produced 1.3e7 mm/yr silently and stayed silent
    through export, biomes and Koppen -- which is the failure this test exists to prevent.

    Both directions matter, and the second one is why an earlier version of this guard had
    to be reverted: it was calibrated without n=785 and refused the SHIPPED world.
    """
    g, _, land, cl = world
    area, target = g.area, climate.ClimateParams().target_median_precip_mm

    p = cl.precipitation_mm.astype(np.float64)
    ref = climate._area_median(p, area, land)
    ratio = ref / np.average(p[land], weights=area[land])
    assert ratio > 2 * climate.MIN_ANCHOR_RATIO, (
        f"the SHIPPED world sits at {ratio:.3g} against the {climate.MIN_ANCHOR_RATIO} "
        "guard. The production world measures 0.0946 at n=785 and this fixture is smaller, "
        "so it should read higher; if it does not, re-measure before touching the limit -- "
        "and see `_annual_anchor_scale` on why the answer is a land moisture source")
    assert climate._annual_anchor_scale(p, area, land, target) == pytest.approx(target / ref)

    # A wet coast and a dead interior: the median is in the floor, the mean is not.
    broken = np.full(land.shape, 1e-30)
    broken[np.flatnonzero(land)[:np.count_nonzero(land) // 4]] = 500.0
    with pytest.raises(ValueError, match="degenerate"):
        climate._annual_anchor_scale(broken, area, land, target)


def _world_rain(world):
    """(precip, nbr, rev, out_w) of one annual-mean solve of the fixture world."""
    g, _, _, cl = world
    nbr = np.ascontiguousarray(g.neighbours)
    out_w = np.zeros(nbr.shape, dtype=np.float64)
    climate._outgoing_weights(np.ascontiguousarray(g.xyz), nbr,
                              np.ascontiguousarray(cl.wind, dtype=np.float64),
                              climate.ClimateParams().eddy, out_w)
    rev = climate._reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))
    return cl.precipitation_mm.astype(np.float64), nbr, rev, out_w


def _east_wind(g):
    """A uniform eastward wind of unit speed: the tangent of increasing longitude."""
    xyz = g.xyz.astype(np.float64)
    east = np.stack([-xyz[:, 1], xyz[:, 0], np.zeros(len(xyz))], axis=1)
    norm = np.linalg.norm(east, axis=1, keepdims=True)
    return np.ascontiguousarray(east / np.where(norm > 0, norm, 1.0))


def test_drift_over_no_distance_is_todays_rain(world):
    """A drift of 0 km is not run at all, whatever the sideways spread, and a drift kernel
    told that everything falls at once hands the rain back untouched."""
    g, z, land, _ = world
    today = climate.compute_climate(g, z, land, climate.ClimateParams())
    zero = climate.compute_climate(
        g, z, land, climate.ClimateParams(rain_drift_km=0.0, rain_drift_spread=0.5))
    np.testing.assert_array_equal(zero.precipitation_mm, today.precipitation_mm)

    precip, nbr, rev, out_w = _world_rain(world)
    np.testing.assert_array_equal(climate.drift_rain(precip, nbr, rev, out_w, 1.0), precip)


@pytest.mark.parametrize("spread", [0.0, 0.5])
def test_drifting_rain_keeps_its_water(world, spread):
    """Drift moves rain; it neither makes nor loses any. Cells where the wind's weights do
    not sum to one keep the shortfall where they are rather than dropping it."""
    precip, nbr, rev, out_w = _world_rain(world)
    moved = climate.drift_rain(precip, nbr, rev, out_w, 0.2, spread)
    assert not np.allclose(moved, precip)
    assert moved.sum() == pytest.approx(precip.sum(), rel=1e-9)
    assert moved.min() >= 0.0


def test_drifting_rain_moves_downwind_by_the_drift_distance():
    """One wet cell in a uniform eastward wind at the equator: the rain lands east of it.

    With fall = 1 / (1 + drift / spacing) a parcel takes drift / spacing hops on average.
    On a hex grid a hop does not advance a whole spacing along the wind -- with eddy 0 the
    aligned neighbours split the weight -- so the expected eastward displacement is
    `rain_drift_km` times the mean downwind advance per hop over the spacing, the advance
    read from `out_w` at the source cell. The landed-rain-weighted mean displacement must
    be within 15% of that.
    """
    g = build_goldberg(64)
    xyz = np.ascontiguousarray(g.xyz, dtype=np.float64)
    nbr = np.ascontiguousarray(g.neighbours)
    out_w = np.zeros(nbr.shape, dtype=np.float64)
    climate._outgoing_weights(xyz, nbr, _east_wind(g), 0.0, out_w)
    rev = climate._reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))

    src = int(np.argmax(xyz @ np.array([1.0, 0.0, 0.0])))
    lon = np.arctan2(xyz[:, 1], xyz[:, 0])
    east_km = (np.angle(np.exp(1j * (lon - lon[src])))
               * g.radius_km * np.cos(np.radians(g.lat[src])))
    spacing = climate.mean_spacing_km(g)
    ok = nbr[src] >= 0
    advance = float(np.sum(out_w[src, ok] * east_km[nbr[src, ok]]))
    assert 0.5 * spacing < advance < spacing

    drift_km = 8.0 * spacing
    precip = np.zeros(g.cell_count)
    precip[src] = 1.0
    landed = climate.drift_rain(precip, nbr, rev, out_w, 1.0 / (1.0 + drift_km / spacing))
    moved = float(np.sum(landed * east_km) / landed.sum())
    expected = drift_km * advance / spacing
    assert moved == pytest.approx(expected, rel=0.15), (
        f"rain moved {moved:.3f} km east, expected {expected:.3f}")


def test_drift_is_in_real_kilometres(monkeypatch):
    """The same drift distance means the same kilometres on any sphere, so the share that
    falls each hop differs with the cell spacing. Every other length in ClimateParams is
    scaled by the radius; this one must not be."""
    seen = []
    real = climate.drift_rain

    def spy(precip, nbr, rev, out_w, fall, spread=0.0):
        seen.append(fall)
        return real(precip, nbr, rev, out_w, fall, spread)

    monkeypatch.setattr(climate, "drift_rain", spy)
    p = climate.ClimateParams(rain_drift_km=20.0)
    expected = []
    for radius in (65.0, 6371.0):
        g = build_goldberg(32, radius_km=radius)
        land = g.lat > 30.0
        z = np.where(land, 200.0, -3000.0).astype(np.float32)
        t = np.full(g.cell_count, 15.0)
        climate.precipitation(g, z, land, t, _east_wind(g), p, anchor=False)
        expected.append(1.0 / (1.0 + 20.0 / climate.mean_spacing_km(g)))
    assert seen == pytest.approx(expected, rel=1e-12)
    assert seen[0] < 0.5 < seen[1]


def test_a_mean_anchor_sets_the_land_mean(world):
    g, z, land, _ = world
    cs = climate.compute_seasons(g, z, land, climate.ClimateParams(target_mean_precip_mm=800.0))
    mean = np.average(cs.precipitation_mm[land].astype(np.float64), weights=g.area[land])
    assert mean == pytest.approx(800.0, rel=1e-3)


def test_the_degenerate_anchor_is_refused_with_a_mean_anchor_too(world):
    """The ratio check guards the field, not the statistic it is anchored on: a median in
    the numerical floor is as wrong under a mean anchor as under a median one."""
    g, _, land, cl = world
    area = g.area
    p = cl.precipitation_mm.astype(np.float64)
    mean = np.average(p[land], weights=area[land])
    assert climate._annual_anchor_scale(p, area, land, 600.0, target_mean_mm=800.0) \
        == pytest.approx(800.0 / mean)

    broken = np.full(land.shape, 1e-30)
    broken[np.flatnonzero(land)[:np.count_nonzero(land) // 4]] = 500.0
    with pytest.raises(ValueError, match="degenerate"):
        climate._annual_anchor_scale(broken, area, land, 600.0, target_mean_mm=800.0)


def _band_world(n=48, radius_km=None):
    """An east wind over a sphere whose land is the band 0-150 degrees east, |lat| < 50."""
    g = build_goldberg(n, radius_km=radius_km)
    xyz = g.xyz.astype(np.float64)
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    land = (lon > 0.0) & (lon < 150.0) & (np.abs(g.lat) < 50.0)
    return g, lon, land


def test_the_upper_layer_is_off_by_default(world):
    """Both upper-layer settings default to off, and a length without a share changes nothing."""
    p = climate.ClimateParams()
    assert p.aloft_share == 0.0 and p.aloft_rainout_km == 0.0
    g, z, land, _ = world
    today = climate.compute_climate(g, z, land, p)
    length_only = climate.compute_climate(
        g, z, land, climate.ClimateParams(aloft_rainout_km=30.0))
    np.testing.assert_array_equal(length_only.precipitation_mm, today.precipitation_mm)


@pytest.mark.parametrize("coarse_n", [64, 16])
def test_the_upper_layer_rains_out_all_that_rose(monkeypatch, coarse_n):
    """Nothing leaves the planet: in steady state the upper layer rains out exactly what
    rose into it, over the whole sphere, and nowhere goes negative. Solved on the grid
    itself (64 is finer than this n=48 grid) and on a coarser grid of its own (16)."""
    monkeypatch.setattr(climate, "ALOFT_N", coarse_n)
    g, _, land = _band_world()
    source = np.where(land, 0.0, 1.0)
    rain = climate.aloft_rain(g, source, _east_wind(g), np.ones(g.cell_count), 30.0, 0.07)
    a = g.area.astype(np.float64)
    assert rain.min() >= 0.0
    assert (rain * a).sum() == pytest.approx((source * a).sum(), rel=1e-6)


def test_the_upper_layer_rains_more_where_air_rises():
    """Rain out of the upper layer goes with `rainout_factor`: an ocean planet in an east
    wind, air rising over one half of every latitude circle and sinking over the other,
    rains more on the rising half. (Ascent varies along the wind on purpose: with a source
    the same everywhere and air rising by latitude alone, each circle rains what it
    evaporates whatever its ascent.)"""
    g = build_goldberg(48)
    lon = np.degrees(np.arctan2(g.xyz[:, 1], g.xyz[:, 0]))
    source = np.ones(g.cell_count)
    rising = lon >= 0.0
    ascent = np.where(rising, 1.0, 0.1)
    rain = climate.aloft_rain(g, source, _east_wind(g), ascent, 30.0, 0.07)
    mid = np.abs(g.lat) < 60.0
    assert rain[mid & rising].mean() > 1.5 * rain[mid & ~rising].mean()


def test_a_longer_upper_layer_carries_rain_further_downwind():
    """Rain from the sea lands deeper inland the longer the upper layer's rainout length:
    the rain-weighted mean longitude east of the windward coast, over land within 30
    degrees of the equator, away from the polar sea's sideways mixing."""
    g, lon, land = _band_world()
    source = np.where(land, 0.0, 1.0)
    m = land & (np.abs(g.lat) < 30.0)
    reach = []
    for length in (5.0, 30.0):
        rain = climate.aloft_rain(g, source, _east_wind(g), np.ones(g.cell_count), length,
                                  0.07)
        reach.append((rain[m] * lon[m]).sum() / rain[m].sum())
    assert reach[1] > 3.0 * reach[0]


def test_the_upper_layer_waters_the_interior():
    """Switched on, the upper layer takes a share of the rain from the windward coast to
    the far side of the continent: interior rain against coastal rain, within 30 degrees
    of the equator, rises."""
    g, lon, land = _band_world()
    z = np.where(land, 300.0, -3000.0).astype(np.float32)
    t = np.full(g.cell_count, 20.0)
    low = land & (np.abs(g.lat) < 30.0)
    ratio = []
    for p in (climate.ClimateParams(),
              climate.ClimateParams(aloft_share=0.2, aloft_rainout_km=30.0)):
        rain, _ = climate.precipitation(g, z, land, t, _east_wind(g), p, anchor=False)
        rain = rain.astype(np.float64)
        ratio.append(rain[low & (lon > 100.0)].mean() / rain[low & (lon < 30.0)].mean())
    assert ratio[1] > 1.5 * ratio[0]


def test_the_upper_layer_length_follows_the_radius():
    """`aloft_rainout_km` is in world km at the reference radius, as every transport
    length in ClimateParams except the rain drift: the same pattern on any sphere."""
    out = []
    for radius in (None, 6371.0):
        g, _, land = _band_world(radius_km=radius)
        source = np.where(land, 0.0, 1.0)
        out.append(climate.aloft_rain(g, source, _east_wind(g), np.ones(g.cell_count),
                                      30.0, 0.07))
    np.testing.assert_allclose(out[1], out[0], rtol=1e-6)


def test_moisture_never_exceeds_saturation(world):
    """The saturation cap is what makes the fixed-point iteration converge at all.

    Without it, incoming advection weights sum to more than one where the wind converges,
    the operator stops being a contraction, and moisture grows without bound: measured
    1.3e7 mm/yr before the cap was added.
    """
    g, z, land, _ = world
    p = climate.ClimateParams()
    # A SINGLE solve, because that is where the invariant lives. The seasonal aggregate
    # averages four moisture fields against four different capacities, and the mean of
    # capacities is not the capacity of the mean temperature -- the cap would look violated
    # where it never was.
    one = climate.compute_climate(g, z, land, p)
    capacity = np.exp(p.saturation_gain * (one.temperature_c.astype(np.float64) - 15.0))
    capacity = np.clip(capacity, 0.05, 4.0)
    assert np.all(one.moisture <= capacity + 1e-6)


def test_river_evaporation_is_off_without_a_discharge_field(world):
    """No drainage network, no river source, and bit-for-bit the pre-2c model.

    `coupled.run` has no discharge on pass 0 and every caller that has not eroded anything
    has none ever, so this is the common path rather than an edge case. It is also the
    regression switch: `river_evaporation = 0.0` has to reproduce the same field with a
    discharge field present, or the term is not isolated and nothing measured against it
    means anything.
    """
    g, z, land, _ = world
    p = climate.ClimateParams()
    base = climate.compute_climate(g, z, land, p)
    assert np.array_equal(
        base.precipitation_mm,
        climate.compute_climate(g, z, land, p, discharge=None).precipitation_mm)

    from terrain import flow
    fr = flow.route(np.ascontiguousarray(z, np.float32), g.neighbours, g.arc_dist, g.area,
                    ~land, metrics=False)
    q = np.where(land, fr.acc, 0.0).astype(np.float64)
    off = dataclasses.replace(p, river_evaporation=0.0)
    assert np.array_equal(
        base.precipitation_mm,
        climate.compute_climate(g, z, land, off, discharge=q).precipitation_mm)


def test_a_river_waters_the_ground_it_runs_through(world):
    """The one property `land_recycling` cannot have: a source that is not local rain.

    Recycling returns a fraction of what just fell, so its per-sweep gain is under one and
    an interior converges to zero however it is tuned. A river carries water routed by the
    topography instead of the wind, so putting one through dry ground has to raise the rain
    there. Tested on a synthetic discharge field rather than a routed one, so the assertion
    is about the source term and not about where this particular world's rivers happen to
    run.
    """
    g, z, land, _ = world
    p = climate.ClimateParams()
    base = climate.compute_climate(g, z, land, p).precipitation_mm.astype(np.float64)

    # The driest fifth of land, and a trunk river through it at the area where a channel
    # fills its cell -- the strongest source the parameterisation can produce.
    dry = land & (base <= np.percentile(base[land], 20))
    assert dry.sum() > 50
    q = np.where(dry, FULL_CELL_KM2, 0.0)
    wet = climate.compute_climate(g, z, land, p, discharge=q).precipitation_mm.astype(np.float64)

    assert wet[dry].mean() > base[dry].mean()
    # And it is bounded by saturation, not merely larger: the source fills the deficit in
    # `_advect_step` and cannot push a cell past its capacity however much river it is fed.
    one = climate.compute_climate(g, z, land, p, discharge=q)
    cap = np.clip(np.exp(p.saturation_gain * (one.temperature_c.astype(np.float64) - 15.0)),
                  0.05, 4.0)
    assert np.all(one.moisture <= cap + 1e-6)


def test_open_water_fraction_follows_hydraulic_geometry():
    """Width goes as the square root of discharge, and a cell cannot be more than full."""
    p = climate.ClimateParams()
    q = np.array([0.0, 0.25, 1.0, 100.0]) * FULL_CELL_KM2
    f = climate.open_water_fraction(q, p, 0.1)
    assert f[0] == 0.0
    assert f[1] == pytest.approx(0.5)      # quarter the discharge, half the width
    assert f[2] == pytest.approx(1.0)
    assert f[3] == 1.0                     # clipped; a cell is not more than water


def test_precipitation_falls_from_tropics_to_poles(world):
    """Wet tropics, dry poles -- the trend the capacity model does capture.

    Deliberately NOT asserting a subtropical desert belt. Earth dips near 25-30 degrees
    because air there descends from the top of the Hadley cell already wrung dry over the
    ITCZ, and a surface-only model has no aloft to bring dry air down from. See the module
    docstring in terrain/climate.py for the three surrogates tried and measured. Asserting
    a belt here would only lock in a fiction.
    """
    g, _, land, cl = world
    p = cl.precipitation_mm
    lat = np.abs(g.lat)
    equator = p[lat < 10].mean()
    mid = p[(lat > 37) & (lat < 52)].mean()
    polar = p[lat > 70].mean()
    assert equator > 2 * mid > 4 * polar


def test_the_moisture_sweep_reaches_the_same_distance_on_every_sphere():
    """The unit error `advection_span_km` fixes, pinned so it cannot come back.

    A sweep moves information exactly one cell, so a fixed sweep count is a reach in CELLS.
    The old `iterations` = 400 covered 40 km of world at every radius -- 1.9 R at n=256 but
    0.62 R at n=785 -- so the big worlds were left unfinished in the deep interiors, which
    is the one place anybody was looking. A distance has to come back as the same multiple
    of the radius at both ends of the range.
    """
    p = climate.ClimateParams()
    reach = []
    for n in (64, 192):
        g = build_goldberg(n)
        sweeps = climate.sweeps_for_span(g, p.advection_span_km)
        reach.append(sweeps * climate.mean_spacing_km(g) / g.radius_km)
    assert reach[0] == pytest.approx(reach[1], rel=0.02)
    # A converged n=512 solve needed 1.89 R. Below that the interiors are unfinished rather
    # than dry, and every interior statistic taken off them is measuring the solver.
    assert reach[0] > 1.9


def test_interiors_are_drier_than_coasts_but_not_dead(world):
    g, _, land, cl = world
    p, d = cl.precipitation_mm, cl.coast_distance_km
    coast = p[land & (d < 200)].mean()
    interior = p[land & (d > 800)]
    if interior.size > 10:
        assert interior.mean() < coast
        # Evapotranspiration recycling: without it every drop falling on a continent had to
        # arrive from the sea and interiors came out bone dry. The bound is loose because
        # this fights the orographic term (see the table in ClimateParams) and because it
        # moves with how large the continents happen to be.
        assert coast / interior.mean() < 20.0


def _walk(start, steps, wind, xyz, nbr, downwind):
    c = start
    for _ in range(steps):
        best, best_align = -1, 0.0
        for s in range(nbr.shape[1]):
            j = nbr[c, s]
            if j < 0:
                continue
            align = float((xyz[j] - xyz[c]) @ wind[c])
            if not downwind:
                align = -align
            if align > best_align:
                best_align, best = align, j
        if best < 0:
            return c
        c = best
    return c


def _shadow_ratio(g, land, cl, ridges, steps=4):
    p, wind, xyz, nbr = cl.precipitation_mm, cl.wind, g.xyz, g.neighbours
    up, down = [], []
    for r in ridges:
        a = _walk(r, steps, wind, xyz, nbr, downwind=False)
        b = _walk(r, steps, wind, xyz, nbr, downwind=True)
        if land[a] and land[b]:
            up.append(p[a])
            down.append(p[b])
    return float(np.mean(up) / max(np.mean(down), 1.0)) if up else np.nan


def test_the_shadow_is_actually_orographic():
    """Flatten the terrain and re-measure at the SAME points: the excess is the mountain.

    Measured by walking along the wind, not by looking at the slope ahead of a cell. The
    model rains where air has ALREADY climbed, so a cell just past a crest still carries the
    ascent rain and reads as a wet 'lee'. The shadow only shows a few cells downwind.

    The control is the whole test. Flat ground scores about 1.9x on its own, because
    walking upwind from a ridge heads toward the sea and downwind heads inland, so the raw
    windward/leeward ratio is mostly the coast-to-interior gradient. An earlier version of
    this suite reported 1.9-2.9x "rain shadows" that were very largely continentality.

    Two other framings that do NOT work: comparing the p90/p10 spread (flat terrain gives a
    *wider* spread, 154 against 44.9, because interiors go bone dry without orographic
    rain), and expecting the flat ratio to approach 1.0 (it does not, for the reason above).

    THREE WORLDS, NOT ONE, and this test used to build only the shared fixture. The single
    world was passing on a bar of 1.0 that the surrounding comment already admitted was at
    the edge of the measured spread, and exempting closed depressions from erosion knocked
    it over -- to 0.94 on seed 1. Reading that as a lost rain shadow would have been wrong:
    the orographic ratio barely moved there (1.82 -> 1.75), while the FLAT CONTROL jumped
    1.44 -> 1.86, because `ridges` is drawn from the topography and the new topography puts
    the sample somewhere else. Per-seed isolated ratios before and after that change:

        seed        1       2       3      mean
        before    1.26    2.24    1.38    1.63
        after     0.94    2.30    1.31    1.52

    So the effect is real and the per-world estimate is noise on the same order. Averaging
    the seeds is what the estimate can actually support -- and it is what the note in the
    old version of this test was already doing by hand, outside the suite.

    THE RAW RATIO IS HELD TOO, and it had a test of its own at 1.5 on the shared fixture. One
    world cannot carry that: over seeds 1-8 the raw ratio runs 1.21 to 1.91 on the code that
    bar was set on. It is still worth watching, because its fall was once the first symptom
    of a relief gain that broke the moisture model. Means over those eight seeds:

                                      raw    isolated   mean peak, m
        before any of these           1.56     1.32        493
        before subduction polarity    1.55     1.26        490
        arcs on the upper plate only  1.34     1.19        365
        noise without its jumps       1.46     1.23        320
        deposition, K = 2.7e-6        1.20     1.20        327
        lakes in the climate          1.20     1.18        328
          the same at K = 1.2e-6      1.31     1.37        528
        K = 1.7e-6, set at n=785      1.26     1.29        434

    The fall is the mountains': a quarter lower without the arcs that stood on the plate
    going down. K, through the relief, is what moves it now (1.2e-6 was never shipped with
    the rest). The raw bar was 1.1 while K was 2.7e-6; seeds 1-3 now give 1.29. If it falls
    again, look at the peaks first and the climate second.
    """
    from terrain import coupled

    g = build_goldberg(96)
    raw, isolated = [], []
    for seed in (1, 2, 3):
        crust = stage1.generate_crust_tectonic(g, seed=seed)
        land = crust.land_mask
        res = coupled.run(g, crust.elevation, crust.uplift, ~land,
                          passes=2, steps_per_pass=150)
        z = res.elevation
        flat = np.where(land, 100.0, -3000.0).astype(np.float32)
        flat_cl = climate.compute_climate(g, flat, land)

        # EVERY ridge cell, not a sample. Drawing 400 of the ~2,100 gave this ratio a
        # spread of 0.86-1.51 across draw seeds on a single fixed world -- wider than the
        # effect being measured. The full pool is deterministic and costs nothing.
        ridges = np.flatnonzero(land & (z > np.percentile(z[land], 92)))
        raw.append(_shadow_ratio(g, land, res.climate, ridges))
        isolated.append(raw[-1] / _shadow_ratio(g, land, flat_cl, ridges))

    assert np.mean(raw) > 1.25, f"windward/leeward only {np.mean(raw):.2f}x, {raw}"

    mean_isolated = float(np.mean(isolated))
    # Still a weak bound, and that IS the finding: the orographic signal in this model is
    # weak, and it varies more between worlds than it does between settings. It also fights
    # two other knobs -- land_recycling refills the lee (see the trade-off table in
    # ClimateParams) and wind meandering makes the upwind/downwind walk noisier.
    assert mean_isolated > 1.15, (
        f"relief adds only {mean_isolated:.2f}x over flat ground across three seeds "
        f"({[round(v, 2) for v in isolated]}) -- the shadow is not orographic")


def test_climate_is_reproducible(world):
    """Both entry points, since the pipeline now runs the seasonal one."""
    g, z, land, _ = world
    for solve in (climate.compute_climate, climate.compute_seasons):
        a, b = solve(g, z, land), solve(g, z, land)
        assert np.array_equal(a.precipitation_mm, b.precipitation_mm)
        assert np.array_equal(a.temperature_c, b.temperature_c)


# --------------------------------------------------------------------------------------
# The moisture solver
# --------------------------------------------------------------------------------------


def test_tiled_moisture_solver_reaches_the_jacobi_fixed_point(world, monkeypatch):
    """`_solve_moisture` is only a faster route to the fixed point the Jacobi loop reached.

    Spies on the solver's inputs, runs the shipped `_advect_step` from zero until nothing
    moves, and requires the same precipitation. The span is raised so that neither side
    stops at the cap: this pins where the solver ends up, not how far a capped run gets.
    """
    g, z, land, cl = world
    base = climate.ClimateParams()
    p = dataclasses.replace(base, advection_span_km=20 * base.advection_span_km)
    wind = climate.wind_field(g, p)
    seen = {}

    real_tables = climate._inflow_tables
    real_solve = climate._solve_moisture

    def spy_tables(nbr, rev, out_w, nbr_in, in_w):
        seen.update(nbr=nbr, rev=rev, out_w=out_w)
        return real_tables(nbr, rev, out_w, nbr_in, in_w)

    def spy_solve(nbr_in, in_w, lift_loss, retain, source, capacity, recycle, tiling,
                  max_sweeps, tol=climate.MOISTURE_TOL):
        seen["coeffs"] = (lift_loss, retain, source, capacity, recycle)
        m, sweeps = real_solve(nbr_in, in_w, lift_loss, retain, source, capacity, recycle,
                               tiling, max_sweeps, tol)
        seen.update(sweeps=sweeps, cap=max_sweeps)
        return m, sweeps

    monkeypatch.setattr(climate, "_inflow_tables", spy_tables)
    monkeypatch.setattr(climate, "_solve_moisture", spy_solve)
    precip, _ = climate.precipitation(g, z, land, cl.temperature_c, wind, p, anchor=False)
    assert seen["sweeps"] < seen["cap"], "the tiled solver hit the cap instead of converging"

    n = g.cell_count
    m, new_m, ref = np.zeros(n), np.empty(n), np.zeros(n)
    for _ in range(seen["cap"]):
        climate._advect_step(m, seen["nbr"], seen["rev"], seen["out_w"], *seen["coeffs"],
                             new_m, ref)
        moved = np.abs(new_m - m).max()
        m, new_m = new_m, m
        if moved < 1e-15:
            break
    else:
        pytest.fail("the Jacobi reference did not converge within the cap")

    ref = ref.astype(np.float32)
    assert np.allclose(precip, ref, rtol=1e-6, atol=0.0)
    assert np.median(precip[land]) == pytest.approx(np.median(ref[land]), rel=1e-6)


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128])
def test_moisture_tiles_never_touch_their_own_colour(n):
    """Tiles of one colour run in parallel, so two that touched would race.

    `_moisture_tiling` raises if the colouring fails; the small grids are where it could,
    since there a tile is a large fraction of the sphere and the polar caps are close.
    """
    g = build_goldberg(n)
    p = climate.ClimateParams()
    wind = np.ascontiguousarray(climate.wind_field(g, p), dtype=np.float64)
    order, bptr, by_colour, cptr, _, _ = climate._moisture_tiling(
        np.ascontiguousarray(g.xyz, dtype=np.float64), wind, np.ascontiguousarray(g.neighbours),
        climate.mean_spacing_km(g), g.radius_km)
    assert np.array_equal(np.sort(order), np.arange(g.cell_count))
    assert bptr[-1] == g.cell_count
    assert np.array_equal(np.sort(by_colour), np.arange(bptr.shape[0] - 1))
    assert cptr[-1] == bptr.shape[0] - 1


# --------------------------------------------------------------------------------------
# Work that depends only on the coastline
# --------------------------------------------------------------------------------------


def test_a_shared_setup_gives_the_same_climate(world):
    g, z, land, _ = world
    p = climate.ClimateParams()
    setup = climate.ClimateSetup(g, land, p)
    a = climate.compute_seasons(g, z, land, p)
    b = climate.compute_seasons(g, z, land, p, setup=setup)
    again = climate.compute_seasons(g, z, land, p, setup=setup)
    for f in ("temperature_c", "precipitation_mm", "wind", "sst_anomaly_c",
              "coast_distance_km", "temperature_season", "precipitation_season"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
        assert np.array_equal(getattr(a, f), getattr(again, f)), f


def test_the_coastline_work_runs_once_per_setup(world, monkeypatch):
    """Topography changes every coupling pass and the coastline does not."""
    g, z, land, _ = world
    calls = {"_reverse_slots": 0, "sst_anomaly": 0, "maritime_anomaly": 0}

    def counted(name):
        real = getattr(climate, name)

        def wrapper(*a, **k):
            calls[name] += 1
            return real(*a, **k)
        return wrapper

    for name in calls:
        monkeypatch.setattr(climate, name, counted(name))
    p = climate.ClimateParams()
    setup = climate.ClimateSetup(g, land, p)
    climate.compute_seasons(g, z, land, p, setup=setup)
    climate.compute_seasons(g, z * 0.5, land, p, setup=setup)
    assert calls == {"_reverse_slots": 1, "sst_anomaly": 4, "maritime_anomaly": 4}


def test_a_setup_for_another_coastline_is_refused(world):
    g, z, land, _ = world
    p = climate.ClimateParams()
    setup = climate.ClimateSetup(g, land, p)
    with pytest.raises(ValueError, match="coastline"):
        climate.compute_seasons(g, z, ~land, p, setup=setup)
    with pytest.raises(ValueError, match="parameters"):
        climate.compute_seasons(g, z, land, climate.ClimateParams(meander_deg=1.0), setup=setup)


# --------------------------------------------------------------------------------------
# Review fixes: convergence, seeding, the monsoon's temperature
# --------------------------------------------------------------------------------------


def test_the_anomalies_are_converged_whatever_their_reach(world):
    """A fixed sweep count is converged only while the reach is short against it. At n=785
    the sea-surface anomaly stopped about 2% short; these lengths put this small world in
    the same place (an e-folding of over 100 cells)."""
    g, z, land, _ = world

    def anomalies(tol):
        p = climate.ClimateParams(current_scale_km=100.0, maritime_scale_km=80.0,
                                  anomaly_tol_c=tol)
        return climate.ClimateSetup(g, land, p).anomalies(0.0)

    for got, exact in zip(anomalies(1e-3), anomalies(1e-7)):
        assert np.abs(exact).max() > 0.5
        assert np.abs(got - exact).max() < 2e-3


def test_worlds_do_not_share_one_wind_meander(world):
    g, z, land, _ = world
    a, b = (climate.wind_field(g, climate.ClimateParams(wind_seed=s)) for s in (1, 2))
    assert np.abs(a - b).max() > 0.1
    assert np.array_equal(a, climate.wind_field(g, climate.ClimateParams(wind_seed=1)))


def test_a_mountain_does_not_make_its_own_monsoon(world):
    """The pressure gradient the monsoon follows is between air at one level. Read off the
    surface temperature instead, a cold summit looked like winter and blew air downhill."""
    g, z, land, _ = world
    p = climate.ClimateParams()
    flat = np.where(land, 1.0, -100.0).astype(np.float32)
    top = np.flatnonzero(land)[np.argmin(np.abs(g.lat[land] - 20))]
    bump = 2000.0 * np.exp(-((g.xyz - g.xyz[top]) ** 2).sum(axis=1) / 0.02)
    hill = (flat + np.where(land, bump, 0.0)).astype(np.float32)
    assert hill.max() > 1900.0
    winds = [climate.compute_climate(g, e, land, p, decl_deg=22.0).wind for e in (flat, hill)]
    assert np.abs(winds[0] - winds[1]).max() < 1e-4      # float32 temperature


def test_climate_and_hydrology_agree_on_river_width():
    """One channel, two readers. The climate had a 100 km^2 river at 5 m and hydrology had
    the same river at 22 m, so the water that evaporated and the water on the map were not
    the same water."""
    p = climate.ClimateParams()
    area_km2 = np.array([1.0, 100.0, 1000.0])
    width = flow.channel_width_m(area_km2 * p.river_runoff_mm * 1e-6)
    assert np.allclose(climate.open_water_fraction(area_km2, p, 0.1) * 100.0, width, atol=1e-6)
    assert np.allclose(width, 40.5 * np.sqrt(area_km2 * 600e-6))


# --------------------------------------------------------------------------------------
# Lakes
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def inland_sea():
    """One continent of 130 degrees, with and without a lake in the middle of it. The lake
    is 60 km^2 at production size, over the 50 that counts as an inland sea."""
    g = build_goldberg(64)
    to_centre = np.arccos(np.clip(g.xyz @ np.array([0.8, 0.0, 0.6]), -1, 1))
    land = to_centre < np.radians(65.0)
    z = np.where(land, 100.0, -3000.0).astype(np.float32)
    lake = to_centre < np.sqrt(60.0 / np.pi) / R_WORLD_KM
    assert lake.any()
    shore = land & ~lake & (to_centre < np.radians(12.0))
    return g, z, land, lake, shore


def test_an_inland_sea_waters_and_cools_its_shores(inland_sea):
    g, z, land, lake, shore = inland_sea
    dry = climate.compute_seasons(g, z, land)
    wet = climate.compute_seasons(g, z, land, lake_mask=lake)
    assert wet.precipitation_mm[shore].mean() > 1.1 * dry.precipitation_mm[shore].mean()
    swing = lambda c: np.ptp(c.temperature_season, axis=0)[shore].mean()
    assert swing(wet) < swing(dry) - 1.0


def test_no_lakes_is_the_old_climate(inland_sea):
    g, z, land, lake, _ = inland_sea
    a = climate.compute_seasons(g, z, land)
    b = climate.compute_seasons(g, z, land, lake_mask=np.zeros_like(lake))
    for name in ("temperature_season", "precipitation_season", "wind"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_a_pond_is_no_inland_sea(inland_sea):
    """It evaporates, and it does not bring the coast to its door."""
    g, z, land, lake, _ = inland_sea
    setup = climate.ClimateSetup(g, land)
    pond = np.zeros_like(lake)
    pond[np.flatnonzero(lake)[:2]] = True
    assert np.array_equal(setup.water_distance_km(pond), setup.coast_distance_km)
    assert setup.water_distance_km(lake)[lake].max() == 0.0


def test_a_lake_rains_no_more_than_it_evaporates(inland_sea):
    """The vapour a lake adds comes back as rain somewhere. All of it together is no more
    than the lake can lose, so a lake cannot water itself into overflowing."""
    from terrain import hydrology

    g, z, land, lake, _ = inland_sea
    dry = climate.compute_seasons(g, z, land)
    wet = climate.compute_seasons(g, z, land, lake_mask=lake)
    pet = hydrology.potential_evapotranspiration(wet.temperature_c, hydrology.HydrologyParams())
    extra = ((wet.precipitation_mm - dry.precipitation_mm) * g.area)[lake].sum()
    assert 0.0 < extra < (pet * g.area)[lake].sum()


# --------------------------------------------------------------------------------------
# Seasons follow the land around (Earth size)
# --------------------------------------------------------------------------------------


def _cap(g, deg, lat=0.0):
    """Cells within `deg` of the point at (lat, 0 E)."""
    la = np.radians(lat)
    return g.xyz @ np.array([np.cos(la), 0.0, np.sin(la)]) > np.cos(np.radians(deg))


def test_land_share_runs_from_open_sea_to_the_heart_of_a_continent():
    g = build_goldberg(48, radius_km=6371.0)
    n = g.cell_count
    assert climate.land_share(g, np.ones(n, bool), 2000.0) == pytest.approx(1.0)
    assert not climate.land_share(g, np.zeros(n, bool), 2000.0).any()
    big, islet = _cap(g, 40.0, 45.0), _cap(g, 4.0, 45.0)
    at = np.argmax(g.xyz @ np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4)]))
    heart, lone = (climate.land_share(g, m, 2000.0)[at] for m in (big, islet))
    assert heart > 0.8 and lone < 0.1


def test_small_lands_in_a_wide_sea_have_milder_seasons():
    """Two worlds, one cell, the same latitude, height and distance to the coast: the one
    with little land round it swings less. With the term off they are alike."""
    import dataclasses

    g = build_goldberg(48, radius_km=6371.0)
    n = g.cell_count
    coast = np.full(n, 300.0, dtype=np.float32)
    at = np.argmax(g.xyz @ np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4)]))

    def swing(p, mask):
        share = climate.land_share(g, mask, 2000.0)
        mi = climate._mean_annual_insolation(g.lat, p)
        t = [climate.temperature(g, np.zeros(n), coast, p, decl_deg=d, mean_insol=mi,
                                 land_mask=np.ones(n, bool), land_share=share)[0][at]
             for d in (-20.0, 20.0)]
        return abs(t[1] - t[0])

    on = dataclasses.replace(climate.ClimateParams(), seasonal_land_share=1.0)
    big, small = _cap(g, 40.0, 45.0), _cap(g, 6.0, 45.0)
    assert swing(on, small) < 0.75 * swing(on, big)
    off = climate.ClimateParams()
    assert off.seasonal_land_share == 0.0 and swing(off, small) == swing(off, big)


def test_the_year_is_solved_with_the_land_around_each_cell():
    """`compute_seasons` hands the land share on: with the term up, the seasons widen most
    where there is most land."""
    import dataclasses

    g = build_goldberg(24, radius_km=6371.0)
    land = _cap(g, 40.0, 45.0)
    z = np.where(land, 100.0, -3000.0).astype(np.float32)
    swing = []
    for share in (0.0, 1.0):
        p = dataclasses.replace(climate.ClimateParams(), seasonal_land_share=share)
        swing.append(np.ptp(climate.compute_seasons(g, z, land, p).temperature_season, axis=0))
    more = (swing[1] - swing[0])[land]
    around = climate.land_share(g, land, 2000.0)[land]
    north = g.lat[land] > 30.0
    assert (more[north] > 0.0).all()
    assert np.corrcoef(more[north], around[north])[0, 1] > 0.5


# --------------------------------------------------------------------------------------
# Weighting by side length (Earth size): no rain line along the grid's seams
# --------------------------------------------------------------------------------------


def test_side_lengths_count_at_earth_size_only():
    from terrain import scale

    assert not climate.ClimateParams().edge_weighted
    assert scale.earth().climate.edge_weighted


def test_weighting_by_side_length_keeps_every_cell_passing_all_it_holds():
    g = build_goldberg(32)
    xyz, nbr = np.ascontiguousarray(g.xyz, dtype=np.float64), np.ascontiguousarray(g.neighbours)
    w = np.zeros(nbr.shape)
    climate._outgoing_weights(xyz, nbr, _east_wind(g), 0.15, w, g.edge_len)
    moving = np.abs(g.xyz[:, 2]) < 0.99           # the poles have no east
    np.testing.assert_allclose(w[moving].sum(axis=1), 1.0, atol=1e-12)
    assert (w[nbr < 0] == 0.0).all()


def test_weighting_by_side_length_evens_what_a_cell_takes_in():
    """Under a wind turning the sphere as one, every cell should take in what it gives. Where
    the grid bends its sides are uneven, and counting each side alike missed by up to a
    quarter there; that was the line rainfall drew along the 30 edges of the icosahedron."""
    g = build_goldberg(32)
    xyz, nbr = np.ascontiguousarray(g.xyz, dtype=np.float64), np.ascontiguousarray(g.neighbours)
    axis = np.array([0.3, 0.5, 0.81]) / np.linalg.norm([0.3, 0.5, 0.81])
    wind = np.ascontiguousarray(np.cross(axis, xyz))
    rev = climate._reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))
    j, t = np.where(nbr >= 0, nbr, 0), np.where(rev >= 0, rev, 0)
    far = np.abs(xyz @ axis) < 0.5                # away from the still points of the turn

    def worst(edge):
        w = np.zeros(nbr.shape)
        climate._outgoing_weights(xyz, nbr, wind, 0.0, w, edge)
        return np.abs((w[j, t] * (nbr >= 0)).sum(axis=1) - 1.0)[far].max()

    assert worst(g.edge_len) < 0.4 * worst(None)
