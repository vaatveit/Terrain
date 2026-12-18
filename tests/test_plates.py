"""Plate tectonics: Euler poles, boundary classification, derived uplift.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import dataclasses
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import plates, scale, stage1  # noqa: E402
from terrain.grid import R_EARTH_KM, R_WORLD_KM, build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def g():
    return build_goldberg(72)


@pytest.fixture(scope="module")
def pl(g):
    return plates.build_plates(g, plates.PlateParams(), seed=1)


def test_partition_covers_every_cell_exactly_once(g, pl):
    assert pl.plate_id.shape[0] == g.cell_count
    assert pl.plate_id.min() >= 0
    assert pl.plate_id.max() < pl.sites.shape[0]
    assert len(np.unique(pl.plate_id)) == pl.sites.shape[0], "a plate owns no cells"


def test_seeds_respect_the_minimum_separation():
    """Without Poisson-disk rejection, plate sizes come out lottery-distributed."""
    g = build_goldberg(48)
    p = plates.PlateParams(plate_count=14, min_separation_deg=18.0)
    sites = plates.seed_plates(g, p, seed=3)
    dots = sites @ sites.T
    np.fill_diagonal(dots, -1.0)
    min_angle = np.degrees(np.arccos(np.clip(dots.max(), -1, 1)))
    assert min_angle > 12.0, f"closest pair only {min_angle:.1f} deg apart"


def test_plate_sizes_are_not_wildly_uneven(g, pl):
    counts = np.bincount(pl.plate_id, minlength=pl.sites.shape[0])
    assert counts.max() / counts.min() < 12.0


def test_euler_velocity_is_tangent_to_the_sphere(g, pl):
    """Rotation about an Euler pole can have no radial component. A planar velocity field
    cannot satisfy this, which is why the sphere makes the model exact rather than a hack."""
    v = plates.plate_velocity(g.xyz, pl.euler_axis, pl.euler_rate, pl.plate_id,
                              g.radius_km)
    radial = np.einsum("ij,ij->i", v, g.xyz)
    assert np.abs(radial).max() < 1e-9 * max(np.abs(v).max(), 1.0)


def test_plate_speeds_are_earthlike(g, pl):
    v = plates.plate_velocity(g.xyz, pl.euler_axis, pl.euler_rate, pl.plate_id,
                              g.radius_km)
    speed = np.linalg.norm(v, axis=1)  # km/Myr == mm/yr
    assert 1.0 < speed.mean() < 120.0
    assert speed.max() < 200.0


def test_boundaries_lie_exactly_where_plates_meet(g, pl):
    is_b = pl.boundary_type != plates.NONE
    differs = np.zeros(g.cell_count, dtype=bool)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = j >= 0
        differs[ok] |= pl.plate_id[ok] != pl.plate_id[j[ok]]
    assert np.array_equal(is_b, differs)


def test_convergence_sign_is_right_way_round():
    """Two plates rotating oppositely about the same axis must converge somewhere.

    Sign errors here are silent and catastrophic: mountains would appear at rifts.
    """
    g = build_goldberg(48)
    pid = (g.xyz[:, 0] > 0).astype(np.int16)  # split the sphere at x = 0
    axis = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    rate = np.array([0.02, -0.02])  # counter-rotating
    vel = np.ascontiguousarray(
        plates.plate_velocity(g.xyz, axis, rate, pid, g.radius_km))

    b_type = np.zeros(g.cell_count, np.uint8)
    b_stress = np.zeros(g.cell_count, np.float32)
    plates._classify_boundaries(np.ascontiguousarray(g.xyz),
                                np.ascontiguousarray(g.neighbours),
                                np.ascontiguousarray(pid), vel, 2.5, b_type, b_stress)

    boundary = b_type != plates.NONE
    assert boundary.any()
    assert (b_type[boundary] == plates.CONVERGENT).any(), "no convergence anywhere"
    assert (b_type[boundary] == plates.DIVERGENT).any(), "no divergence anywhere"
    # Convergent cells must carry positive normal stress, divergent negative.
    assert np.all(b_stress[b_type == plates.CONVERGENT] > 0)
    assert np.all(b_stress[b_type == plates.DIVERGENT] < 0)


def test_boundary_speed_is_the_full_slip_rate_where_plates_only_slide():
    """Two plates counter-rotating about the pole of their own boundary slide past each
    other and neither close nor part. The normal component alone calls that boundary
    quiet; the relative speed is what says a fault is moving, and how fast.
    """
    g = build_goldberg(48)
    pid = (g.xyz[:, 0] > 0).astype(np.int16)  # boundary is the great circle x = 0
    axis = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rate = np.array([0.02, -0.02])  # counter-rotating about the boundary's pole
    vel = plates.plate_velocity(g.xyz, axis, rate, pid, g.radius_km)

    speed = plates.boundary_speed(g.neighbours, pid, vel)

    boundary = np.zeros(g.cell_count, dtype=bool)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = j >= 0
        boundary[ok] |= pid[ok] != pid[j[ok]]
    slip = 2 * 0.02 * g.radius_km  # rad/Myr x km, and km/Myr == mm/yr
    assert speed[boundary] == pytest.approx(slip, rel=0.01)
    assert np.all(speed[~boundary] == 0.0)


def test_built_plates_carry_speed_on_boundaries_and_nowhere_else(pl):
    is_b = pl.boundary_type != plates.NONE
    assert np.all(pl.boundary_speed[is_b] > 0.0)
    assert np.all(pl.boundary_speed[~is_b] == 0.0)


def _two_hemispheres(axis_xyz):
    """Hemispheres split at x = 0, counter-rotating about `axis_xyz`. Returns the grid, the
    slip and speed fields, and the boundary cells where the plates move appreciably -- the
    ratio of the two means nothing next to the rotation axis, where both go to zero."""
    g = build_goldberg(48)
    pid = (g.xyz[:, 0] > 0).astype(np.int16)
    axis = np.array([axis_xyz, axis_xyz], dtype=float)
    vel = plates.plate_velocity(g.xyz, axis, np.array([0.02, -0.02]), pid, g.radius_km)
    speed = plates.boundary_speed(g.neighbours, pid, vel)
    slip = plates.boundary_slip(g.xyz, g.neighbours, pid, vel,
                                plates.PlateParams().stress_smoothing_passes)
    return g, slip, speed, speed > 0.5 * speed.max()


def test_slip_vanishes_where_plates_meet_head_on():
    """Rotation about z drives the two hemispheres straight at each other across x = 0.
    Differencing speed and `boundary_stress` reads 0.68 of the motion as slip here, because
    that stress takes its normal from one neighbour. The slip field must not."""
    g, slip, speed, moving = _two_hemispheres([0.0, 0.0, 1.0])
    ratio = slip[moving] / speed[moving]
    assert np.median(ratio) < 0.10
    assert np.percentile(ratio, 90) < 0.20


def test_slip_is_the_whole_motion_where_plates_only_slide():
    """Rotation about x, the pole of the boundary itself: all slip, no closing."""
    g, slip, speed, moving = _two_hemispheres([1.0, 0.0, 0.0])
    ratio = slip[moving] / speed[moving]
    assert np.median(ratio) > 0.98
    assert np.percentile(ratio, 10) > 0.95


def test_built_plates_never_slip_faster_than_they_move(pl):
    is_b = pl.boundary_type != plates.NONE
    assert np.all(pl.boundary_slip[is_b] <= pl.boundary_speed[is_b] * (1 + 1e-5))
    assert np.all(pl.boundary_slip[~is_b] == 0.0)
    # Random Euler poles make most boundaries oblique: slip is not a rounding error on speed.
    assert np.median(pl.boundary_slip[is_b] / pl.boundary_speed[is_b]) > 0.2


def _hemisphere_types(axis_xyz):
    """`boundary_types` on the hemispheres of `_two_hemispheres`, and where they move."""
    g = build_goldberg(48)
    pid = (g.xyz[:, 0] > 0).astype(np.int16)
    axis = np.array([axis_xyz, axis_xyz], dtype=float)
    vel = plates.plate_velocity(g.xyz, axis, np.array([0.02, -0.02]), pid, g.radius_km)
    p = plates.PlateParams()
    b_type = plates.boundary_types(g.xyz, g.neighbours, pid, vel, p.transform_ratio,
                                   p.stress_smoothing_passes)
    speed = plates.boundary_speed(g.neighbours, pid, vel)
    return b_type, speed > 0.5 * speed.max(), speed > 0.0


def test_a_boundary_that_only_slides_is_transform_along_its_whole_length():
    """Rotation about x, the pole of the boundary: no closing and no parting anywhere.

    `_classify_boundaries` types these 574 cells 302 transform, 132 convergent and 140
    divergent, because it takes the normal from one neighbour and a jagged boundary leaves
    that tens of degrees off. `derive_uplift` gates on the type, so that scatter became
    alternating blocks of full orogen and none along a single belt."""
    b_type, moving, is_b = _hemisphere_types([1.0, 0.0, 0.0])
    assert np.all(b_type[is_b] == plates.TRANSFORM)
    assert np.all(b_type[~is_b] == plates.NONE)


def test_a_head_on_boundary_is_never_transform():
    """Rotation about z: all closing on one half of the great circle, all parting on the
    other, and no slip to speak of where the plates move appreciably."""
    b_type, moving, is_b = _hemisphere_types([0.0, 0.0, 1.0])
    assert not (b_type[moving] == plates.TRANSFORM).any()
    assert (b_type[moving] == plates.CONVERGENT).any()
    assert (b_type[moving] == plates.DIVERGENT).any()


def test_boundary_type_does_not_flicker_along_strike(g, pl):
    """Neighbouring boundary cells on one plate should mostly agree on what the boundary is.

    The share of such pairs that disagree, n=72, seeds 1 / 2 / 3 / 5 / 13: 0.293 / 0.320 /
    0.258 / 0.313 / 0.282 from the single-neighbour normal, 0.075 / 0.069 / 0.067 / 0.075 /
    0.054 from the boundary's own. What is left is real: obliquity crossing
    `transform_ratio`, and the ends of a boundary at a triple junction."""
    t = pl.boundary_type
    is_b = t != plates.NONE
    differ = pairs = 0
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = (j >= 0) & is_b & is_b[j] & (pl.plate_id == pl.plate_id[j])
        differ += (t[ok] != t[j[ok]]).sum()
        pairs += ok.sum()
    assert differ / pairs < 0.12, f"{differ / pairs:.1%} of along-strike pairs disagree"


def test_boundary_distance_is_zero_on_boundaries_and_grows_inward(g, pl):
    is_b = pl.boundary_type != plates.NONE
    d = pl.boundary_dist_km
    assert np.all(d[is_b] == 0.0)
    assert d[~is_b].min() > 0.0
    # Nothing should be closer than roughly one cell spacing off a boundary.
    spacing = float(np.median(g.arc_dist[g.neighbours >= 0]))
    assert d[~is_b].min() > 0.5 * spacing


def test_boundary_distance_respects_the_triangle_inequality(g, pl):
    """A cheap correctness check on the relaxation sweeps."""
    d = pl.boundary_dist_km
    # Cells past the reach carry a sentinel, not a distance, and the sentinel obeys no
    # triangle inequality. Filter against the reach itself: the old absolute 1e3 km bar
    # was below the Earth sentinel by luck, and once the sphere shrank to 6 km the
    # sentinel slid under it and the test started comparing sentinels to distances.
    reach = plates.UPLIFT_REACH_R * g.radius_km
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = (j >= 0) & (d < reach) & (d[np.maximum(j, 0)] < reach)
        assert np.all(d[ok] <= d[j[ok]] + g.arc_dist[ok, s] + 1e-3)


def test_boundary_mix_is_plausible(g, pl):
    """Earth is roughly 25% convergent, 55% divergent, 20% transform by length.

    The naive threshold (transform whenever tangential exceeds normal) gave 44% transform,
    because random Euler poles produce oblique motion far more often than a real plate
    system does. That was read off the single-neighbour normal; on the boundary's own it is
    52% on this fixture, and 24% at the shipped ratio either way.
    """
    b = pl.boundary_type[pl.boundary_type != plates.NONE]
    frac_transform = (b == plates.TRANSFORM).mean()
    assert 0.05 < frac_transform < 0.40, f"transform fraction {frac_transform:.0%}"
    assert (b == plates.CONVERGENT).any() and (b == plates.DIVERGENT).any()


def test_boundary_warp_bends_boundaries_without_breaking_the_partition(g):
    straight = plates.build_plates(g, plates.PlateParams(boundary_warp=0.0), seed=5)
    warped = plates.build_plates(g, plates.PlateParams(boundary_warp=0.10), seed=5)
    assert not np.array_equal(straight.plate_id, warped.plate_id)
    # Every cell still belongs to exactly one plate, and none has vanished.
    assert len(np.unique(warped.plate_id)) == warped.sites.shape[0]
    # Warping should lengthen the boundary network, not shorten it.
    assert (warped.boundary_type != plates.NONE).sum() > \
           (straight.boundary_type != plates.NONE).sum()


# --------------------------------------------------------------------------------------
# Uplift
# --------------------------------------------------------------------------------------


def test_uplift_is_high_at_convergent_margins_and_low_in_cratons(g, pl):
    is_cont = np.ones(g.cell_count, dtype=bool)
    land = np.ones(g.cell_count, dtype=bool)
    p = plates.PlateParams()
    u = plates.derive_uplift(pl, is_cont, land, p)

    # Against the orogen decay length as the fixture actually sees it, not absolute km.
    # 100 and 900 km were 0.5x and 4.5x the Earth decay length; on this world the decay
    # is a fraction of the radius, so the bands have to be too.
    decay = p.for_radius(pl.radius_km).orogen_decay_km
    near_conv = (pl.boundary_dist_km < 0.5 * decay) & (
        pl.boundary_type[np.maximum(pl.nearest_boundary, 0)] == plates.CONVERGENT)
    interior = pl.boundary_dist_km > 4.5 * decay
    assert near_conv.any() and interior.any()
    assert u[near_conv].mean() > 5 * u[interior].mean()
    assert u.max() <= p.u_max_m_per_myr + 1e-6, "shape function must be clamped before scaling"
    # The cratonic floor applies to ground that is rising. Rift grabens subside, and that
    # negative uplift is what makes tectonic basins -- and hence endorheic lakes -- possible.
    rising = u > 0
    assert u[rising].min() >= p.craton_floor_m_per_myr - 1e-6
    assert u.min() >= -p.u_max_m_per_myr - 1e-6


def test_rift_grabens_subside(g, pl):
    """The boundary table calls for a subsiding graben flanked by uplifted shoulders.

    Clipping uplift at zero silently deleted the subsidence, and the consequence only
    surfaced two stages later as a world with no closed basins and no endorheic lakes.
    """
    is_cont = np.ones(g.cell_count, dtype=bool)
    land = np.ones(g.cell_count, dtype=bool)
    u = plates.derive_uplift(pl, is_cont, land, plates.PlateParams())
    assert (u < 0).any(), "no ground is subsiding anywhere"
    near_div = (pl.boundary_dist_km < 60) & (
        pl.boundary_type[np.maximum(pl.nearest_boundary, 0)] == plates.DIVERGENT)
    if near_div.any():
        assert u[near_div].min() < 0, "rift axes should drop"


def test_uplift_is_zero_over_ocean(g, pl):
    is_cont = np.ones(g.cell_count, dtype=bool)
    land = g.lat > 0  # arbitrary split
    u = plates.derive_uplift(pl, is_cont, land, plates.PlateParams())
    assert np.all(u[~land] == 0.0)


def test_contrast_cap_bounds_the_uplift_ratio(g, pl):
    is_cont = np.ones(g.cell_count, dtype=bool)
    land = np.ones(g.cell_count, dtype=bool)
    uncapped = plates.derive_uplift(pl, is_cont, land, plates.PlateParams())
    capped = plates.derive_uplift(pl, is_cont, land, plates.PlateParams(), contrast_cap=4.0)
    # Measured across RISING ground: the cap bounds the craton-to-orogen ratio and must not
    # lift subsiding grabens back out of the ground.
    up_un, up_cap = uncapped[uncapped > 0], capped[capped > 0]
    assert up_un.max() / up_un.min() > 10
    assert up_cap.max() / up_cap.min() == pytest.approx(4.0, rel=0.01)
    assert capped.min() < 0, "the cap must leave subsidence alone"


# --------------------------------------------------------------------------------------
# Full Stage 1
# --------------------------------------------------------------------------------------


def test_tectonic_stage1_produces_the_declared_outputs(g):
    c = stage1.generate_crust_tectonic(g, seed=2)
    n = g.cell_count
    for name in ("crust_thickness", "crust_density", "elevation", "land_mask",
                 "plate_id", "boundary_type", "boundary_stress", "margin_class", "uplift"):
        assert getattr(c, name).shape[0] == n, f"{name} has the wrong length"
    assert c.land_fraction == pytest.approx(0.29, abs=0.01)
    assert np.all(c.crust_thickness > 0)
    # Not `elevation[land_mask] > 0`: inland basins are land with a floor below the datum.
    # See test_noise_stage1.test_elevation_is_referenced_to_sea_level for the real invariant.
    assert np.all(c.elevation[~c.land_mask] <= 0)


def test_tectonic_stage1_keeps_which_crust_is_continental(g):
    """Crust type decides arc from collision from rift, and it is not recoverable from
    thickness once the orogens have thickened it. It used to be a local that died with
    the function."""
    c = stage1.generate_crust_tectonic(g, seed=2)
    assert c.is_continental.dtype == bool
    assert c.is_continental.shape[0] == g.cell_count
    share = g.area[c.is_continental].sum() / g.area.sum()
    assert share == pytest.approx(stage1.CrustParams().continental_fraction, abs=0.01)


def test_tectonic_thickening_builds_crustal_roots(g):
    """Orogens need a root; that is what lifts them isostatically."""
    c = stage1.generate_crust_tectonic(g, seed=2)
    conv = (c.boundary_type == plates.CONVERGENT)
    # Against the params: the root is t_continental plus some of the convergent
    # thickening, and both were cut ~3x with the rest of the isostasy.
    cp, pp = stage1.CrustParams(), plates.PlateParams()
    assert c.crust_thickness.max() > cp.t_continental_km + 0.5 * pp.convergent_thickening_km, (
        "no crustal root formed")
    if conv.any():
        assert c.crust_thickness[conv].mean() > c.crust_thickness.mean()


def test_tectonic_crust_has_more_relief_than_the_throwaway(g):
    """The whole point of adding tectonics: mountains come from crustal thickening."""
    plain = stage1.generate_crust(g, seed=2)
    tect = stage1.generate_crust_tectonic(g, seed=2)
    assert tect.elevation.max() > 2 * plain.elevation.max()


def test_margins_are_only_assigned_on_the_coast(g):
    c = stage1.generate_crust_tectonic(g, seed=2)
    tagged = c.margin_class != plates.INLAND
    assert tagged.any()
    assert np.all(c.land_mask[tagged]), "a margin was tagged on an ocean cell"
    # Every tagged cell must actually touch water.
    touches = np.zeros(g.cell_count, dtype=bool)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = j >= 0
        touches[ok] |= ~c.land_mask[j[ok]]
    assert np.all(touches[tagged])


def test_tectonic_generation_is_reproducible(g):
    a = stage1.generate_crust_tectonic(g, seed=13)
    b = stage1.generate_crust_tectonic(g, seed=13)
    c = stage1.generate_crust_tectonic(g, seed=14)
    assert np.array_equal(a.elevation, b.elevation)
    assert np.array_equal(a.uplift, b.uplift)
    assert not np.array_equal(a.elevation, c.elevation)


def test_slower_plates_build_lower_mountains(g):
    """Strength used to be normalised by the world's own 90th percentile, so halving every
    plate speed changed nothing at all."""
    everywhere = np.ones(g.cell_count, bool)
    fast, slow = (plates.derive_uplift(plates.build_plates(g, p, 1), everywhere, everywhere, p)
                  for p in (plates.PlateParams(), plates.PlateParams(max_speed_mm_per_yr=20.0)))
    assert slow.mean() < 0.6 * fast.mean()


def test_the_crust_and_the_uplift_read_the_same_strength(g, pl):
    near_type, strength = plates.boundary_strength(pl, plates.PlateParams())
    off = pl.nearest_boundary < 0
    assert (near_type[off] == plates.NONE).all() and (strength[off] == 0).all()
    stress = np.abs(pl.boundary_stress)
    b = pl.boundary_type != plates.NONE
    assert np.allclose(strength[b], np.minimum(stress[b] / 50.0, 1.5))


def test_the_plate_count_asked_for_is_the_count_returned(g):
    """Relaxing the spacing when stuck has to loosen it. It tightened it, and asking for 120
    plates at 18 degrees returned 76."""
    p = plates.PlateParams(plate_count=120, min_separation_deg=18.0)
    assert plates.seed_plates(g, p, 1).shape[0] == 120


# --------------------------------------------------------------------------------------
# Which plate goes down
# --------------------------------------------------------------------------------------


def ocean_under_continent():
    """Two hemispheres meeting at x = 0, plate 0 ocean and plate 1 continent, closing on
    one half of the great circle and parting on the other."""
    g = build_goldberg(48)
    pid = (g.xyz[:, 0] > 0).astype(np.int16)
    axis = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    rate = np.array([1.0, -1.0]) * 25.0 / g.radius_km       # 50 mm/yr at the equator
    vel = plates.plate_velocity(g.xyz, axis, rate, pid, g.radius_km)
    passes = plates.PlateParams().stress_smoothing_passes
    b, closing, _ = plates._boundary_motion(g.xyz, g.neighbours, pid, vel, passes)
    stress = np.zeros(g.cell_count, dtype=np.float32)
    stress[b] = closing
    b_type = plates.boundary_types(g.xyz, g.neighbours, pid, vel, 2.5, passes)
    dist = np.empty(g.cell_count, dtype=np.float32)
    source = np.empty(g.cell_count, dtype=np.int32)
    reach = plates.UPLIFT_REACH_R * g.radius_km
    plates.boundary_distance(b_type != plates.NONE, g.xyz, g.radius_km, dist, source, reach)
    dist[dist > 1e29] = 10.0 * reach                        # as build_plates does
    pl = plates.Plates(
        plate_id=pid, sites=np.array([[-1.0, 0, 0], [1.0, 0, 0]]), euler_axis=axis,
        euler_rate=rate, boundary_type=b_type, boundary_stress=stress,
        boundary_speed=plates.boundary_speed(g.neighbours, pid, vel),
        boundary_slip=plates.boundary_slip(g.xyz, g.neighbours, pid, vel, passes),
        boundary_dist_km=dist, nearest_boundary=source, radius_km=g.radius_km)
    return g, pl, pid == 1


def test_the_arc_stands_on_the_overriding_side_only():
    g, pl, cont = ocean_under_continent()
    c = plates.convergence(g, pl, cont)
    near = pl.nearest_boundary >= 0
    assert c.overriding[near & (pl.plate_id == 1)].all()
    assert not c.overriding[near & (pl.plate_id == 0)].any()
    collision, arc = c.weights()
    assert (arc[pl.plate_id == 0] == 0).all()
    closing = near & (pl.boundary_type[np.maximum(pl.nearest_boundary, 0)]
                      == plates.CONVERGENT)
    assert np.allclose(c.subduction[closing], 1.0)       # ocean right at the line
    assert (c.subduction[~closing] == 0).all()
    assert np.allclose(arc[closing & cont], 1.0)
    assert np.allclose(collision[closing & cont], 0.4)
    assert np.allclose(collision[closing & ~cont], 0.0)


def test_a_plate_advances_where_it_moves_toward_the_line():
    """Both plates of this pair move at 25 mm/yr: toward the line on the half where it
    closes and away from it on the half where it opens."""
    g, pl, _ = ocean_under_continent()
    advance = plates.plate_advance(g, pl)
    at = np.maximum(pl.nearest_boundary, 0)
    near = pl.nearest_boundary >= 0
    for kind, sign in ((plates.CONVERGENT, 1.0), (plates.DIVERGENT, -1.0)):
        # Off the poles, where the plates move appreciably.
        ground = near & (pl.boundary_type[at] == kind) & (np.abs(g.xyz[at, 2]) < 0.5)
        for plate in (0, 1):
            got = advance[ground & (pl.plate_id == plate)]
            want = sign * 25.0 * np.sqrt(1.0 - g.xyz[at, 2] ** 2)[ground & (pl.plate_id == plate)]
            assert np.allclose(got, want, atol=2.5), (kind, plate)
    assert (advance[~near] == 0).all()


def test_the_advances_of_two_plates_add_up_to_their_closing_rate(g, pl):
    """On boundaries as jagged as a world's, where averaging directions along the belt
    without minding which side each faces cancels them and leaves nearly random ones."""
    vel = plates.plate_velocity(g.xyz, pl.euler_axis, pl.euler_rate, pl.plate_id, g.radius_km)
    b, closing, _ = plates._boundary_motion(g.xyz, g.neighbours, pl.plate_id, vel,
                                            plates.PlateParams().stress_smoothing_passes)
    advance = plates.plate_advance(g, pl)
    across = pl.plate_id[g.neighbours[b]] != pl.plate_id[b][:, None]
    other = g.neighbours[b, across.argmax(axis=1)]
    wrong = np.abs(advance[b] + advance[other] - closing)
    assert np.median(wrong) < 0.1 * np.median(np.abs(closing))


def test_a_plate_that_stands_still_advances_nowhere():
    """The closing rate is shared by both sides of a boundary. This is not."""
    g, pl, _ = ocean_under_continent()
    pl = dataclasses.replace(pl, euler_rate=pl.euler_rate * np.array([1.0, 0.0]))
    advance = plates.plate_advance(g, pl)
    assert np.abs(advance[pl.plate_id == 1]).max() == 0
    assert advance[pl.plate_id == 0].max() > 20


def test_a_cell_nearest_the_far_side_still_reads_its_own_plate():
    """A cell's nearest boundary cell can stand on the other plate."""
    g, pl, _ = ocean_under_continent()
    pl = dataclasses.replace(pl, euler_rate=pl.euler_rate * np.array([1.0, 0.0]))
    before = plates.plate_advance(g, pl)
    cell = int(np.flatnonzero((pl.plate_id == 0) & (pl.boundary_dist_km == 0)
                              & (before > 20))[0])
    far_side = next(j for j in g.neighbours[cell] if j >= 0 and pl.plate_id[j] == 1)
    source = pl.nearest_boundary.copy()
    source[cell] = far_side
    after = plates.plate_advance(g, dataclasses.replace(pl, nearest_boundary=source))
    assert after[cell] == pytest.approx(before[cell], rel=0.1)


def test_continents_meeting_make_no_arc():
    g, pl, _ = ocean_under_continent()
    c = plates.convergence(g, pl, np.ones(g.cell_count, dtype=bool))
    assert c.subduction.max() == 0
    collision, arc = c.weights()
    assert (arc == 0).all() and (collision == 1).all()
    # Nothing to choose between them, so the lower id goes down, and only one of them.
    near = pl.nearest_boundary >= 0
    assert np.array_equal(c.overriding[near], pl.plate_id[near] == 1)


def test_subduction_fades_as_the_ocean_draws_back_from_the_boundary():
    """Ocean crust begins at a set distance behind plate 0's edge: full within 2 km at
    production size, gone by 6."""
    g, pl, _ = ocean_under_continent()
    scale = g.radius_km / R_WORLD_KM
    behind = np.arcsin(np.clip(-g.xyz[:, 0], -1, 1)) * g.radius_km / scale
    peak = [plates.convergence(g, pl, behind < km).subduction.max() for km in (1.0, 4.0, 8.0)]
    assert peak[0] > 0.9          # 2 km is 1.2 cells on this fixture
    assert 0.2 < peak[1] < 0.8
    assert peak[2] == 0.0


def test_uplift_loses_the_arc_on_the_plate_going_down():
    g, pl, _ = ocean_under_continent()
    land = np.ones(g.cell_count, dtype=bool)
    c = plates.Convergence(subduction=np.ones(g.cell_count, np.float32),
                           overriding=pl.plate_id == 1)
    u = plates.derive_uplift(pl, land, land, convergence=c)
    p = plates.PlateParams().for_radius(g.radius_km)
    closing = pl.boundary_type[np.maximum(pl.nearest_boundary, 0)] == plates.CONVERGENT
    band = (closing & (pl.nearest_boundary >= 0)
            & (np.abs(pl.boundary_dist_km - p.arc_offset_km) < 0.5 * p.arc_width_km))
    assert u[band & (pl.plate_id == 0)].max() <= p.craton_floor_m_per_myr
    assert u[band & (pl.plate_id == 1)].mean() > 20
    # Without it nothing changes.
    none = plates.Convergence(subduction=np.zeros(g.cell_count, np.float32),
                              overriding=pl.plate_id == 1)
    collision_only = plates.derive_uplift(pl, land, land, convergence=none)
    assert (collision_only <= plates.derive_uplift(pl, land, land)).all()


# --------------------------------------------------------------------------------------
# Foreland basins
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("belt_width", [1.0, 3.0])
def test_ground_sinks_outboard_of_a_collision(belt_width):
    """A mountain belt is a load, and the plate beside it bends down under it."""
    g, pl, _ = ocean_under_continent()
    land = np.ones(g.cell_count, dtype=bool)                 # continent on both sides
    p = plates.PlateParams(orogen_decay_km=2.04 * belt_width, arc_width_km=1.02 * belt_width)
    conv = plates.convergence(g, pl, land, p)
    u = plates.derive_uplift(pl, land, land, p, convergence=conv)
    sink = plates.foreland(pl, land, p, conv)
    near = np.maximum(pl.nearest_boundary, 0)
    full = ((pl.nearest_boundary >= 0) & (pl.boundary_type[near] == plates.CONVERGENT)
            & (pl.boundary_stress[near] > 40.0))
    decay = p.for_radius(g.radius_km).orogen_decay_km
    assert 2.8 * decay < plates.UPLIFT_REACH_R * g.radius_km, "the trough is out of reach"
    trough = full & (np.abs(pl.boundary_dist_km / decay - 2.5) < 0.3)
    axis = full & (pl.boundary_dist_km < 0.5 * decay)
    assert trough.any() and axis.any()
    assert u[trough].mean() < -5.0
    assert u[axis].mean() > 50.0
    assert sink[trough].mean() > 0.6 and sink[axis].mean() < 0.02
    assert (sink[~full & (pl.boundary_type[near] == plates.DIVERGENT)] == 0).all()


def test_no_foreland_on_ocean_crust():
    g, pl, cont = ocean_under_continent()
    assert (plates.foreland(pl, cont)[~cont] == 0).all()


# --------------------------------------------------------------------------------------
# Blended boundary influence (Earth size)
# --------------------------------------------------------------------------------------


def _earth_crust(blend=True, n=96, seed=3):

    e = scale.earth()
    # Belts three times as wide, as the `continents` preset has them.
    pp = dataclasses.replace(e.plates, orogen_decay_km=3.0 * e.plates.orogen_decay_km,
                             arc_width_km=3.0 * e.plates.arc_width_km)
    if not blend:
        pp = dataclasses.replace(pp, blend_km=0.0)
    g = build_goldberg(n, radius_km=R_EARTH_KM)
    return g, pp, stage1.generate_crust_tectonic(g, e.crust, plate_params=pp, seed=seed,
                                                 with_fossil=False)


def test_blending_is_off_by_default():
    assert plates.PlateParams().blend_km == 0.0 and plates.PlateParams().wander_km == 0.0
    _, _, crust = _earth_crust(blend=False)
    assert crust.influence is None


def test_blended_influence_stays_inside_what_the_boundaries_hold():
    g, pp, crust = _earth_crust()
    inf = crust.influence
    for k in ("collision", "arc", "load", "opening", "sliding", "dist_km"):
        v = getattr(inf, k)
        assert v.shape == (g.cell_count,) and np.isfinite(v).all() and v.min() >= 0.0, k
    near_type, strength = plates.boundary_strength(crust.plates, pp)
    top = strength[near_type > 0].max()
    assert (inf.load + inf.opening + inf.sliding).max() <= top * 1.0001


def test_blending_takes_most_of_the_jumps_out_of_uplift():
    def jumps(crust, g):
        land = crust.land_mask
        i = np.repeat(np.arange(g.cell_count), 6)
        j = g.neighbours.ravel()
        ok = j >= 0
        i, j = i[ok], j[ok]
        ok = land[i] & land[j] & (crust.plates.boundary_dist_km[i] > 500.0)
        i, j = i[ok], j[ok]
        return (np.abs(crust.uplift[i] - crust.uplift[j]) > 200.0).mean()

    g, _, old = _earth_crust(blend=False)
    _, _, new = _earth_crust()
    assert np.array_equal(old.plates.boundary_type, new.plates.boundary_type)
    assert jumps(old, g) > 0.0
    assert jumps(new, g) < 0.5 * jumps(old, g)


def test_a_boundary_of_one_kind_keeps_its_uplift_when_blended():
    """Nothing to mix: a belt that closes alike along its length rises as before, plus the
    background uplift that is now added everywhere."""
    g, pl, _ = ocean_under_continent()
    n = g.cell_count
    stress = np.where(pl.boundary_type > 0, 50.0, 0.0).astype(np.float32)
    kind = np.where(pl.boundary_type > 0, plates.CONVERGENT, 0).astype(np.uint8)
    pl = dataclasses.replace(pl, boundary_stress=stress, boundary_type=kind)
    land = np.ones(n, dtype=bool)
    p = dataclasses.replace(plates.PlateParams(), blend_km=0.3 * g.radius_km / 64.9,
                            blend_share=0.3)
    conv = plates.Convergence(subduction=np.zeros(n, np.float32), overriding=pl.plate_id == 1)
    inf = plates.influence(g, pl, conv, p, seed=1)
    reached = pl.nearest_boundary >= 0
    assert inf.collision[reached] == pytest.approx(1.0, abs=1e-5)
    assert (inf.collision[~reached] == 0).all()
    old = plates.derive_uplift(pl, land, land, p, convergence=conv)
    new = plates.derive_uplift(pl, land, land, p, convergence=conv, influence=inf)
    rising = old > 10.0
    gap = (new - old)[rising]
    assert gap.min() >= -1e-3 and gap.max() <= p.craton_floor_m_per_myr + 1e-3
    assert new[~reached] == pytest.approx(p.craton_floor_m_per_myr)


def test_influence_is_zero_for_kinds_of_boundary_that_are_not_there():
    g, pl, _ = ocean_under_continent()
    n = g.cell_count
    kind = np.where(pl.boundary_type > 0, plates.TRANSFORM, 0).astype(np.uint8)
    pl = dataclasses.replace(pl, boundary_type=kind)
    conv = plates.Convergence(np.zeros(n, np.float32), np.zeros(n, dtype=bool))
    inf = plates.influence(g, pl, conv, dataclasses.replace(plates.PlateParams(), blend_km=0.5),
                           seed=1)
    assert not inf.collision.any() and not inf.arc.any() and not inf.opening.any()
    assert inf.sliding.any()


def test_the_rock_map_reads_the_averaged_boundaries():
    """Take the averaged arcs away and the volcanic rock of today's boundaries goes too."""
    from terrain import lithology

    e = scale.earth()
    g = build_goldberg(32, radius_km=R_EARTH_KM)
    crust = stage1.generate_crust_tectonic(g, e.crust, plate_params=e.plates, seed=3)
    none = dataclasses.replace(
        crust, influence=dataclasses.replace(crust.influence,
                                             arc=np.zeros_like(crust.influence.arc)))
    with_arcs, without = (
        (lithology.build(g, c, c.fossil, e.lithology, seed=3, plate_params=e.plates)
         == lithology.VOLCANIC).sum() for c in (crust, none))
    assert without < with_arcs


def test_a_value_alike_on_every_boundary_cell_is_that_value_once_blended():
    g, pl, _ = ocean_under_continent()
    p = dataclasses.replace(plates.PlateParams(), blend_km=0.3 * g.radius_km / 64.9,
                            blend_share=0.3)
    b = np.flatnonzero(pl.boundary_type != plates.NONE)
    upper = np.ones(b.size, dtype=np.int64)       # plate 1 on top all along
    out = plates.blend_boundary(g, pl.plate_id, b, upper, [np.full(b.size, 7.0)],
                                [np.full(b.size, 3.0)], p, g.radius_km)
    reached = pl.nearest_boundary >= 0
    np.testing.assert_allclose(out[0, reached], 7.0, rtol=1e-5)
    np.testing.assert_allclose(out[1, reached & (pl.plate_id == 1)], 3.0, rtol=1e-5)
    assert not out[1, pl.plate_id == 0].any(), "a value of the upper plate on the lower one"
    assert not out[:, ~reached].any()


def test_influence_is_one_case_of_blend_boundary():
    g, pl, _ = ocean_under_continent()
    n = g.cell_count
    p = dataclasses.replace(plates.PlateParams(), blend_km=0.5, blend_share=0.3)
    conv = plates.Convergence(np.full(n, 0.5, np.float32), pl.plate_id == 1)
    inf = plates.influence(g, pl, conv, p, seed=1)
    b = np.flatnonzero(pl.boundary_type != plates.NONE)
    rate = np.clip(np.abs(pl.boundary_stress[b].astype(np.float64))
                   / p.full_uplift_rate_mm_per_yr, 0.0, 1.5)
    opening, = plates.blend_boundary(
        g, pl.plate_id, b, plates.upper_plate(g, pl, conv, b),
        [np.where(pl.boundary_type[b] == plates.DIVERGENT, rate, 0.0)],
        np.zeros((0, b.size)), p, g.radius_km)
    np.testing.assert_allclose(opening, inf.opening, atol=1e-6)
