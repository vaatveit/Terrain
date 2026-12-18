"""An older set of plates, kept for what it left in the rocks.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import fossil, minerals, plates, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(64)
    return g, stage1.generate_crust_tectonic(g, seed=2)


def _distance(g, sources):
    dist = np.empty(g.cell_count, dtype=np.float32)
    plates.boundary_distance(sources, g.xyz, g.radius_km, dist,
                             np.empty(g.cell_count, dtype=np.int32), 1e9)
    return dist


def test_the_epoch_is_fixed_by_the_seed(world):
    g, c = world
    again, other = (fossil.fossil_epoch(g, c.is_continental, c.plates, seed=s) for s in (2, 3))
    for name in ("belt_dist_km", "subduction", "overriding", "rift_dist_km", "craton"):
        assert np.array_equal(getattr(again, name), getattr(c.fossil, name)), name
    assert not np.array_equal(other.belt_dist_km, again.belt_dist_km)


def test_cratons_are_the_ground_farthest_from_every_boundary(world):
    g, c = world
    old = plates.build_plates(g, None, 2 + fossil.SEED_OFFSET)
    active = np.zeros(g.cell_count, dtype=bool)
    for pl in (c.plates, old):
        active |= np.isin(pl.boundary_type, (plates.CONVERGENT, plates.DIVERGENT))
    d = _distance(g, active)
    craton, cont = c.fossil.craton, c.is_continental
    assert not (craton & ~cont).any()
    assert g.area[craton].sum() / g.area[cont].sum() == pytest.approx(0.30, abs=0.01)
    assert d[craton].min() >= d[cont & ~craton].max()


def test_old_belts_stand_apart_from_the_present_ones(world):
    g, c = world
    f = c.fossil
    belt = f.belt_dist_km == 0
    assert belt.any() and c.is_continental[belt].all()
    present = _distance(g, c.plates.boundary_type == plates.CONVERGENT)
    decay = plates.PlateParams().for_radius(g.radius_km).orogen_decay_km
    assert present[belt].min() > decay
    assert (f.rift_dist_km == 0).any()
    assert f.subduction.min() >= 0 and f.subduction.max() <= 1
    far = f.belt_dist_km > 1e29
    assert far.any() and (f.subduction[far] == 0).all() and not f.overriding[far].any()


def test_the_old_plates_move_no_ground(world):
    """They mark rocks and ores. Their mountains wore away long ago."""
    g, c = world
    without = stage1.generate_crust_tectonic(g, seed=2, with_fossil=False)
    assert without.fossil is None
    for name in ("elevation", "uplift", "crust_thickness", "land_mask"):
        assert np.array_equal(getattr(without, name), getattr(c, name)), name


def test_iron_formation_lies_inside_the_cratons_it_is_given(world):
    g, c = world
    drawn = minerals.invent_cratons(g, 2, c.is_continental, craton=c.fossil.craton)
    assert np.array_equal(drawn["craton"], c.fossil.craton)
    assert drawn["iron_formation"].any() and not (drawn["iron_formation"] & ~drawn["craton"]).any()
    assert drawn["craton_margin_km"].min() == 0


def test_a_world_without_continents_has_no_fossils():
    g = build_goldberg(24)
    pl = plates.build_plates(g, None, 1)
    f = fossil.fossil_epoch(g, np.zeros(g.cell_count, dtype=bool), pl, seed=1)
    assert not f.craton.any() and (f.belt_dist_km > 1e29).all() and (f.rift_dist_km > 1e29).all()


def test_a_single_plate_has_no_craton_and_no_crash():
    """With no boundary anywhere, no ground is quieter than the rest."""
    import dataclasses

    g = build_goldberg(32)
    pp = dataclasses.replace(plates.PlateParams(), plate_count=1)
    crust = stage1.generate_crust_tectonic(g, seed=1, plate_params=pp)
    assert not crust.fossil.craton.any()
    invented = minerals.invent_cratons(g, 1, crust.land_mask, craton=crust.fossil.craton)
    assert not invented["craton"].any() and not invented["iron_formation"].any()


def _earth_fossil(blend=True):
    import dataclasses

    from terrain import scale
    from terrain.grid import R_EARTH_KM

    e = scale.earth()
    pp = dataclasses.replace(e.plates, orogen_decay_km=3.0 * e.plates.orogen_decay_km,
                             arc_width_km=3.0 * e.plates.arc_width_km,
                             **({} if blend else {"blend_km": 0.0}))
    g = build_goldberg(96, radius_km=R_EARTH_KM)
    return g, stage1.generate_crust_tectonic(g, e.crust, plate_params=pp, seed=3)


def test_old_belt_weights_are_averaged_at_earth_size_only():
    _, c = _earth_fossil(blend=False)
    assert c.fossil.collision is None and c.fossil.arc is None
    _, c = _earth_fossil()
    for v in (c.fossil.collision, c.fossil.arc):
        assert np.isfinite(v).all() and v.min() >= 0.0 and v.max() <= 1.0 + 1e-6


def test_averaging_takes_the_jumps_out_of_the_old_belts():
    """Copied from the one nearest cell of an old belt, which side is on top flips along
    straight lines; rock took its class from it. Averaged, the step there halves at least."""
    g, c = _earth_fossil()
    f = c.fossil
    i = np.repeat(np.arange(g.cell_count), 6)
    j = g.neighbours.ravel()
    i, j = i[j >= 0], j[j >= 0]
    on = c.is_continental & (f.belt_dist_km < 1e29)
    flip = on[i] & on[j] & (f.overriding[i] != f.overriding[j])
    assert flip.sum() > 100
    collision, arc = plates.Convergence(f.subduction, f.overriding).weights()
    for nearest, averaged in ((collision, f.collision), (arc, f.arc)):
        before, after = (np.abs(v[i] - v[j])[flip].mean() for v in (nearest, averaged))
        assert after < 0.5 * before
