"""The rock map, and what it does to erosion.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import dataclasses
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import lithology, plates, stage1, stage2  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402

SHARES = {lithology.SHIELD: .115, lithology.METAMORPHIC: .041, lithology.GRANITE: .074,
          lithology.VOLCANIC: .067, lithology.CARBONATE: .152, lithology.BASIN_FILL: .155,
          lithology.OPHIOLITE: .01}


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(96)
    crust = stage1.generate_crust_tectonic(g, seed=3)
    return g, crust, lithology.build(g, crust, crust.fossil, seed=3)


def test_no_class_exceeds_its_share(world):
    g, crust, rock = world
    land = crust.land_mask
    total = g.area[land].sum()
    got = {c: g.area[land & (rock == c)].sum() / total for c in SHARES}
    for code, share in SHARES.items():
        assert got[code] <= share + .01, lithology.NAMES[code]
    # Cratons and warm lowland are always there to be had; arcs and basins need not be.
    for code in (lithology.SHIELD, lithology.CARBONATE):
        assert got[code] == pytest.approx(SHARES[code], abs=.01), lithology.NAMES[code]
    assert all(got[c] > 0 for c in SHARES), got
    assert (rock[~land] == lithology.WATER).all() and (rock[land] != lithology.WATER).all()


def test_rocks_stand_where_their_makers_did(world):
    g, crust, rock = world
    assert crust.fossil.craton[rock == lithology.SHIELD].all()
    assert (crust.uplift[rock == lithology.BASIN_FILL] < 0).all()
    past = np.abs(plates.paleolatitude(g.xyz, crust.plates, 100.0))
    assert past[rock == lithology.CARBONATE].max() < 50.0
    _, arc = crust.convergence.weights()
    assert (arc[rock == lithology.VOLCANIC] > 0).all()


def test_the_map_is_fixed_by_the_seed(world):
    g, crust, rock = world
    assert np.array_equal(rock, lithology.build(g, crust, crust.fossil, seed=3))


def test_a_world_with_no_arcs_still_builds(world):
    """No boundary in reach of either epoch: those shares fall to plain sediment."""
    g, crust, _ = world
    n = g.cell_count
    quiet = dataclasses.replace(
        crust, uplift=np.where(crust.land_mask, 2.0, 0.0).astype(np.float32),
        plates=dataclasses.replace(
            crust.plates, nearest_boundary=np.full(n, -1, np.int32),
            boundary_type=np.zeros(n, np.uint8),
            boundary_dist_km=np.full(n, 1e3, np.float32)),
        convergence=plates.Convergence(np.zeros(n, np.float32), np.zeros(n, bool)))
    far = np.full(n, 1e30, np.float32)
    old = dataclasses.replace(crust.fossil, belt_dist_km=far, rift_dist_km=far,
                              subduction=np.zeros(n, np.float32),
                              overriding=np.zeros(n, bool))
    rock = lithology.build(g, quiet, old, seed=3)
    assert set(np.unique(rock)) == {lithology.WATER, lithology.SHIELD, lithology.CARBONATE,
                                    lithology.CLASTIC}


def test_erodibility_leaves_the_mean_alone(world):
    """`LemParams.K` was calibrated on one rock everywhere, so it has to stay the middle."""
    g, crust, rock = world
    land = crust.land_mask
    k = lithology.erodibility(rock, g.area, land)
    assert np.average(np.log(k[land]), weights=g.area[land]) == pytest.approx(0.0, abs=1e-9)
    assert (k[~land] == 1.0).all() and np.isfinite(k).all()
    assert k[rock == lithology.BASIN_FILL][0] > k[rock == lithology.CLASTIC][0] \
        > k[rock == lithology.SHIELD][0]


def _island(erodibility, g=None, n_steps=60):
    g = g or build_goldberg(32)
    land = np.arccos(np.clip(g.xyz[:, 2], -1, 1)) < 1.6
    z0 = np.where(land, 10.0, -100.0).astype(np.float32)
    u = np.where(land, 50.0, 0.0).astype(np.float32)
    return g, land, stage2.evolve(g, z0, u, ~land, n_steps=n_steps,
                                  erodibility=erodibility).elevation


def test_hard_rock_stands_higher():
    g = build_goldberg(32)
    east = g.xyz[:, 0] > 0
    g, land, z = _island(np.where(east, 0.5, 2.0), g)
    assert z[land & east].mean() > 1.5 * z[land & ~east].mean()


def test_uniform_rock_changes_nothing():
    g, _, plain = _island(None)
    _, _, ones = _island(np.ones(g.cell_count), g)
    assert np.array_equal(plain, ones)


def test_the_past_latitude_follows_the_plate():
    """90 degrees of motion about x, at Earth's rate for this sphere, takes a pole to the
    equator."""
    g = build_goldberg(16)
    rate = 1.0                                           # rad/Myr on this small sphere
    pl = plates.Plates(*[None] * 10, radius_km=g.radius_km)
    pl.plate_id = np.zeros(g.cell_count, np.int16)
    pl.euler_axis, pl.euler_rate = np.array([[1.0, 0.0, 0.0]]), np.array([rate])
    age = np.pi / 2 / (rate * g.radius_km / 6371.0)
    past = plates.paleolatitude(g.xyz, pl, age)
    assert abs(past[np.argmax(g.xyz[:, 2])]) < 2.0
    assert np.allclose(plates.paleolatitude(g.xyz, pl, 0.0), g.lat, atol=1e-4)


def test_thick_sediment_becomes_basin_fill():
    rock = np.array([lithology.WATER, lithology.SHIELD, lithology.SHIELD, lithology.CLASTIC],
                    dtype=np.uint8)
    out = lithology.relabel_sediment(rock, np.array([50.0, 9.9, 10.0, 50.0]))
    assert out.tolist() == [lithology.WATER, lithology.SHIELD, lithology.BASIN_FILL,
                            lithology.BASIN_FILL]
    assert rock[2] == lithology.SHIELD                     # a copy
