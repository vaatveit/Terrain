"""Noise and throwaway Stage 1.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import noise, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def g():
    return build_goldberg(48)


# --------------------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------------------


def _sample(n=4000, seed=5, scale=4.0):
    rng = np.random.default_rng(seed)
    p = rng.standard_normal((n, 3))
    return np.ascontiguousarray(p / np.linalg.norm(p, axis=1, keepdims=True) * scale)


def test_simplex_is_bounded_and_centred():
    pts = _sample()
    perm = noise.permutation(1)
    v = np.array([noise.simplex3(*p, perm, noise.GRAD3) for p in pts])
    assert np.all(np.abs(v) <= 1.2), "simplex noise escaped its nominal range"
    assert abs(v.mean()) < 0.1, "noise should be roughly zero-mean"
    assert v.std() > 0.15, "noise is suspiciously flat"


def test_noise_is_deterministic_and_seed_dependent():
    pts = _sample()
    out = np.empty(pts.shape[0])
    a = noise.fbm(pts, noise.permutation(7), noise.GRAD3, 4, 2.0, 2.0, 0.5, out).copy()
    b = noise.fbm(pts, noise.permutation(7), noise.GRAD3, 4, 2.0, 2.0, 0.5, out).copy()
    c = noise.fbm(pts, noise.permutation(8), noise.GRAD3, 4, 2.0, 2.0, 0.5, out).copy()
    assert np.array_equal(a, b), "same seed must give identical output"
    assert not np.allclose(a, c), "different seeds must give different output"


def test_noise_has_no_jumps():
    """Each corner's contribution has to reach zero before the cell it belongs to ends. With
    a falloff radius of sqrt(0.6) it does not, and the field stepped by up to 0.003 across
    every cell face."""
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-20.0, 20.0, (2_000_000, 3))
    a, b = np.empty(len(xyz)), np.empty(len(xyz))
    perm = noise.permutation(1)
    noise.fbm(xyz, perm, noise.GRAD3, 1, 1.0, 2.0, 0.5, a)
    xyz[:, 0] += 1e-6
    noise.fbm(xyz, perm, noise.GRAD3, 1, 1.0, 2.0, 0.5, b)
    assert np.abs(a - b).max() < 1e-5
    # Everything that thresholds or scales noise was tuned on this amplitude.
    assert a.std() == pytest.approx(0.426, abs=0.004)


def test_noise_is_continuous_on_the_sphere():
    """Nearby points must give nearby values -- no seams, no pole pinching.

    This is the payoff for sampling 3D at unit vectors rather than 2D over (lon, lat):
    continuity is automatic, including across the antimeridian and at both poles.
    """
    perm = noise.permutation(3)
    rng = np.random.default_rng(0)
    base = rng.standard_normal((2000, 3))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    direction = rng.standard_normal((2000, 3))

    out = np.empty(2000)

    def max_change(eps):
        near = base + direction * eps
        near /= np.linalg.norm(near, axis=1, keepdims=True)
        a = noise.fbm(np.ascontiguousarray(base * 3), perm, noise.GRAD3,
                      4, 2.0, 2.0, 0.5, out).copy()
        b = noise.fbm(np.ascontiguousarray(near * 3), perm, noise.GRAD3,
                      4, 2.0, 2.0, 0.5, out).copy()
        return float(np.max(np.abs(b - a)))

    # An absolute tolerance would be arbitrary -- the field is Lipschitz, so the honest
    # test is that the response SCALES with the displacement. A seam or a pole singularity
    # would keep the maximum change large however small the step gets.
    coarse = max_change(4e-3)
    fine = max_change(1e-3)
    assert fine < coarse, "shrinking the step must shrink the change"
    assert fine < 0.4 * coarse, f"response is not scaling with displacement ({fine:.4f} vs {coarse:.4f})"


def test_antimeridian_and_poles_have_no_seam():
    """lon=+180 and lon=-180 are the same point in 3D, so they cannot disagree."""
    perm = noise.permutation(4)
    lat = np.radians(np.linspace(-89.9, 89.9, 200))
    for lon_a, lon_b in ((np.pi, -np.pi),):
        a = np.stack([np.cos(lat) * np.cos(lon_a), np.cos(lat) * np.sin(lon_a), np.sin(lat)], 1)
        b = np.stack([np.cos(lat) * np.cos(lon_b), np.cos(lat) * np.sin(lon_b), np.sin(lat)], 1)
        out = np.empty(200)
        va = noise.fbm(np.ascontiguousarray(a * 2), perm, noise.GRAD3, 5, 2.0, 2.0, 0.5, out).copy()
        vb = noise.fbm(np.ascontiguousarray(b * 2), perm, noise.GRAD3, 5, 2.0, 2.0, 0.5, out).copy()
        assert np.max(np.abs(va - vb)) < 1e-9


def test_domain_warp_changes_the_field():
    pts = _sample()
    out = np.empty(pts.shape[0])
    plain = noise.fbm(pts, noise.permutation(9), noise.GRAD3, 4, 2.0, 2.0, 0.5, out).copy()
    warped = noise.warped_fbm(pts, noise.permutation(9), noise.GRAD3, 4, 2.0, 2.0, 0.5,
                              0.4, 2.0, out).copy()
    assert not np.allclose(plain, warped)
    assert np.isfinite(warped).all()


# --------------------------------------------------------------------------------------
# Stage 1
# --------------------------------------------------------------------------------------


def test_area_quantile_is_area_weighted_not_count_weighted():
    """One huge cell must outweigh many small ones. A plain np.quantile gets this wrong."""
    values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    area = np.array([1.0, 1.0, 1.0, 97.0], dtype=np.float32)
    assert stage1.area_quantile(values, area, 0.5) == pytest.approx(3.0)
    assert np.quantile(values, 0.5) == pytest.approx(1.5)  # what we must NOT get


def test_label_components_on_a_split_graph():
    #  0-1-2   3-4   (two components)
    nbr = np.array([[1, -1], [0, 2], [1, -1], [4, -1], [3, -1]], dtype=np.int32)
    mask = np.ones(5, dtype=np.bool_)
    labels = np.empty(5, dtype=np.int32)
    stack = np.empty(5, dtype=np.int32)
    n = stage1.label_components(mask, nbr, labels, stack)
    assert n == 2
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[0] != labels[3]


def test_label_components_ignores_masked_out_cells():
    nbr = np.array([[1, -1], [0, 2], [1, -1]], dtype=np.int32)
    mask = np.array([True, False, True])  # cell 1 removed -> 0 and 2 disconnected
    labels = np.empty(3, dtype=np.int32)
    stack = np.empty(3, dtype=np.int32)
    assert stage1.label_components(mask, nbr, labels, stack) == 2
    assert labels[1] == -1


def test_sea_level_hits_the_target_land_fraction(g):
    """The quantile targets the fraction ABOVE sea level, which is what it can solve for.

    `land_fraction` then comes out slightly higher, because inland basins are reclassified
    as land after the datum is fixed. Chasing the target through that would be a fixed
    point -- moving the datum changes which basins connect to the ocean -- for an overshoot
    bounded by the basin area, so the target is left meaning what the solver can deliver.
    """
    for target in (0.15, 0.29, 0.50):
        p = stage1.CrustParams(target_land_fraction=target, min_island_area_km2=0.0)
        c = stage1.generate_crust(g, p, seed=2)
        above = float(g.area[c.elevation > 0].sum() / g.area.sum())
        assert above == pytest.approx(target, abs=0.01)
        # The whole of the excess is inland basin, nothing else. The size of it is not
        # asserted because it is not bounded by anything meaningful: it grows with how
        # fragmented the water is, so a 50% land world lands 4 points over target while
        # the 29% production target overshoots by well under one.
        basins = float(g.area[c.land_mask & (c.elevation <= 0)].sum() / g.area.sum())
        assert c.land_fraction - above == pytest.approx(basins, abs=1e-6)


def test_elevation_is_referenced_to_sea_level(g):
    c = stage1.generate_crust(g, seed=2)
    assert c.sea_level_m == 0.0
    assert np.all(c.elevation[~c.land_mask] <= 0)
    # Land is no longer the same thing as ground above sea level. An inland basin is land
    # -- it is where a lake goes -- and its floor is below the datum, exactly as the Dead
    # Sea and the Caspian are. What must hold is that sub-sea-level land cannot reach the
    # ocean: if it could, it would BE ocean.
    below = c.land_mask & (c.elevation <= 0)
    touches_ocean = np.zeros(c.land_mask.shape, dtype=bool)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        touches_ocean |= (j >= 0) & (~c.land_mask)[np.maximum(j, 0)]
    assert not (below & touches_ocean).any(), "sub-sea-level land adjoins the ocean"


def test_continental_crust_sits_above_oceanic(g):
    """Isostasy sanity: thicker, lighter crust must float higher."""
    p = stage1.CrustParams()
    c = stage1.generate_crust(g, seed=2)

    # Derived from the params rather than hardcoded, because the isostasy is radius-blind
    # and its thicknesses were cut ~3x when the sphere shrank: absolute 25/10/3000 km/m
    # bars silently selected nothing at all once t_continental fell from 35 km to 12.
    def floats_at(t_km, rho):
        return t_km * (1.0 - rho / p.rho_mantle) * 1000.0

    expect = (floats_at(p.t_continental_km, p.rho_continental)
              - floats_at(p.t_oceanic_km, p.rho_oceanic))
    thick = c.crust_thickness > 0.75 * p.t_continental_km
    thin = c.crust_thickness < 1.5 * p.t_oceanic_km
    assert thick.any() and thin.any(), "thickness bands must actually select cells"
    assert c.elevation[thick].mean() > c.elevation[thin].mean() + 0.5 * expect


def test_island_pruning_removes_small_landmasses(g):
    loose = stage1.generate_crust(g, stage1.CrustParams(min_island_area_km2=0.0), seed=3)
    # As a fraction of the sphere. The old absolute 5e6 km^2 was ~1% of Earth; on a
    # 53,000 km^2 world it exceeds the whole planet, so every landmass was pruned and
    # the test died on an empty array rather than on a wrong answer.
    bar = 0.01 * float(g.area.sum())
    strict_p = stage1.CrustParams(min_island_area_km2=bar)
    strict = stage1.generate_crust(g, strict_p, seed=3)
    assert strict.landmass_areas.size < loose.landmass_areas.size
    assert strict.landmass_areas.min() >= bar
    assert strict.land_fraction < loose.land_fraction


def test_generation_is_reproducible(g):
    a = stage1.generate_crust(g, seed=42)
    b = stage1.generate_crust(g, seed=42)
    c = stage1.generate_crust(g, seed=43)
    assert np.array_equal(a.elevation, b.elevation)
    assert not np.array_equal(a.elevation, c.elevation)


def test_sub_seeds_are_stable_across_processes():
    """The same seed must give the same world after restarting Python.

    Python randomises hash() for str and for any tuple containing one, so deriving
    sub-seeds as `hash(("crust", seed))` produced a DIFFERENT PLANET on every interpreter
    restart. A same-process test cannot see it -- within one run the hash is fixed -- which
    is exactly why this one shells out. It surfaced as a Stage 2 test that passed alone and
    failed in a suite, with a different number each time.
    """
    import subprocess

    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from terrain import noise\n"
        "print(noise.sub_seed('crust', 7), noise.sub_seed('relief', 7), "
        "noise.sub_seed('uplift', 7))"
    ) % str(pathlib.Path(__file__).resolve().parents[1])

    runs = set()
    for hashseed in ("0", "1", "12345"):
        env = dict(**__import__("os").environ, PYTHONHASHSEED=hashseed)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, env=env, check=True)
        runs.add(out.stdout.strip())
    assert len(runs) == 1, f"sub-seeds vary with PYTHONHASHSEED: {runs}"


def test_sub_seeds_differ_by_name_and_seed():
    """Distinct names must not collide, or two stages would share a noise field."""
    from terrain import noise as n
    assert n.sub_seed("crust", 1) != n.sub_seed("relief", 1)
    assert n.sub_seed("crust", 1) != n.sub_seed("crust", 2)
    assert n.sub_seed("crust", 1) == n.sub_seed("crust", 1)


def test_changing_relief_does_not_reshuffle_the_continents(g):
    """Sub-seeds are derived by name, so one knob must not move an unrelated field.

    If every sub-step drew sequentially from one RNG stream, changing the relief octaves
    would reshuffle the continent layout and no A/B comparison would mean anything.
    """
    base = stage1.generate_crust(g, stage1.CrustParams(relief_octaves=7), seed=8)
    tweaked = stage1.generate_crust(g, stage1.CrustParams(relief_octaves=3), seed=8)
    agreement = (base.land_mask == tweaked.land_mask).mean()
    assert agreement > 0.95, f"continents moved when only relief changed ({agreement:.1%})"


def test_landmass_areas_are_sorted_and_sum_to_land(g):
    c = stage1.generate_crust(g, seed=5)
    a = c.landmass_areas
    assert np.all(np.diff(a) <= 0), "landmass areas must be descending"
    assert a.sum() == pytest.approx(float(g.area[c.land_mask].sum()), rel=1e-4)


def test_ocean_is_the_connected_sea_not_everything_below_the_datum(g):
    """A lake is water with no path to the sea, and only connectivity can tell them apart.

    `land = elevation > sea_level` cannot: it hands every closed depression to the ocean,
    however far inland. That was leaving Stage 6 with almost nothing to find, because the
    basins where lakes belong had already been classified as sea before hydrology ran.
    """
    c = stage1.generate_crust(g, seed=5)
    water = ~c.land_mask
    labels = np.empty(g.cell_count, dtype=np.int32)
    stack = np.empty(g.cell_count, dtype=np.int32)
    n_lab = stage1.label_components(np.ascontiguousarray(water),
                                    np.ascontiguousarray(g.neighbours), labels, stack)
    assert n_lab == 1, f"{n_lab} water bodies survive; the ocean must be the only one"

    # And the basins it separated out really are basins: land, below the datum, holding a
    # measurable share of the surface rather than a rounding error.
    basins = c.land_mask & (c.elevation <= 0)
    assert basins.any(), "no inland basins found -- this seed used to produce 40"
    assert 0.001 < g.area[basins].sum() / g.area[c.land_mask].sum() < 0.2


def test_reflood_lets_the_sea_into_a_carved_trough(g):
    """The land mask is not a constant of the pipeline.

    Stage 1 solves the coastline and Stages 2 and 5 then move the surface underneath it.
    Glacial erosion is why it matters: ice is driven by its own surface slope and gouges
    below its outlet, which is what carves a fjord, and the water then has to be let in.
    Measured after a full n=128 run, 20.9% of land sat below the datum with 99.9% of that
    connected to the sea -- median depth 106 m at median latitude 63 degrees.

    Both halves are asserted, because the second is what stops this being a plain
    threshold: a trough joined to the sea floods, and a hole that is not joined to the sea
    stays land and becomes Stage 6's problem.
    """
    nbr = np.ascontiguousarray(g.neighbours)
    labels = np.empty(g.cell_count, dtype=np.int32)
    stack = np.empty(g.cell_count, dtype=np.int32)
    crust = stage1.generate_crust(g, seed=2)
    land = crust.land_mask
    z = crust.elevation.copy()

    # A trough cut from a coastal cell inland, and a closed hole in the interior.
    coast = np.flatnonzero(land & (nbr >= 0).any(axis=1)
                           & np.isin(nbr, np.flatnonzero(~land)).any(axis=1))
    trough = [int(coast[0])]
    for _ in range(4):
        nxt = [int(j) for j in nbr[trough[-1]] if j >= 0 and land[j] and j not in trough]
        if not nxt:
            break
        trough.append(nxt[0])
    z[trough] = -300.0

    # Genuinely interior: every neighbour is land and well above the datum. "Highest land
    # cell" is not the same thing and picked a coastal peak with ocean on two sides, so the
    # hole drained straight out to sea.
    ringed = np.array([(nbr[i] >= 0).all() and bool((crust.elevation[nbr[i]] > 50).all())
                       for i in range(g.cell_count)])
    # And clear of the trough, or the sea reaches it through there.
    ringed[trough] = False
    ringed[nbr[trough]] = False
    interior = int(np.flatnonzero(land & ringed)[0])
    z[interior] = -300.0

    new_land = stage1.reflood(z, nbr, g.area, labels, stack)
    assert not new_land[trough[0]], "a trough joined to the sea must flood"
    assert new_land[interior], "a closed hole must stay land for Stage 6 to fill"
    assert new_land[land & (z > 0)].all(), "ground above the datum is still land"
