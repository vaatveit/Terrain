"""Landscape evolution. The steady-state relation gives exact answers to check against.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import flow, metrics, stage1, stage2  # noqa: E402
from terrain.grid import R_EARTH_KM, build_goldberg  # noqa: E402


def line_graph(n_cells, spacing_km=10.0, cell_area_km2=100.0):
    """A single chain of cells: cell 0 is the outlet, flow runs 0 <- 1 <- 2 <- ..."""
    nbr = np.full((n_cells, 2), -1, dtype=np.int32)
    nbr[:-1, 0] = np.arange(1, n_cells)
    nbr[1:, 1] = np.arange(n_cells - 1)
    arc = np.full((n_cells, 2), spacing_km, dtype=np.float32)
    edge = np.full((n_cells, 2), spacing_km, dtype=np.float32)
    area = np.full(n_cells, cell_area_km2, dtype=np.float32)
    return nbr, arc, edge, area


# --------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1.0, 1.5, 2.0])
def test_implicit_solver_reaches_the_analytic_steady_state(n):
    """At steady state U = K A^m S^n, so slope is exactly (U/K)^(1/n) A^(-m/n).

    Checked on a single channel where drainage area is known in closed form. The size of the
    slope matters as well as its trend with area: `theta` is unmoved by a constant factor, so
    the concavity tests cannot see a wrong one. K is set so every `n` has the same answer.
    """
    n_cells = 200
    spacing_km, cell_area = 10.0, 100.0
    nbr, arc, edge, area = line_graph(n_cells, spacing_km, cell_area)
    is_ocean = np.zeros(n_cells, bool)
    is_ocean[0] = True

    K, m = 1e-5 * (200.0 / 1e6 / 1e-5) ** (1.0 - n), 0.5 * n
    u_m_per_myr = np.where(is_ocean, 0.0, 200.0).astype(np.float32)
    z0 = np.zeros(n_cells, dtype=np.float32)

    class G:  # minimal stand-in for a Grid
        ease = None
        cell_count = n_cells
        neighbours, arc_dist, edge_len = nbr, arc, edge
    G.area = area

    p = stage2.LemParams(K=K, m=m, n=n, D=0.0, G=0.0, dt_myr=1.0)
    res = stage2.evolve(G, z0, u_m_per_myr, is_ocean, p, n_steps=4000)

    fr = flow.route(res.elevation, nbr, arc, area, is_ocean)
    interior = slice(20, 180)
    predicted = (200.0 / 1e6 / K) ** (1.0 / n) * (fr.acc[interior] * 1e6) ** (-m / n)
    measured = fr.slope[interior]
    assert np.allclose(measured, predicted, rtol=0.02), (
        f"steady-state slope off: {measured[:3]} vs {predicted[:3]}")


@pytest.mark.parametrize("m,n", [(0.3, 1.0), (0.45, 1.0), (0.6, 1.0)])
def test_recovered_concavity_equals_m_over_n(m, n):
    """theta = m/n is the model's defining prediction. Recover it from the output.

    This is the end-to-end check: it only passes if the implicit solver, the flow routing,
    the spherical cell areas and the metrics all agree. Uplift must be UNIFORM -- see
    stage2.uplift_field for why a spatially varying U inflates the measured theta.

    PINNED TO EARTH RADIUS on purpose. theta = m/n is a property of the SOLVER, not of the
    world, and recovering it needs three or four decades of drainage area. The 100 m world
    at n=96 is 792 km^2 in total, so its largest basin is ~2000 cells and the regression
    has barely two decades to work with -- it reads 0.30 for a true 0.45 and would be
    measuring the fixture rather than the code. Tests of this world's CONFIGURATION use
    the default radius; tests of solver correctness use whatever has the dynamic range.
    """
    g = build_goldberg(96, radius_km=R_EARTH_KM)
    crust = stage1.generate_crust(g, seed=1)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)

    # Scale K with m so every case gets a comparable time to steady state. Incision
    # celerity is K*A^m, so at a typical A of 1e10 m^2, plain K=1e-6 makes m=0.3 converge
    # about 22x slower than m=0.45 -- it reads as a wrong exponent when it is really an
    # under-converged one.
    K = 1e-6 * (1e10) ** (0.45 - m)
    p = stage2.LemParams(K=K, m=m, n=n, D=0.05, dt_myr=0.5)
    res = stage2.evolve(g, crust.elevation, uplift, is_ocean, p, n_steps=350)

    fr = flow.route(res.elevation, g.neighbours, g.arc_dist, g.area, is_ocean)
    ch = metrics.channel_mask(fr.acc, float(np.median(g.area) * 6))
    reg, _, _ = metrics.slope_area(fr, ch)
    assert -reg.exponent == pytest.approx(m / n, abs=0.06)
    assert reg.r2 > 0.9


def test_erosion_moves_concavity_from_noise_toward_real_terrain():
    """The whole point of Stage 2: noise-only terrain has almost no concavity.

    Earth radius, for the dynamic-range reason in test_recovered_concavity_equals_m_over_n.
    """
    g = build_goldberg(96, radius_km=R_EARTH_KM)
    crust = stage1.generate_crust(g, seed=1)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)
    thr = float(np.median(g.area) * 6)

    before = metrics.report(crust.elevation, g.neighbours, g.arc_dist, g.area,
                            is_sink=is_ocean, channel_threshold_km2=thr)
    res = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                        stage2.LemParams(dt_myr=0.5), n_steps=300)
    after = metrics.report(res.elevation, g.neighbours, g.arc_dist, g.area,
                           is_sink=is_ocean, channel_threshold_km2=thr)

    assert before["concavity_theta"] < 0.25, "noise baseline should be nearly flat"
    assert 0.35 < after["concavity_theta"] < 0.65, "erosion should produce real concavity"
    assert after["concavity_theta"] > before["concavity_theta"] + 0.2


def test_solver_is_stable_at_large_timesteps():
    """Braun-Willett is unconditionally stable; a 10x timestep must not blow up.

    An explicit scheme would diverge here, which is the entire reason for the implicit one.
    Earth radius: this is a claim about the solver, not about this world.
    """
    g = build_goldberg(64, radius_km=R_EARTH_KM)
    crust = stage1.generate_crust(g, seed=4)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)

    coarse = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                           stage2.LemParams(dt_myr=5.0), n_steps=40)
    fine = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                         stage2.LemParams(dt_myr=0.5), n_steps=400)
    assert np.isfinite(coarse.elevation).all()
    land = crust.land_mask
    # Same total time, so the steady states should broadly agree.
    assert coarse.elevation[land].max() == pytest.approx(
        fine.elevation[land].max(), rel=0.25)


def test_uplift_and_erosion_balance_at_steady_state():
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=6)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)

    res = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                        stage2.LemParams(dt_myr=0.5), n_steps=500)
    final_rate = res.history[-1][1]
    assert final_rate < 0.05 * 300.0, f"not converged: {final_rate:.1f} m/Myr vs U=300"


def test_ocean_bathymetry_is_preserved():
    g = build_goldberg(48)
    crust = stage1.generate_crust(g, seed=7)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)
    z0 = crust.elevation.copy()

    res = stage2.evolve(g, z0, uplift, is_ocean, stage2.LemParams(), n_steps=20)
    assert np.array_equal(res.elevation[is_ocean], z0[is_ocean])


def test_land_grades_to_sea_level_not_to_the_sea_floor():
    """Rivers must stop at sea level. Grading to the abyssal plain drowns the continents.

    The ocean floor sits ~4 km below sea level. If ocean cells present that depth to the
    land draining into them, coastal rivers keep incising past zero and cratons erode away
    entirely -- measured land minimum -1371 m, with only orogen belts left above water.
    """
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=11)
    is_ocean = ~crust.land_mask
    land = crust.land_mask
    # Low uplift, long run: the case where over-incision shows up most clearly.
    uplift = np.where(land, 30.0, 0.0).astype(np.float32)

    res = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                        stage2.LemParams(dt_myr=1.0), n_steps=200)

    drowned = (res.elevation[land] < 0).mean()
    assert drowned < 0.10, f"{drowned:.1%} of land eroded below sea level"
    assert res.elevation[land].min() > -100.0


def test_no_cell_incises_below_its_receiver():
    """Cutting below the receiver would invert the flow direction and corrupt the network."""
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=2)
    is_ocean = ~crust.land_mask
    uplift = stage2.uplift_field(g, crust.land_mask, seed=2)

    res = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                        stage2.LemParams(dt_myr=2.0), n_steps=60)
    fr = flow.route(res.elevation, g.neighbours, g.arc_dist, g.area, is_ocean)
    moving = fr.rec != np.arange(g.cell_count)
    drop = res.elevation[moving] - res.elevation[fr.rec[moving]]
    assert np.all(drop >= -1e-3), f"minimum drop to receiver was {drop.min():.4f} m"


# --------------------------------------------------------------------------------------
# Diffusion
# --------------------------------------------------------------------------------------


def test_diffusion_conserves_mass_and_smooths():
    g = build_goldberg(48)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(g.cell_count) * 100.0
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    no_lake = np.zeros(g.cell_count, dtype=np.bool_)
    dz = np.empty(g.cell_count)

    # Diffusion is explicit and therefore CONDITIONALLY stable, unlike the implicit stream
    # power solve: it needs D*dt*sum(e/L) < A/2. Pick D*dt an order of magnitude inside that.
    d_dt = 0.05 * float(g.area.min()) * 1e6 / 6.0

    before_var = z.var()
    total_before = float((z * g.area).sum())
    for _ in range(20):
        stage2.hillslope_diffusion(z, g.neighbours, g.edge_len, g.arc_dist, g.area,
                                   d_dt, 1.0, not_fixed, no_lake, dz)
        z = z + dz

    assert np.isfinite(z).all()
    assert z.var() < before_var, "diffusion must reduce roughness"
    assert float((z * g.area).sum()) == pytest.approx(total_before, rel=1e-6), \
        "the finite-volume Laplacian must conserve mass on a closed sphere"


# --------------------------------------------------------------------------------------
# Mass wasting
# --------------------------------------------------------------------------------------


def test_mass_wasting_conserves_mass_and_caps_the_slope():
    """The two properties that make it a physical operator rather than a smoother."""
    g = build_goldberg(48)
    rng = np.random.default_rng(0)
    # Spacing is 100 m, so a repose of 33 degrees allows 65 m between neighbours. Start far
    # above that so the operator has real work to do.
    z = rng.standard_normal(g.cell_count) * 500.0
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    no_lake = np.zeros(g.cell_count, dtype=np.bool_)
    dz = np.empty(g.cell_count)
    sc = float(np.tan(np.radians(33.0)))

    def worst_slope(zz):
        ok = g.neighbours >= 0
        drop = np.abs(zz[:, None] - zz[np.where(ok, g.neighbours, 0)])
        return float((drop[ok] / (g.arc_dist[ok] * 1e3)).max())

    total_before = float((z * g.area).sum())
    start = worst_slope(z)
    assert start > sc, "fixture is not steep enough to test anything"

    for _ in range(400):
        stage2.mass_wasting(z, g.neighbours, g.arc_dist, g.area, sc, 0.25,
                            not_fixed, no_lake, dz)
        z = z + dz

    assert np.isfinite(z).all()
    assert float((z * g.area).sum()) == pytest.approx(total_before, rel=1e-6), (
        "mass wasting moves material, it does not create or destroy it")
    # Relaxation approaches the threshold rather than enforcing it, so allow a little slack.
    assert worst_slope(z) < 1.05 * sc, (
        f"slopes still past repose: {worst_slope(z):.3f} against {sc:.3f}")


def test_mass_wasting_leaves_gentle_ground_alone():
    """It must be a threshold operator, not a second diffusion term."""
    g = build_goldberg(48)
    rng = np.random.default_rng(1)
    # 1 m of scatter over 100 m cells is a slope of ~0.01, far below tan(33) = 0.649.
    z = rng.standard_normal(g.cell_count) * 1.0
    dz = np.empty(g.cell_count)
    stage2.mass_wasting(z, g.neighbours, g.arc_dist, g.area,
                        float(np.tan(np.radians(33.0))), 0.25,
                        np.zeros(g.cell_count, dtype=np.bool_),
                        np.zeros(g.cell_count, dtype=np.bool_), dz)
    assert np.all(dz == 0.0), "gentle ground must be untouched"


def test_mass_wasting_treats_lakes_as_no_flux():
    """Same boundary as diffusion, and for the same reason: filling basins belongs to G."""
    g = build_goldberg(48)
    rng = np.random.default_rng(2)
    z = rng.standard_normal(g.cell_count) * 500.0
    in_lake = np.zeros(g.cell_count, dtype=np.bool_)
    in_lake[: g.cell_count // 4] = True
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    dz = np.empty(g.cell_count)

    total_before = float((z[~in_lake] * g.area[~in_lake]).sum())
    for _ in range(50):
        stage2.mass_wasting(z, g.neighbours, g.arc_dist, g.area,
                            float(np.tan(np.radians(33.0))), 0.25, not_fixed, in_lake, dz)
        assert np.all(dz[in_lake] == 0.0), "a lake cell was moved"
        z = z + dz
    # The exclusion is symmetric -- an edge is skipped if EITHER end is a lake -- so mass is
    # still conserved exactly over the cells that remain.
    assert float((z[~in_lake] * g.area[~in_lake]).sum()) == pytest.approx(
        total_before, rel=1e-6)


def test_mass_wasting_never_inverts_the_slope_it_relaxes():
    """A pass that overshoots would turn a cliff into a pit and oscillate forever.

    This is what bounds `wasting_relax`: a cell can shed across all six edges at once, so a
    relaxation near 1 removes far more than the excess.
    """
    g = build_goldberg(48)
    rng = np.random.default_rng(3)
    z0 = rng.standard_normal(g.cell_count) * 500.0
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    no_lake = np.zeros(g.cell_count, dtype=np.bool_)
    dz = np.empty(g.cell_count)

    z = z0.copy()
    order_before = None
    for _ in range(200):
        stage2.mass_wasting(z, g.neighbours, g.arc_dist, g.area,
                            float(np.tan(np.radians(33.0))),
                            stage2.LemParams().wasting_relax, not_fixed, no_lake, dz)
        z = z + dz
        spread = z.max() - z.min()
        if order_before is not None:
            assert spread <= order_before + 1e-6, "relaxation increased the relief"
        order_before = spread


def test_diffusion_blows_up_past_the_stability_limit():
    """Guard the limit explicitly, so the constraint is documented by a failing case."""
    g = build_goldberg(48)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(g.cell_count) * 100.0
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    no_lake = np.zeros(g.cell_count, dtype=np.bool_)
    dz = np.empty(g.cell_count)

    d_dt = 20.0 * float(g.area.min()) * 1e6 / 6.0  # far past the limit
    for _ in range(20):
        stage2.hillslope_diffusion(z, g.neighbours, g.edge_len, g.arc_dist, g.area,
                                   d_dt, 1.0, not_fixed, no_lake, dz)
        z = z + dz
    assert z.var() > 1e6 * 100.0**2, "expected divergence past the explicit stability limit"


def test_diffusion_does_real_work_at_100_m_cells_but_must_be_sub_cycled():
    """The whole reason for the 100 m grid, and the cost that comes with it.

    At 9.77 km cells the hillslope term moved at most 0.014 m per step against 4 km of
    relief: the convex-hilltop-to-concave-valley transition it models happens over tens to
    hundreds of metres, two orders of magnitude below the grid, so `D` was a numerical
    smoother rather than soil creep.

    The catch is that the explicit stability limit is A_i / (2 D sum_j(e_ij/L_ij)), and
    sum_j(e_ij/L_ij) is dimensionless, so the limit tracks CELL AREA and falls as the
    square of cell size -- from 239 Myr at 9.77 km to 25 kyr at 100 m, while the fluvial
    timestep stayed at 0.5 Myr. Both halves are asserted here: the raw call at a fluvial
    dt diverges, and the sub-cycled path is both stable and no longer negligible.

    Measured DIRECTLY, as one 0.5 Myr interval applied to evolved terrain. Comparing two
    full runs would conflate this with drainage reorganisation -- see the chaos test below.
    """
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=3)
    is_ocean = ~crust.land_mask
    fixed = np.ascontiguousarray(is_ocean)
    uplift = np.where(crust.land_mask, 100.0, 0.0).astype(np.float32)
    res = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                        stage2.LemParams(D=0.0), n_steps=100)

    land = crust.land_mask
    z = res.elevation.astype(np.float64)
    # Ocean back to base level, as `evolve` holds it during the run. `res.elevation` has
    # the true bathymetry restored, so a coastal cell would otherwise face a 2 km drop
    # across 100 m and diffuse against that rather than against its own hillslope.
    z[is_ocean] = 0.0
    relief = float(z[land].max() - z[land].min())
    dz = np.empty(g.cell_count)
    no_lake = np.zeros(g.cell_count, dtype=np.bool_)

    n_sub = stage2.diffusion_substeps(g.neighbours, g.edge_len, g.arc_dist, g.area,
                                      0.05, 0.5e6)
    assert n_sub > 1, "if diffusion no longer needs sub-cycling, the grid scale changed"

    # Stability is checked by the DISCRETE MAXIMUM PRINCIPLE, not by an arbitrary
    # threshold: pure diffusion averages a cell toward its neighbours, so a stable scheme
    # can never carry a cell outside the range the field already occupied. Violating that
    # is exactly what "unstable" means here.
    lo, hi = float(z.min()), float(z.max())

    stage2.hillslope_diffusion(z, g.neighbours, g.edge_len, g.arc_dist, g.area,
                               0.02, 0.5e6, fixed, no_lake, dz)
    raw = z + dz
    assert raw.min() < lo - 1.0 or raw.max() > hi + 1.0, (
        "a fluvial dt in one explicit step should violate the maximum principle")

    zs = z.copy()
    for _ in range(n_sub):
        stage2.hillslope_diffusion(zs, g.neighbours, g.edge_len, g.arc_dist, g.area,
                                   0.02, 0.5e6 / n_sub, fixed, no_lake, dz)
        zs += dz
    assert zs.min() >= lo - 1e-6 and zs.max() <= hi + 1e-6, (
        "sub-cycled diffusion must respect the maximum principle")

    moved = np.abs(zs - z)[land]
    assert moved.max() > 1e-3 * relief, (
        f"diffusion moved only {moved.max():.4f} m against {relief:.0f} m of relief; at "
        f"100 m cells it should no longer be negligible")


def test_a_tiny_nudge_permanently_reorganises_some_divides():
    """A one-off 1 cm nudge leaves a PERMANENT mark on a small fraction of the world.

    Measured: 99.2% of land ends up bit-identical, but 0.8% of cells differ by up to 433 m,
    and that difference is fixed from step 100 onward rather than decaying. Where the
    implicit solve contracts a perturbation smoothly, it dies; where it tips a receiver
    choice at a drainage divide, the affected sub-basin re-routes and never comes back.

    An earlier version of this suite asserted the opposite -- that transients decay to
    bit-identical output -- and passed, because the sub-seed bug meant every process
    generated a different world and that one happened to be smoothly contracting. The
    lesson generalises: reproducibility here means identical inputs give identical outputs
    (see the test below), NOT that near-identical inputs give near-identical worlds.
    """
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=3)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 300.0, 0.0).astype(np.float32)
    # Without deposition, which carries every nudge on to all the ground downstream of it.
    p = stage2.LemParams(D=0.0, G=0.0, K=1.2e-6)
    land = crust.land_mask

    rng = np.random.default_rng(0)
    nudged_z = crust.elevation.copy()
    nudged_z[land] += (rng.standard_normal(int(land.sum())) * 0.01).astype(np.float32)

    changed = {}
    for steps in (400, 500):
        base = stage2.evolve(g, crust.elevation, uplift, is_ocean, p, n_steps=steps)
        nudged = stage2.evolve(g, nudged_z, uplift, is_ocean, p, n_steps=steps)
        delta = np.abs(base.elevation[land] - nudged.elevation[land])
        changed[steps] = (float((delta > 0).mean()), float(delta.max()))

    # 0.30 rather than the old 0.05, and the jump is a real result rather than a slipped
    # tolerance. Until inland basins were separated from the ocean, 40 closed depressions
    # scattered across the continents were classified as sea and therefore PINNED at base
    # level -- fixed-elevation anchors punched into the land. Removing them, on this same
    # crust: max flow path 1.84 -> 2.56 km, mean top-1% drainage area 0.503 -> 0.675 km^2,
    # and this figure 0.26% -> 17.85%. A longer, more integrated network has more divide to
    # flip, so the old stability was an artifact of the anchors and not a property of the
    # solver. What the test is actually for -- flips happen, and they stay -- is below.
    #
    # 17.85% -> 28.4% when lakes began presenting their water surface, not their bed, as base
    # level for the rivers entering them (22.5% just before that change).
    frac, worst = changed[500]
    assert frac < 0.30, f"{frac:.1%} of land moved; expected divide flips, not a reset"
    assert worst > 1.0, "expected at least one divide to flip and stay flipped"
    # Settled, not still decaying: the same cells differ by the same amount at 400 and 500.
    # The window was 200/300 until the basin change; the longer network takes longer to come
    # to rest, and 200 now lands inside the transient (18.18% / 911 m against 17.85% / 842).
    # It moved again, from 300/400, with the lake base level: at 300 the nudged run is still
    # 1.5 cm from rest. From 400 the result is identical at 500, 600, 800, 1000 and 1400.
    assert changed[500] == pytest.approx(changed[400], rel=1e-6)


def test_diffusion_reorganises_divides_far_beyond_where_it_acts():
    """Divide flips amplify diffusion far past its pointwise effect.

    At 9.77 km cells this test made a sharper claim: diffusion moved 0.014 m at the median
    yet 720 m at the maximum, a 50,000x gap, because a term far too small to matter
    pointwise still biased every step in the same direction until it tipped a receiver
    choice at a divide and re-routed a whole sub-basin.

    At 100 m cells the premise is gone -- diffusion is now a first-class term and the
    median cell moves properly, which is the point of the grid. What survives is the
    AMPLIFICATION: the worst cell still moves orders of magnitude more than the typical
    one, because divide reorganisation is a discrete event, not a scaled-up nudge.
    """
    g = build_goldberg(64)
    crust = stage1.generate_crust(g, seed=3)
    is_ocean = ~crust.land_mask
    uplift = np.where(crust.land_mask, 100.0, 0.0).astype(np.float32)
    land = crust.land_mask

    without = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                            stage2.LemParams(D=0.0), n_steps=100)
    with_d = stage2.evolve(g, crust.elevation, uplift, is_ocean,
                           stage2.LemParams(D=0.02), n_steps=100)

    delta = np.abs(with_d.elevation[land] - without.elevation[land])
    relief = float(without.elevation[land].max() - without.elevation[land].min())
    assert np.median(delta) > 1e-3 * relief, (
        "at 100 m cells diffusion should move the typical cell, not just the divides")
    # Measured 5.5x here, against ~50,000x at 9.77 km cells. The gap collapsed because
    # diffusion now acts everywhere rather than only where it happens to tip a divide,
    # so the tail no longer stands out the way it did. The tail is still there.
    assert delta.max() > 3.0 * np.median(delta), (
        "expected divide reorganisation to stand out above the pointwise effect")
    assert delta.max() < relief, "but not to rewrite the whole landscape"


def test_same_seed_reproduces_bit_for_bit():
    """The flip side of the chaos above: identical inputs must give identical output."""
    g = build_goldberg(48)
    crust = stage1.generate_crust(g, seed=9)
    is_ocean = ~crust.land_mask
    uplift = stage2.uplift_field(g, crust.land_mask, seed=9)
    p = stage2.LemParams(dt_myr=1.0)

    a = stage2.evolve(g, crust.elevation, uplift, is_ocean, p, n_steps=60)
    b = stage2.evolve(g, crust.elevation, uplift, is_ocean, p, n_steps=60)
    assert np.array_equal(a.elevation, b.elevation)


# --------------------------------------------------------------------------------------
# Closed basins: what the erosion loop is allowed to do to them
# --------------------------------------------------------------------------------------


def _depression_area(g, z, is_ocean):
    """Fraction of land the depression fill has to raise."""
    from terrain import hydrology
    zf = np.ascontiguousarray(z, dtype=np.float32)
    fr = flow.route(zf, np.ascontiguousarray(g.neighbours),
                    np.ascontiguousarray(g.arc_dist),
                    np.ascontiguousarray(g.area.astype(np.float32)), is_ocean,
                    metrics=False)
    closed = fr.filled > zf + np.float32(1e-3)
    a = g.area.astype(np.float64)
    return float(a[closed].sum() / a[~is_ocean].sum())


def test_closed_basins_survive_erosion():
    """The reason lakes existed only as a unit-test fixture.

    Two terms erase a closed depression, and each one alone is enough, so exempting either
    on its own looks like it barely helps. The stream-power update snaps any cell below its
    receiver straight up to it -- one step, not a slow infill -- and hillslope diffusion
    pulls the rim down into the hole. Measured on the Stage 1 crust at n=128, closed
    depressions are 19.6% of land before erosion and after 200 steps: 0.002% with both
    terms, 0.854% exempting diffusion only, 0.002% exempting the clamp only, 3.240%
    exempting both. Stage 6 was finding two lakes on a whole world.

    The comparison run here disables the exemption by passing an all-false mask through the
    same kernels, so nothing but the exemption differs.
    """
    g = build_goldberg(64)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    is_ocean = ~crust.land_mask
    p = stage2.LemParams(G=0.0, K=1.2e-6)          # deposition fills basins on purpose

    kept = stage2.evolve(g, crust.elevation, crust.uplift, is_ocean, p, n_steps=120)
    with_exemption = _depression_area(g, kept.elevation, is_ocean)

    real_diffuse, real_solve = stage2.diffuse, stage2.solve_stream_power
    try:
        stage2.diffuse = (
            lambda z, nb, e, a, ar, D, dt, ns, fx, il, tmp:
            real_diffuse(z, nb, e, a, ar, D, dt, ns, fx, np.zeros_like(il), tmp))
        stage2.solve_stream_power = (
            lambda z, o, r, s, ac, u, dt, K, m, n, k, fx, il, fl, ni, out:
            real_solve(z, o, r, s, ac, u, dt, K, m, n, k, fx, np.zeros_like(il), fl, ni,
                                                  out))
        erased = stage2.evolve(g, crust.elevation, crust.uplift, is_ocean, p, n_steps=120)
    finally:
        stage2.diffuse, stage2.solve_stream_power = real_diffuse, real_solve
    without = _depression_area(g, erased.elevation, is_ocean)

    assert with_exemption > 10.0 * max(without, 1e-6), (
        f"closed basins are {with_exemption:.4%} of land with the exemption and "
        f"{without:.4%} without -- the exemption is not doing anything")
    assert with_exemption > 0.002, (
        f"only {with_exemption:.4%} of land holds a closed basin; Earth's lake cover is ~1%")


def test_a_river_entering_a_lake_grades_to_the_water_not_the_bed():
    """A lake's base level is its surface.

    Four cells in a chain: sea, a 50 m sill, a lake bed at 10 m under water standing at the
    sill, and a 60 m cell draining into the lake. Graded to the bed, the inflow cell drops to
    22.5 m in one step -- below the water -- and joins the lake on the next, so lakes creep
    up their tributaries. Graded to the surface it stays above 50 m.
    """
    z = np.array([0.0, 50.0, 10.0, 60.0])
    filled = np.array([0.0, 50.0, 50.0001, 60.0], dtype=np.float32)
    order = np.arange(4, dtype=np.int32)
    rec = np.array([0, 0, 1, 2], dtype=np.int32)
    step = np.full(4, 0.1, dtype=np.float32)
    acc = np.ones(4, dtype=np.float32)
    is_fixed = np.array([True, False, False, False])
    in_lake = np.array([False, False, True, False])
    out = np.empty(4)
    stage2.solve_stream_power(z, order, rec, step, acc, np.zeros(4), 5.0e5, 1.2e-6, 0.45,
                              1.0, np.ones(4), is_fixed, in_lake, filled, 8, out)
    assert out[2] == 10.0, "the lake bed itself is not incised"
    assert 50.0 < out[3] < 60.0, (
        f"inflow cell went to {out[3]:.1f} m against a lake surface at 50 m")


def test_diffusion_conserves_mass_around_a_lake():
    """The lake mask is a no-flux boundary, not a sink.

    An edge is skipped whenever EITHER end is in a lake, and that test is symmetric, so the
    cells outside still conserve mass exactly among themselves. Getting this wrong -- zeroing
    dz inside the lake but letting the rim keep its flux -- leaks mass across the boundary
    and would quietly drain or inflate the world.
    """
    g = build_goldberg(48)
    rng = np.random.default_rng(4)
    z = rng.standard_normal(g.cell_count) * 100.0
    not_fixed = np.zeros(g.cell_count, dtype=np.bool_)
    in_lake = np.zeros(g.cell_count, dtype=np.bool_)
    in_lake[rng.choice(g.cell_count, g.cell_count // 10, replace=False)] = True
    dz = np.empty(g.cell_count)

    outside = ~in_lake
    before = float((z[outside] * g.area[outside]).sum())
    d_dt = 0.05 * float(g.area.min()) * 1e6 / 6.0
    for _ in range(20):
        stage2.hillslope_diffusion(z, g.neighbours, g.edge_len, g.arc_dist, g.area,
                                   d_dt, 1.0, not_fixed, in_lake, dz)
        z = z + dz
    assert (dz[in_lake] == 0.0).all(), "lake cells must not diffuse"
    assert float((z[outside] * g.area[outside]).sum()) == pytest.approx(before, rel=1e-6)


def test_subsidence_is_bounded_by_a_total_not_run_as_a_rate():
    """Erosion balances uplift; nothing balances subsidence once the clamp is gone.

    Deposition is off, so a graben subsiding at a constant rate just keeps going: 16.9
    m/Myr over a 300 Myr run is 5,063 m, and Stage 6 reported a lake 5,265 m deep on a
    world whose highest peak was 361 m. Rift subsidence is finite in nature -- McKenzie
    stretching gives a basin a total, not a perpetual rate -- so the bound is a total.
    """
    g = build_goldberg(48)
    crust = stage1.generate_crust(g, seed=5)
    is_ocean = ~crust.land_mask
    # One patch of pure subsidence, nothing else, so the only thing moving z is the rift.
    uplift = np.zeros(g.cell_count, dtype=np.float32)
    sinking = crust.land_mask & (g.lat > 0)
    uplift[sinking] = -50.0
    # repose_deg=0 alongside K and D: this isolates the subsidence bound, and mass wasting is
    # a third thing that moves z. It is not idle here either -- a 200 m fault scarp across
    # 100 m cells is 63 degrees, which is past failure, so leaving it on correctly relaxes the
    # rim and carries the deepest cell to 239 m. That is the operator working, not the bound
    # leaking, but it is not what this test is about.
    p = stage2.LemParams(K=0.0, D=0.0, repose_deg=0.0, max_subsidence_m=200.0)

    z = stage2.evolve(g, crust.elevation, uplift, is_ocean, p, n_steps=100).elevation
    drop = (crust.elevation - z)[sinking]
    # 50 m/Myr x 100 steps x 0.5 Myr = 2,500 m if unbounded.
    assert drop.max() == pytest.approx(200.0, abs=1.0), (
        f"deepest subsidence {drop.max():.0f} m against a 200 m budget")


@pytest.mark.parametrize("n_sub", [1, 2, 7])
def test_the_diffusion_kernel_matches_the_python_loop(n_sub):
    g = build_goldberg(32)
    rng = np.random.default_rng(11)
    z = 500.0 * rng.random(g.cell_count)
    fixed = rng.random(g.cell_count) < 0.20
    lake = rng.random(g.cell_count) < 0.05
    args = (np.ascontiguousarray(g.neighbours), np.ascontiguousarray(g.edge_len),
            np.ascontiguousarray(g.arc_dist), np.ascontiguousarray(g.area), 0.02)
    want, dz = z.copy(), np.empty_like(z)
    for _ in range(n_sub):
        stage2.hillslope_diffusion(want, *args, 1e4, fixed, lake, dz)
        want += dz
    got = z.copy()
    stage2.diffuse(got, *args, 1e4, n_sub, fixed, lake, np.empty_like(z))
    assert not np.array_equal(want, z)
    assert np.array_equal(got, want)


def test_step_statistics_ignore_fixed_cells():
    before = np.array([0.0, 10.0, 20.0, 5.0])
    after = np.array([900.0, 13.0, 19.0, 5.0])
    fixed = np.array([True, False, False, False])
    mean, low, high = stage2.step_stats(after, before, fixed)
    assert (mean, low, high) == (pytest.approx(4.0 / 3.0), 5.0, 19.0)


# --------------------------------------------------------------------------------------
# Deposition
# --------------------------------------------------------------------------------------


def _rough_drainage():
    """Routed noise on a small sphere, with lakes standing in its hollows."""
    g = build_goldberg(24)
    rng = np.random.default_rng(3)
    z = rng.uniform(0.0, 100.0, g.cell_count).astype(np.float32)
    fixed = g.xyz[:, 2] < -0.3
    z[fixed] = 0.0
    fr = flow.route(z, g.neighbours, g.arc_dist, g.area, fixed, metrics=False)
    z = z.astype(np.float64)
    in_lake = (fr.filled.astype(np.float64) > z + stage2.LAKE_TOL_M) & ~fixed
    erosion = np.where(fixed | in_lake, 0.0, rng.uniform(0.0, 5.0, g.cell_count))
    return g, z, fr, fixed, in_lake, erosion


def test_sediment_is_conserved():
    g, z, fr, fixed, in_lake, erosion = _rough_drainage()
    area = np.ascontiguousarray(g.area)
    assert in_lake.any() and fixed.any()
    for G in (0.0, 1.0):
        dep = np.empty(g.cell_count)
        to_sea = stage2.deposit_sediment(fr.order, fr.rec, erosion, area, fr.acc, z,
                                         fr.filled, in_lake, fixed, G, dep)
        eroded = (erosion * area * 1e6).sum()
        assert to_sea + (dep * area * 1e6).sum() == pytest.approx(eroded, rel=1e-9)
        assert to_sea > 0 and (dep >= 0).all() and (dep[fixed] == 0).all()
        assert (z + dep <= fr.filled + 1e-6)[in_lake].all()
        assert dep[in_lake].sum() > 0            # lakes trap sediment whatever G is
        river = ~in_lake & ~fixed
        assert (dep[river] > 0).any() == (G > 0)


def _chain_slopes(G):
    """Slope along a 60-cell river at steady state under uniform uplift, and its relief."""
    n_cells = 60
    nbr, arc, edge, area = line_graph(n_cells, 10.0, 100.0)
    is_ocean = np.zeros(n_cells, bool)
    is_ocean[0] = True

    class Chain:
        ease = None
        cell_count = n_cells
        neighbours, arc_dist, edge_len = nbr, arc, edge
    Chain.area = area
    p = stage2.LemParams(K=1e-5, m=0.5, D=0.0, G=G, dt_myr=0.5, repose_deg=0.0)
    u = np.where(is_ocean, 0.0, 200.0).astype(np.float32)
    res = stage2.evolve(Chain, np.zeros(n_cells, np.float32), u, is_ocean, p, n_steps=3000)
    return flow.route(res.elevation, nbr, arc, area, is_ocean).slope[1:], res


@pytest.mark.parametrize("G", [0.5, 1.0, 2.0])
def test_steady_slope_rises_by_one_plus_G(G):
    """With n = 1, a river that redeposits G times the local uplift has to cut 1 + G times
    as fast to stand still, and so stands that much steeper."""
    (s0, _), (s, res) = _chain_slopes(0.0), _chain_slopes(G)
    assert s / s0 == pytest.approx(np.full(s.size, 1.0 + G), rel=0.02)
    assert abs(res.history[-1][1]) < 0.5         # and it is standing still, not sawing


def test_without_deposition_the_operator_never_runs(monkeypatch):
    def never(*args):
        raise AssertionError("G = 0 must be the old solver exactly")
    monkeypatch.setattr(stage2, "deposit_sediment", never)
    _, res = _chain_slopes(0.0)
    assert (res.sediment_m == 0).all()


def test_a_lake_below_an_eroding_slope_fills_toward_its_spill():
    g = build_goldberg(32)
    r_km = np.arccos(np.clip(g.xyz[:, 2], -1, 1)) * g.radius_km
    z0 = (400.0 - 100.0 * r_km / r_km.max()).astype(np.float32)
    z0[r_km < 0.25 * r_km.max()] = 250.0          # a basin with a 375 m rim
    is_ocean = r_km > 0.8 * r_km.max()
    z0[is_ocean] = 0.0
    floor = r_km < 0.2 * r_km.max()
    u = np.where(is_ocean, 0.0, 20.0).astype(np.float32)

    def run(G):
        return stage2.evolve(g, z0, u, is_ocean, stage2.LemParams(G=G, K=1.2e-6), n_steps=10)
    plain, filled = run(0.0), run(1.0)
    assert filled.elevation[floor].mean() > plain.elevation[floor].mean() + 1.0
    assert filled.sediment_m[floor].mean() > 1.0
    assert (filled.sediment_m >= 0).all() and (filled.sediment_m[is_ocean] == 0).all()
    again = stage2.evolve(g, filled.elevation, u, is_ocean, stage2.LemParams(G=1.0, K=1.2e-6),
                          n_steps=1, sediment_m=filled.sediment_m)
    assert again.sediment_m[floor].mean() > 0.5 * filled.sediment_m[floor].mean()


def test_a_closed_basin_fills_with_sediment_over_time():
    """A still floor inside a rising rim, so it can only rise by what is laid on it. The
    lake's bed never goes above the water that stood over it when the step began."""
    g = build_goldberg(32)
    r_km = np.arccos(np.clip(g.xyz[:, 2], -1, 1)) * g.radius_km
    z0 = (400.0 - 100.0 * r_km / r_km.max()).astype(np.float32)
    basin = r_km < 0.25 * r_km.max()
    z0[basin] = 250.0
    is_ocean = r_km > 0.8 * r_km.max()
    z0[is_ocean] = 0.0
    u = np.where(basin | is_ocean, 0.0, 60.0).astype(np.float32)
    p = stage2.LemParams(G=1.0, K=1.2e-6)
    beds = [250.0]
    for steps in (5, 20, 60):
        z = stage2.evolve(g, z0, u, is_ocean, p, n_steps=steps).elevation
        beds.append(float(z[basin].mean()))
        water = flow.route(z, g.neighbours, g.arc_dist, g.area, is_ocean).filled
        lake = basin & (water > z + 1.0)
        after = stage2.evolve(g, z, u, is_ocean, p, n_steps=1).elevation
        assert (after[lake] <= water[lake] + 0.01).all()
    assert beds == sorted(beds) and beds[-1] > 350.0, beds


def test_lowlands_below_mountains_gain_sediment():
    g = build_goldberg(32)
    r = np.arccos(np.clip(g.xyz[:, 2], -1, 1))
    is_ocean, mountains = r > 2.0, r < 0.6
    lowland = ~is_ocean & (r > 0.8)
    z0 = np.where(is_ocean, -100.0, 20.0).astype(np.float32)
    u = np.where(mountains, 100.0, 0.0).astype(np.float32)
    res = stage2.evolve(g, z0, u, is_ocean, stage2.LemParams(G=1.0), n_steps=60)
    assert res.sediment_m[lowland].mean() > 1.0
    assert res.sediment_m[lowland].mean() > res.sediment_m[mountains].mean()


def test_a_slow_trough_is_a_shallow_one():
    """Every sinking cell used to drop the same total, so a trough was a box with walls. With
    `full_subsidence_m_per_myr` the total follows the rate up to that rate."""
    from terrain.grid import build_goldberg

    g = build_goldberg(16, radius_km=6371.0)
    n = g.cell_count
    ocean = g.xyz[:, 2] < -0.8
    u = np.zeros(n, dtype=np.float32)
    half, full, fast = (np.flatnonzero((g.xyz[:, 2] > 0) & (g.xyz[:, 0] > 0.9))[:3])
    u[half], u[full], u[fast] = -10.0, -20.0, -80.0
    z0 = np.full(n, 3000.0, dtype=np.float32)
    z0[ocean] = -100.0
    p = stage2.LemParams(K=0.0, D=0.0, G=0.0, dt_myr=1.0, max_subsidence_m=1000.0)
    import dataclasses

    old = stage2.evolve(g, z0, u, ocean, p, n_steps=200)
    assert old.subsided_m[[half, full, fast]] == pytest.approx([1000.0] * 3)
    new = stage2.evolve(g, z0, u, ocean,
                        dataclasses.replace(p, full_subsidence_m_per_myr=20.0), n_steps=200)
    assert new.subsided_m[[half, full, fast]] == pytest.approx([500.0, 1000.0, 1000.0])
