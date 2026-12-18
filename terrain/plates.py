"""Plate tectonics on the sphere: seeds, Euler-pole motion, boundary classification, uplift.

On a sphere this is the real model rather than an approximation. Plate motion IS rotation
about an Euler pole -- an axis unit vector and an angular rate -- and the velocity at any
point is the cross product of the two. A planar velocity field is a hack for something that
is genuinely rotational, and it cannot be made consistent over a whole world.

Convenient unit coincidence used throughout: 1 km/Myr = 1 mm/yr exactly, so plate speeds
read the same whichever unit you have in mind.

What plates are NOT used for here: deciding where continents are. Crust type comes from
noise, independent of the plate layout, because six of Earth's seven major plates carry
both continental and oceanic crust. Plates drive boundary type, stress, crustal thickening
and uplift -- see stage1.generate_crust_tectonic.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
from numba import njit, prange

# boundary_type encoding
NONE, CONVERGENT, DIVERGENT, TRANSFORM = 0, 1, 2, 3
# margin_class encoding
INLAND, PASSIVE, ACTIVE = 0, 1, 2

# How far inland boundary stress is felt, as a FRACTION OF THE SPHERE'S RADIUS. Was a
# hardcoded 1200 km, which is larger than the whole world at R = 64.9 km. See `build_plates`.
# It has to contain the foreland trough at the widest belt a preset asks for: 2.5 decay
# lengths, 15.3 km at --belt-width 3, against 22.7 here.
UPLIFT_REACH_R = 0.35

# How close to a convergent or transform boundary a coast has to be to count as an active
# margin, again as a fraction of the radius: 400 km on Earth. Same reason as above -- held in
# km it was 400 on a world 64.9 km in radius, more than thirty times the uplift reach, so the
# test could never fail and every coast near a boundary of the right TYPE read as active
# regardless of distance. See `classify_margins`.
ACTIVE_MARGIN_R = 0.0628


@dataclasses.dataclass
class PlateParams:
    plate_count: int = 18            # 12-30; drives orogen layout, not continent shape
    lloyd_iterations: int = 3        # more = more uniform plates, less natural variety
    min_separation_deg: float = 18.0
    max_speed_mm_per_yr: float = 80.0
    # A boundary counts as transform only when tangential motion exceeds this multiple of
    # the normal component. The naive threshold of 1.0 classified 44% of boundaries as
    # transform against Earth's ~20%: random Euler poles make relative motion oblique far
    # more often than a real plate system, where ridges and trenches organise the motion
    # that creates the plates in the first place. Raising the bar restores a plausible mix
    # without pretending to simulate the organisation.
    #
    # Both figures were read off the single-neighbour normal, and the threshold did not
    # need retuning when `boundary_types` replaced it. On the boundary's own normal 1.0
    # gives 51-52% transform (n=72 seed 1, n=785 seed 42), so the excess was understated by
    # the noise rather than invented by it, and 2.5 gives 23-24% where it gave 24-27%.
    transform_ratio: float = 2.5
    # Domain warp applied to the Voronoi lookup, so plate boundaries -- and therefore the
    # orogens that track them -- are not dead-straight great-circle arcs.
    boundary_warp: float = 0.10
    boundary_warp_frequency: float = 2.5
    # Passes of along-strike averaging applied to boundary stress before it is propagated
    # inland. Each boundary cell hands its stress to a wedge of interior cells, so raw
    # cell-to-cell scatter becomes hard stripes fanning out from the belt. 8 passes spreads
    # the stress over roughly 8 cells of strike, which removes the stripes while leaving
    # the along-belt variation that makes one end of a range higher than the other.
    stress_smoothing_passes: int = 8
    # Uplift geometry, from the boundary-case table in terrain-algorithms.md. These are
    # HORIZONTAL distances on the sphere, so they scale with the radius: the Earth-radius
    # values were 200 / 150 / 100 / 80 km, divided by 98.125 for R = 64.927 km.
    orogen_decay_km: float = 2.04    # continental collision, peaked on the boundary
    arc_offset_km: float = 1.53      # volcanic arc, inland of an oceanic-continental trench
    arc_width_km: float = 1.02
    rift_shoulder_km: float = 0.82   # uplifted flanks either side of a continental graben
    # Transform boundaries, the restraining-bend term. This one was a bare 100.0 inside the
    # expression in `derive_uplift` rather than a field here, so `for_radius` never saw it and
    # it stayed at its Earth value through the rescale. Over the 12.2 km uplift reach on this
    # sphere, exp(-d/100) runs 1.000 to 0.885 -- i.e. flat, painting every transform domain
    # with a uniform slab instead of a ridge that hugs the boundary. Same failure as the
    # hardcoded 1200 km reach above, and it survived for the same reason the pruning bug did:
    # a literal in an expression carries no comment and answers to no rescale.
    #
    # It is a real terrain change, not a cosmetic one: transform domains are 17.6% of land,
    # and they go from a broad slab averaging 3.5 m/Myr to the cratonic floor except within
    # ~2 km of the boundary. Measured at n=256, 2 passes x 200 steps, seed 1:
    #
    #                          before    after
    #     U on transform land   3.51     2.13   m/Myr
    #     land at craton floor  70.9%    76.3%
    #     theta (40 cells)      0.500    0.438   (r2 0.934 -> 0.919)
    #     Hack h                0.489    0.515   (SRTM east 0.543)
    #     peak                  692.4    691.5  m
    #
    # Both thetas sit inside the published 0.4-0.6 band and everything else is unmoved. The
    # n=128 fixture reports this as theta 0.474 -> 0.026, which is NOT a real degradation:
    # at that size the 40-cell threshold leaves 1,612 channel cells and no basin large enough
    # to fit, so r2 runs 0.55 -> 0.00 and both numbers are noise. Do not tune against n=128.
    transform_decay_km: float = 1.02
    # Crustal thickness response. VERTICAL, so it does not follow the radius -- it follows
    # the relief budget instead, cut by 3x with the rest of the isostasy. See CrustParams.
    convergent_thickening_km: float = 5.0
    divergent_thinning_km: float = 2.7
    # Magnitudes. VERTICAL rates, so again not a radius rescale -- but they had to come
    # down 12x anyway, and the reason is the whole point of the 100 m grid.
    #
    # Hillslope diffusion sets a steady-state hilltop curvature of exactly U/D. At the old
    # U=1200 m/Myr with D=0.05 m^2/yr that is 0.024 1/m, which over a 100 m cell means
    # 120 m of convexity PER CELL -- the hilltops would be spikes. That inconsistency was
    # always in the parameters; it was invisible only because hillslopes were sub-grid and
    # D acted as a smoother. Making hillslopes resolved makes U and D answerable to each
    # other for the first time.
    #
    # At U=100 m/Myr, C = U/D = 5e-3 1/m gives 100 m of convex relief over a 200 m hillslope
    # and a basal slope of 1.0 -- 45 degrees, right at the angle of repose. The craton floor
    # gives C = 1e-4, so 2 m over the same length: gentle rolling ground. Raising D instead
    # would need 0.6 m^2/yr, well outside the published 0.001-0.1 range for soil creep, so
    # the uplift is what gives.
    #
    # THIS BUDGET IS SPENT, and that is the operative fact about `u_max_m_per_myr`: it is a
    # ceiling, not a setting with room above it. Any proposal to raise U for more relief
    # multiplies every hillslope gradient by the same factor and is answered here rather than
    # by trying it.
    #
    # The ANALYTIC argument above is what carries that, and it is worth separating from the
    # measurement that used to be quoted beside it. This comment read "measured slope
    # distribution on the shipped n=256 world -- p99 62.5 deg, p99.9 76.1, max 83.7 -- so the
    # steep ground is already past repose". Those percentiles are real and that reading of
    # them is wrong: decomposed while building `stage2.mass_wasting`, 98.1% of the edges past
    # repose have an OCEAN cell at one end and 1.8% have a lake cell, leaving 0.05% that are
    # genuinely hillslope. It is a statistic about the shoreline -- a land cell 100 m from
    # water held at base level -- not about hillslopes, which run p50 0.9 deg and p90 9.4.
    #
    # So the budget is spent by C = U/D and the basal gradient it implies, which is
    # arithmetic, and NOT by a measured slope distribution sitting at failure. The conclusion
    # is unchanged; one of its two supports was never load-bearing.
    #
    # These figures read 2e-3 / 40 m / 0.4 and a craton C of 4e-5 until they were recomputed:
    # they were derived against D=0.05 and never updated when stage2.py took D to 0.02 as a
    # deliberate trade. The correction goes the unhelpful way -- the budget is 2.5x more
    # spent than the old comment claimed, not less.
    u_max_m_per_myr: float = 100.0
    # Closing (or opening) rate that gives full uplift. An absolute rate, so a world of slow
    # plates has low mountains. It replaces each world's own 90th percentile of boundary
    # stress, which made the fastest boundary of every world equally strong whatever the
    # plates were doing. 50 is where that percentile sat: mean 51.1 mm/yr over seeds 1-12 at
    # n=96 on the defaults and 49.3 on `continents`, ranging 38 to 61. So the average world
    # keeps its uplift and individual worlds move by up to a quarter either way.
    full_uplift_rate_mm_per_yr: float = 50.0
    craton_floor_m_per_myr: float = 2.0

    # Subsidence of the trough a mountain belt loads into the plate beside it, as a share of
    # u_max. The belt is still rising there at exp(-2.5) = 0.08, so the net is about -0.10,
    # or -10 m/Myr at full rate, and stage2's max_subsidence_m bounds the total. JUDGEMENT.
    foreland_share: float = 0.18

    # A closing boundary counts as fully subducting with ocean crust this near it, and not
    # at all with none inside the second distance. World-scale, 200 and 600 km on Earth.
    # JUDGEMENT. Ranked by distance and not by the crust at the line itself, because crust
    # type is laid down independently of the plates and 97-98% of closing boundary here has
    # continent on both sides. See `convergence`.
    subduction_full_km: float = 2.0
    subduction_none_km: float = 6.0

    # Blending (`influence`), off at 0, on at Earth size. A cell then reads every boundary
    # near it and not its single nearest one, weighted by exp(-(d - nearest) / range) with
    # range = blend_km + blend_share x nearest. From one boundary cell, uplift jumped along a
    # straight line wherever the nearest boundary changed kind: on seed 42 those lines were
    # 23-40% of the sinking basins' rims, the basins' straight sides, and they cut mountain
    # belts into slices. `wander_km` moves the place a cell reads from by noise of about this
    # size, fading to nothing at the boundary itself, so rims are not smooth offset curves.
    # These are kilometres on the planet itself: `for_radius` leaves them alone.
    blend_km: float = 0.0
    blend_share: float = 0.0
    wander_km: float = 0.0

    def for_radius(self, radius_km):
        """Copy with the WORLD-SCALE lengths rescaled from the production sphere.

        The uplift-geometry distances are fractions of the world wearing kilometres:
        2.04 km of orogen decay means 3.1% of the radius, which is what 200 km meant on
        Earth. Authoring them in km keeps them readable against the boundary-case table
        in terrain-algorithms.md; rescaling here keeps them meaningful on a fixture at a
        different n, where cell size is still 100 m but the sphere is smaller.

        Without this, a test at n=72 gets a 5.96 km world carrying a 2.04 km decay
        length, so every cell is effectively on a boundary and the uplift field is flat.
        Note this is the OPPOSITE of the cell-scale parameters -- lake and island minima,
        the channel-head discharge -- which are absolute and must NOT be rescaled,
        because cell size does not vary with n.
        """
        from terrain.grid import R_WORLD_KM

        f = float(radius_km) / R_WORLD_KM
        return dataclasses.replace(
            self,
            orogen_decay_km=self.orogen_decay_km * f,
            arc_offset_km=self.arc_offset_km * f,
            arc_width_km=self.arc_width_km * f,
            rift_shoulder_km=self.rift_shoulder_km * f,
            transform_decay_km=self.transform_decay_km * f,
            subduction_full_km=self.subduction_full_km * f,
            subduction_none_km=self.subduction_none_km * f,
        )


@dataclasses.dataclass
class Plates:
    plate_id: np.ndarray         # (N,) i16
    sites: np.ndarray            # (P, 3) unit vectors
    euler_axis: np.ndarray       # (P, 3) unit vectors
    euler_rate: np.ndarray       # (P,) rad/Myr
    boundary_type: np.ndarray    # (N,) u8
    boundary_stress: np.ndarray  # (N,) f32, signed normal velocity, mm/yr
    boundary_speed: np.ndarray   # (N,) f32, relative plate speed, mm/yr; 0 off-boundary
    boundary_slip: np.ndarray    # (N,) f32, the part of that along the boundary, mm/yr
    boundary_dist_km: np.ndarray  # (N,) f32, great-circle distance to nearest boundary
    nearest_boundary: np.ndarray  # (N,) i32, index of that boundary cell
    radius_km: float = 0.0       # the sphere these distances were measured on


# --------------------------------------------------------------------------------------
# 1-2. Seeds and partition
# --------------------------------------------------------------------------------------


def seed_plates(grid, params: PlateParams, seed=0):
    """Poisson-disk sample on the sphere, then Lloyd-relax against real cell areas.

    Rejection sampling with a minimum great-circle separation. Without it, uniform random
    seeds give a lottery distribution of plate sizes -- a few enormous plates and a scatter
    of slivers.
    """
    rng = np.random.default_rng(seed)
    min_dot = np.cos(np.radians(params.min_separation_deg))
    sites = []
    separation = min_dot
    for attempt in itertools.count():
        p = rng.standard_normal(3)
        p /= np.linalg.norm(p)
        if not sites or np.max(np.asarray(sites) @ p) < separation:
            sites.append(p)
            if len(sites) == params.plate_count:
                break
        if attempt % 2000 == 1999:
            separation = 1.0 - (1.0 - separation) / 1.3  # relax if we are stuck
    sites = np.asarray(sites)

    # Lloyd: move each seed to the area-weighted centroid of the cells it owns.
    for _ in range(params.lloyd_iterations):
        owner = np.argmax(grid.xyz @ sites.T, axis=1)
        for p in range(sites.shape[0]):
            m = owner == p
            if not m.any():
                continue
            c = (grid.xyz[m] * grid.area[m, None]).sum(axis=0)
            norm = np.linalg.norm(c)
            if norm > 0:
                sites[p] = c / norm
    return sites


def partition(grid, sites, params: PlateParams = None, seed=0):
    """Spherical Voronoi: nearest seed by maximum dot product. No geometry required.

    The lookup is done at DOMAIN-WARPED positions rather than the true ones. Raw Voronoi
    boundaries are exact great-circle arcs, and since orogens track plate boundaries, that
    renders as mountain ranges running in dead-straight lines -- unmistakably artificial.
    Warping the query position bends the boundaries without changing the partition's
    topology: every cell still belongs to exactly one plate and plates stay contiguous.

    Multi-octave warp on purpose. A single frequency gives smooth sine-like wobbles that
    read as fake just as quickly as the straight lines did.
    """
    p = params or PlateParams()
    if p.boundary_warp <= 0.0:
        return np.argmax(grid.xyz @ sites.T, axis=1).astype(np.int16)

    from terrain import noise

    xyz = np.ascontiguousarray(grid.xyz)
    n = xyz.shape[0]
    warped = xyz.copy()
    out = np.empty(n, dtype=np.float64)
    for axis_i, tag in enumerate(("wx", "wy", "wz")):
        perm = noise.permutation(noise.sub_seed(tag, seed))
        noise.fbm(xyz, perm, noise.GRAD3, 4, p.boundary_warp_frequency, 2.0, 0.5, out)
        warped[:, axis_i] += p.boundary_warp * out
    warped /= np.linalg.norm(warped, axis=1, keepdims=True)
    return np.argmax(warped @ sites.T, axis=1).astype(np.int16)


def assign_motion(n_plates, params: PlateParams, seed=0, radius_km=None):
    """A random Euler pole and angular rate per plate.

    Rate is chosen so the fastest surface speed lands near max_speed_mm_per_yr. Earth's
    plates run roughly 10-100 mm/yr, and that is a SURFACE speed, so it is the right
    thing to hold fixed on a smaller sphere -- rock does not know the planet's radius.

    The radius cancels between here and `plate_velocity` (rate is v/R, velocity is
    rate*R), so threading it changes no result. It is threaded anyway because the pair
    of hardcoded 6371s only agreed by luck, and `euler_rate` is exported as an angular
    rate that a reader is entitled to interpret on the actual sphere.
    """
    from terrain.grid import R_EARTH_KM

    rng = np.random.default_rng(seed + 991)
    axis = rng.standard_normal((n_plates, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    # v = omega * R * sin(theta); take sin(theta) ~ 1 for the scaling.
    max_rate = params.max_speed_mm_per_yr / float(radius_km or R_EARTH_KM)  # rad/Myr
    rate = rng.uniform(0.15, 1.0, n_plates) * max_rate
    return axis, rate


def plate_velocity(xyz, axis, rate, plate_id, radius_km=None):
    """Surface velocity in km/Myr (== mm/yr), as the Euler-pole cross product."""
    from terrain.grid import R_EARTH_KM

    return np.cross(axis[plate_id] * rate[plate_id, None], xyz) * float(
        radius_km or R_EARTH_KM)


# --------------------------------------------------------------------------------------
# 3. Boundaries
# --------------------------------------------------------------------------------------


@njit(cache=True)
def _classify_boundaries(xyz, nbr, plate_id, vel, transform_ratio, b_type, b_stress):
    """Per boundary cell, decompose relative plate motion into normal and tangential.

    The normal is the direction to ONE neighbour across the boundary. `build_plates` keeps
    the stress this gives and takes the type from `boundary_types` instead.
    """
    n = xyz.shape[0]
    k = nbr.shape[1]
    for i in range(n):
        b_type[i] = NONE
        b_stress[i] = 0.0
        best = 0.0
        for s in range(k):
            j = nbr[i, s]
            if j < 0 or plate_id[j] == plate_id[i]:
                continue

            # Tangent direction from i toward j, projected onto the local tangent plane.
            dot = xyz[j, 0] * xyz[i, 0] + xyz[j, 1] * xyz[i, 1] + xyz[j, 2] * xyz[i, 2]
            nx = xyz[j, 0] - dot * xyz[i, 0]
            ny = xyz[j, 1] - dot * xyz[i, 1]
            nz = xyz[j, 2] - dot * xyz[i, 2]
            norm = np.sqrt(nx * nx + ny * ny + nz * nz)
            if norm <= 0.0:
                continue
            nx, ny, nz = nx / norm, ny / norm, nz / norm

            dvx = vel[i, 0] - vel[j, 0]
            dvy = vel[i, 1] - vel[j, 1]
            dvz = vel[i, 2] - vel[j, 2]
            normal = dvx * nx + dvy * ny + dvz * nz  # >0: i moves toward j
            tx = dvx - normal * nx
            ty = dvy - normal * ny
            tz = dvz - normal * nz
            tangential = np.sqrt(tx * tx + ty * ty + tz * tz)

            magnitude = np.sqrt(normal * normal + tangential * tangential)
            if magnitude <= best:
                continue
            best = magnitude
            b_stress[i] = normal
            if tangential > transform_ratio * abs(normal):
                b_type[i] = TRANSFORM
            else:
                b_type[i] = CONVERGENT if normal > 0.0 else DIVERGENT
    return b_type, b_stress


def boundary_speed(nbr, plate_id, vel):
    """Relative plate speed across each boundary cell, mm/yr; zero off-boundary.

    `boundary_stress` keeps only the normal component, so a boundary whose plates slide
    past each other without closing or parting reads as quiet. This is the whole of the
    motion, and it is exact: it does not depend on which way the neighbour across the
    boundary happens to lie.

    Do NOT recover slip as sqrt(speed^2 - stress^2). `boundary_stress` takes its normal
    from the direction to ONE neighbour, which on a hexagonal mesh can lie far off the true
    boundary normal. Measured at n=48 on two counter-rotating hemispheres, with the stress
    smoothed as `build_plates` smooths it: a purely head-on boundary gives slip/speed 0.68
    that way, where the answer is 0, against 0.99 on a purely strike-slip one. Use
    `boundary_slip`, which estimates the normal properly.
    """
    speed = np.zeros(plate_id.shape[0], dtype=np.float64)
    for s in range(nbr.shape[1]):
        j = nbr[:, s]
        across = (j >= 0) & (plate_id[j] != plate_id)
        speed = np.maximum(speed, np.where(across, np.linalg.norm(vel - vel[j], axis=1), 0.0))
    return speed.astype(np.float32)


def _boundary_normal(xyz, nbr, plate_id, passes):
    """The boundary's OWN normal, a unit tangent vector pointing at the other plate.

    Returns the boundary cells `b`, their neighbours `jb`, which of those lie across the
    boundary `xb`, and the normal at each cell of `b`.

    `_classify_boundaries` never had this normal: it takes the direction to a single
    neighbour, and on a hexagonal mesh a jagged boundary leaves that direction tens of
    degrees off. Here the normal starts as the mean direction to every cell on the other
    plate and is then averaged along the belt for `passes` sweeps, with the row of cells on
    the far side counted in reverse, since they face back this way.
    """
    n = plate_id.shape[0]
    j = np.maximum(nbr, 0)
    across = (nbr >= 0) & (plate_id[j] != plate_id[:, None])
    b = np.flatnonzero(across.any(axis=1))
    jb, xb, r = j[b], across[b], xyz[b]
    if b.size == 0:
        return b, jb, xb, np.zeros((0, 3))

    def tangent_unit(v):
        v = v - np.einsum("ij,ij->i", v, r)[:, None] * r
        return v / np.maximum(np.linalg.norm(v, axis=1), 1e-30)[:, None]

    normal = tangent_unit(((xyz[jb] - r[:, None, :]) * xb[:, :, None]).sum(axis=1))

    # Boundary cells among each boundary cell's neighbours, as rows of `normal`. A slot that
    # is not one indexes row -1 and is zeroed by its weight.
    row = np.full(n, -1, dtype=np.int64)
    row[b] = np.arange(b.size)
    jrow = np.where(nbr[b] >= 0, row[jb], -1)
    weight = np.where(jrow >= 0, np.where(xb, -1.0, 1.0), 0.0)
    for _ in range(passes):
        normal = tangent_unit(normal + (normal[jrow] * weight[:, :, None]).sum(axis=1))
    return b, jb, xb, normal


def _boundary_motion(xyz, nbr, plate_id, vel, passes):
    """Relative plate motion split along the boundary's own normal: `_boundary_normal`.

    Returns the boundary cells, and for each the closing rate (positive where the plates
    converge) and the slip along the boundary, both mm/yr.
    """
    b, jb, xb, normal = _boundary_normal(xyz, nbr, plate_id, passes)
    if b.size == 0:
        return b, np.zeros(0), np.zeros(0)

    # Motion relative to the plate across the boundary; the fastest, where there are two.
    dv = vel[b][:, None, :] - vel[jb]
    fastest = np.where(xb, np.linalg.norm(dv, axis=2), -1.0).argmax(axis=1)
    dv = dv[np.arange(b.size), fastest]
    closing = np.einsum("ij,ij->i", dv, normal)
    return b, closing, np.linalg.norm(dv - closing[:, None] * normal, axis=1)


def boundary_slip(xyz, nbr, plate_id, vel, passes, motion=None):
    """Along-boundary component of relative plate motion, mm/yr; zero off-boundary.

    This is the part of `boundary_speed` that neither closes nor opens the boundary,
    measured against the boundary's own normal: see `_boundary_motion`.

    Measured at n=48 on two counter-rotating hemispheres, as slip/speed where the plates
    move appreciably. Head-on, where the answer is 0: median 0.018, p90 0.053 (p90 0.448
    without the averaging). Pure strike-slip, where it is 1: p10 0.997.

    `boundary_stress` is deliberately left as it is. Uplift is calibrated on it, and a
    better normal there would move every orogen in the world. `boundary_types` does use
    this normal, and records what that moved. `motion` is `_boundary_motion`'s result, for a
    caller that wants the type as well and should not pay for it twice.
    """
    slip = np.zeros(plate_id.shape[0], dtype=np.float32)
    b, _, along = motion or _boundary_motion(xyz, nbr, plate_id, vel, passes)
    slip[b] = along
    return slip


def boundary_types(xyz, nbr, plate_id, vel, transform_ratio, passes, motion=None):
    """Convergent, divergent or transform per boundary cell; NONE off-boundary.

    The same rule `_classify_boundaries` applies -- transform where slip exceeds
    `transform_ratio` times the closing rate -- but on the boundary's own normal. From the
    single-neighbour one the type flickered along a boundary, and `derive_uplift` and the
    crustal thickening both gate on the type of the nearest boundary cell, so each flicker
    became a wedge of full orogen beside a wedge of none: mountain belts broken into
    hard-edged blocks a kilometre or two across.

    Measured at n=785, seed 42. The single-neighbour normal sits a median 27 degrees off
    this one (p90 62). Neighbouring boundary cells facing the same plate disagreed on type
    across 21.7% of pairs, a run of 5 cells; now 2.4%, a run of 42. The uplift step between
    such neighbours on continental land fell from a mean 6.8 m/Myr (p90 21.4) to 1.3 (p90
    2.2), and in the eroded world the elevation step from a mean 54 m (p99 1,331) to 19
    (p99 118). On two counter-rotating hemispheres at n=48 a purely strike-slip boundary
    read 302 transform, 132 convergent and 140 divergent cells, and now reads 574 transform.

    What it moved, same world, whole pipeline: boundary mix 36/37/27 convergent / divergent
    / transform to 39/38/23; mean land uplift 7.09 to 7.35 m/Myr; shipped land 29.87% to
    29.95%; peak 2,289 m to 2,278; per-basin theta 0.2932 to 0.2928 and Hack h 0.5571 to
    0.5554, against seed-to-seed deviations of 0.010 and 0.004. 3.2% of land moved by more
    than 50 m. One seed: 149 and deadbeef were not re-run.

    The stress does NOT come from here. Taking it from this normal as well corrects a real
    bias -- on head-on hemispheres `boundary_stress` reads 0.73 of the closing rate -- but
    does nothing for the blocks, since the stress is already smoothed along strike, and it
    took theta to 0.3183 on that world and mean land uplift to 8.01. So type and stress
    rest on different normals and can disagree on the sign of the closing: 2.1% of the
    cells typed convergent carry a negative stress and 0.7% of those typed divergent a
    positive one, a median 0.07 of the plate speed in size. `derive_uplift` reads the
    magnitude only.
    """
    b_type = np.zeros(plate_id.shape[0], dtype=np.uint8)
    b, closing, slip = motion or _boundary_motion(xyz, nbr, plate_id, vel, passes)
    b_type[b] = np.where(slip > transform_ratio * np.abs(closing), TRANSFORM,
                         np.where(closing > 0.0, CONVERGENT, DIVERGENT))
    return b_type


def boundary_distance(is_boundary, xyz, radius_km, dist, source, max_km):
    """True great-circle distance to the nearest boundary cell, and which cell that is.

    This used to accumulate `arc_dist` along the cell graph by Gauss-Seidel relaxation,
    which measures the wrong thing. Graph distance on a hex lattice is ANISOTROPIC: a path
    at 30 degrees to a lattice row has to zigzag, costing 2/sqrt(3) = 1.155x the direct
    route, so the level sets come out hexagonal rather than circular. Measured against the
    true distance at n=256 it ran 8% long on median and up to 21.8% in the worst direction.

    Uplift is an exponential in this distance, so that error became lattice-aligned ridges
    fanning out from every mountain belt -- the artifact was baked into the uplift field
    before a single erosion step ran.

    A KD-tree over just the boundary cells fixes it exactly and is also far cheaper than
    400 relaxation sweeps: there are ~15k boundary cells at n=256, not 6M.
    """
    from scipy.spatial import cKDTree

    src_idx = np.flatnonzero(np.asarray(is_boundary))
    if src_idx.size == 0:
        dist[:] = np.float32(1e30)
        source[:] = -1
        return dist, source

    xyz = np.asarray(xyz, dtype=np.float64)
    chord, hit = cKDTree(xyz[src_idx]).query(xyz, k=1, workers=-1)
    # Chord length on the unit sphere -> arc length.
    d = 2.0 * float(radius_km) * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))
    beyond = d > float(max_km)
    dist[:] = np.where(beyond, 1e30, d).astype(np.float32)
    source[:] = np.where(beyond, -1, src_idx[hit]).astype(np.int32)
    return dist, source


@njit(cache=True)
def smooth_along_boundary(is_boundary, stress, nbr, passes, out):
    """Average boundary stress with its neighbours ALONG the belt.

    `derive_uplift` gives every interior cell the stress of the single nearest boundary
    cell, so each boundary cell owns a wedge of territory -- a median of 7 cells at n=256.
    Adjacent boundary cells carry unrelated stress values, so those wedges render as hard
    stripes fanning out from the belt, which is the second half of the same artifact.

    Smoothing along strike is also the physically right move. Stress on a real plate
    boundary varies smoothly along its length; the cell-to-cell scatter here is
    discretisation noise from classifying each cell's velocity jump independently.
    """
    n = stress.shape[0]
    k = nbr.shape[1]
    cur = stress.copy()
    for _ in range(passes):
        for i in range(n):
            if not is_boundary[i]:
                out[i] = cur[i]
                continue
            acc = cur[i]
            cnt = 1.0
            for s in range(k):
                j = nbr[i, s]
                if j < 0 or not is_boundary[j]:
                    continue
                acc += cur[j]
                cnt += 1.0
            out[i] = acc / cnt
        for i in range(n):
            cur[i] = out[i]
    return out


def build_plates(grid, params: PlateParams = None, seed=0) -> Plates:
    p = params or PlateParams()
    sites = seed_plates(grid, p, seed)
    plate_id = partition(grid, sites, p, seed)
    axis, rate = assign_motion(sites.shape[0], p, seed, grid.radius_km)
    vel = np.ascontiguousarray(
        plate_velocity(grid.xyz, axis, rate, plate_id, grid.radius_km))

    n = grid.cell_count
    b_type = np.zeros(n, dtype=np.uint8)
    b_stress = np.zeros(n, dtype=np.float32)
    _classify_boundaries(np.ascontiguousarray(grid.xyz), np.ascontiguousarray(grid.neighbours),
                         np.ascontiguousarray(plate_id), vel, p.transform_ratio,
                         b_type, b_stress)

    motion = _boundary_motion(grid.xyz, grid.neighbours, plate_id, vel,
                              p.stress_smoothing_passes)
    b_type = boundary_types(grid.xyz, grid.neighbours, plate_id, vel, p.transform_ratio,
                            p.stress_smoothing_passes, motion)

    is_b = b_type != NONE
    b_stress = smooth_along_boundary(np.ascontiguousarray(is_b), b_stress,
                                     np.ascontiguousarray(grid.neighbours),
                                     p.stress_smoothing_passes, np.empty_like(b_stress))

    dist = np.empty(n, dtype=np.float32)
    source = np.empty(n, dtype=np.int32)
    # Reach as a FRACTION OF THE RADIUS, not an absolute distance. 1200 km on Earth was
    # 0.188 R; hardcoding the km made it larger than the whole world once the sphere
    # shrank, which would have marked every cell boundary-adjacent and flattened the
    # uplift field into a constant.
    reach = np.float32(UPLIFT_REACH_R * grid.radius_km)
    boundary_distance(is_b, grid.xyz, grid.radius_km, dist, source, reach)
    dist[dist > 1e29] = np.float32(10.0 * reach)  # beyond the cap: deep interior

    return Plates(plate_id=plate_id, sites=sites, euler_axis=axis, euler_rate=rate,
                  boundary_type=b_type, boundary_stress=b_stress,
                  boundary_speed=boundary_speed(grid.neighbours, plate_id, vel),
                  boundary_slip=boundary_slip(grid.xyz, grid.neighbours, plate_id, vel,
                                              p.stress_smoothing_passes, motion),
                  boundary_dist_km=dist, nearest_boundary=source,
                  radius_km=float(grid.radius_km))


def plate_advance(grid, plates: Plates, params: PlateParams = None):
    """(N,) f32: how fast each cell's OWN plate moves toward its nearest boundary, mm/yr.

    Negative where the plate draws back from the line; 0 beyond the uplift reach. The
    closing rate cannot say this, since both sides share it: a plate can close on a trench
    only because the other one comes to meet it faster than it retreats, and that is where
    the crust behind an arc stretches.

    Read per cell and not off `nearest_boundary`, whose cell can stand on the other plate.
    The motion is over the mantle, as the plates' rates are, so the trench counts as fixed.
    """
    p = params or PlateParams()
    b, _, _, normal = _boundary_normal(grid.xyz, grid.neighbours, plates.plate_id,
                                       p.stress_smoothing_passes)
    out = np.zeros(grid.cell_count, dtype=np.float32)
    cell = np.flatnonzero(plates.nearest_boundary >= 0)
    if b.size == 0 or cell.size == 0:
        return out
    at = plates.nearest_boundary[cell]
    vel = plate_velocity(grid.xyz[at], plates.euler_axis, plates.euler_rate,
                         plates.plate_id[cell], plates.radius_km or grid.radius_km)
    toward = np.einsum("ij,ij->i", vel, normal[np.searchsorted(b, at)])
    same = plates.plate_id[cell] == plates.plate_id[at]
    out[cell] = np.where(same, toward, -toward)
    return out


def paleolatitude(xyz, plates: Plates, age_myr):
    """(N,) latitude in degrees where each cell stood `age_myr` ago, carried by its plate.

    Run back at today's speeds about today's pole. Speeds are Earth's, in mm/yr, so on this
    smaller sphere the angle has to be the one Earth's radius gives: the world's latitudes
    stand for Earth's, not its kilometres.
    """
    axis = plates.euler_axis[plates.plate_id]
    angle = -plates.euler_rate[plates.plate_id] * age_myr * plates.radius_km / 6371.0
    x = np.asarray(xyz, dtype=np.float64)
    c, s = np.cos(angle), np.sin(angle)
    along = np.einsum("ij,ij->i", axis, x)
    cross_z = axis[:, 0] * x[:, 1] - axis[:, 1] * x[:, 0]
    z = x[:, 2] * c + cross_z * s + axis[:, 2] * along * (1.0 - c)      # Rodrigues, z only
    return np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))


# --------------------------------------------------------------------------------------
# 4. Uplift
# --------------------------------------------------------------------------------------


def boundary_strength(plates: Plates, params: PlateParams = None):
    """(type, strength) of each cell's nearest boundary.

    Strength is the closing or opening rate there over `full_uplift_rate_mm_per_yr`, capped
    at 1.5. NONE and 0 beyond the uplift reach.
    """
    p = params or PlateParams()
    src = plates.nearest_boundary
    valid = src >= 0
    near_type = np.zeros(src.shape[0], dtype=np.uint8)
    strength = np.zeros(src.shape[0], dtype=np.float64)
    near_type[valid] = plates.boundary_type[src[valid]]
    strength[valid] = np.clip(np.abs(plates.boundary_stress[src[valid]].astype(np.float64))
                              / p.full_uplift_rate_mm_per_yr, 0.0, 1.5)
    return near_type, strength


@dataclasses.dataclass
class Convergence:
    """What a closing boundary is doing: subducting, colliding, or between the two."""
    subduction: np.ndarray   # (N,) f32 0..1, of the nearest boundary; 0 off convergent ground
    overriding: np.ndarray   # (N,) bool, this cell's plate is the upper one at that boundary

    def weights(self):
        """(collision, arc), each (N,) f32, for the two uplift terms of a closing boundary.

        The upper plate trades collision for a volcanic arc as the boundary turns to
        subduction, keeping 40% of the belt on the boundary, as the Andes do. The plate
        going down has neither.
        """
        s = self.subduction
        collision = np.where(self.overriding, 1.0 - 0.6 * s, 1.0 - s)
        return collision.astype(np.float32), np.where(self.overriding, s, 0.0).astype(np.float32)


def convergence(grid, plates: Plates, is_continental, params: PlateParams = None):
    """Where boundaries subduct, and which plate is on top.

    Subduction is ranked by how near ocean crust comes to the boundary from either side,
    smoothed along strike. For each pair of plates, the one with the larger share of ocean
    crust beside their common boundary goes down, over the boundary's whole length; where
    neither has more, the one with the lower id.
    """
    from scipy.spatial import cKDTree

    p = (params or PlateParams()).for_radius(plates.radius_km or grid.radius_km)
    n = grid.cell_count
    nbr = grid.neighbours
    ocean = ~np.asarray(is_continental, dtype=bool)
    src = plates.nearest_boundary
    reached = src >= 0
    closing = plates.boundary_type == CONVERGENT

    # The partner across the boundary at each boundary cell: any neighbour on another plate.
    plate = plates.plate_id.astype(np.int64)
    partner = np.full(n, -1, dtype=np.int64)
    for s in range(nbr.shape[1]):
        j = np.maximum(nbr[:, s], 0)
        ok = (partner < 0) & (nbr[:, s] >= 0) & (plate[j] != plate)
        partner[ok] = plate[j[ok]]

    sub = np.zeros(n, dtype=np.float32)
    if closing.any() and ocean.any():
        # Only ocean cells on the edge of it can be nearest to anything outside it.
        edge = np.zeros(n, dtype=bool)
        for s in range(nbr.shape[1]):
            j = np.maximum(nbr[:, s], 0)
            edge |= ocean & (nbr[:, s] >= 0) & ~ocean[j]
        b = np.flatnonzero(closing)
        ocean_km = np.zeros(b.size)
        away = ~ocean[b]
        if edge.any() and away.any():
            xyz = np.asarray(grid.xyz, dtype=np.float64)
            chord, _ = cKDTree(xyz[edge]).query(xyz[b[away]], workers=-1)
            ocean_km[away] = 2.0 * grid.radius_km * np.arcsin(np.clip(chord / 2, 0, 1))
        sub[b] = np.clip((p.subduction_none_km - ocean_km)
                         / (p.subduction_none_km - p.subduction_full_km), 0.0, 1.0)
        sub = smooth_along_boundary(np.ascontiguousarray(closing), sub,
                                    np.ascontiguousarray(nbr), p.stress_smoothing_passes,
                                    np.empty_like(sub))
    at = np.where(reached, src, 0)
    subduction = np.where(reached & closing[at], sub[at], 0.0).astype(np.float32)

    # The pair each cell belongs to. A cell can be nearest to a boundary cell of the other
    # plate, or near a triple junction to one between two others.
    other = np.where(plate[at] == plate, partner[at], plate[at])
    count = int(plate.max()) + 1
    key = plate * count + np.maximum(other, 0)
    beside = reached & (plates.boundary_dist_km <= p.subduction_full_km)
    wet = np.bincount(key[beside], weights=(grid.area * ocean)[beside],
                      minlength=count * count)
    total = np.bincount(key[beside], weights=grid.area[beside], minlength=count * count)
    share = (wet / np.maximum(total, 1e-30)).reshape(count, count)
    mine, theirs = share[plate, np.maximum(other, 0)], share[np.maximum(other, 0), plate]
    overriding = reached & ((mine < theirs) | ((mine == theirs) & (plate > other)))
    return Convergence(subduction=subduction, overriding=overriding)


@dataclasses.dataclass
class Influence:
    """What the boundaries near each cell do to it, averaged over them: see `influence`.

    Each is a closing, opening or sliding rate over `full_uplift_rate_mm_per_yr`, (N,) f32,
    0 beyond the uplift reach.
    """
    collision: np.ndarray   # closing, times the collision weight of `Convergence.weights`
    arc: np.ndarray         # closing, times the arc weight
    load: np.ndarray        # closing, times the larger of the two: what bends a foreland
    opening: np.ndarray
    sliding: np.ndarray
    dist_km: np.ndarray     # distance to the nearest boundary from where the cell reads


@njit(cache=True, parallel=True)
def _blend(cells, plate, q, at, count, upper, closing, sub, opening, sliding, radius_km,
           reach_km, blend_km, blend_share, out):
    """The weighted averages of `influence`, one cell at a time, so the thread count does
    not change them."""
    m = at.shape[0]
    for t in prange(cells.shape[0]):
        i = cells[t]
        best = -2.0
        for k in range(m):
            c = q[t, 0] * at[k, 0] + q[t, 1] * at[k, 1] + q[t, 2] * at[k, 2]
            if c > best:
                best = c
        near = radius_km * np.arccos(min(1.0, best))
        if near > reach_km:
            continue
        span = blend_km + blend_share * near
        least = np.cos(min(np.pi, (near + 6.0 * span) / radius_km))
        total = 0.0
        s0 = s1 = s2 = s3 = s4 = 0.0
        for k in range(m):
            c = q[t, 0] * at[k, 0] + q[t, 1] * at[k, 1] + q[t, 2] * at[k, 2]
            if c < least:
                continue
            w = np.exp(-(radius_km * np.arccos(min(1.0, c)) - near) / span)
            total += w * count[k]
            if closing[k] > 0.0:
                # Convergence.weights, for this cell's plate at that boundary.
                if upper[k] == plate[i]:
                    col, arc = closing[k] - 0.6 * sub[k], sub[k]
                else:
                    col, arc = closing[k] - sub[k], 0.0
                s0 += w * col
                s1 += w * arc
                s2 += w * max(col, arc)
            s3 += w * opening[k]
            s4 += w * sliding[k]
        if total > 0.0:
            out[0, i] = s0 / total
            out[1, i] = s1 / total
            out[2, i] = s2 / total
            out[3, i] = s3 / total
            out[4, i] = s4 / total


def upper_plate(grid, plates: Plates, conv: Convergence, b):
    """The plate on top at each boundary cell of `b`; -1 where the boundary does not close."""
    plate = plates.plate_id.astype(np.int64)
    partner = np.full(b.size, -1, dtype=np.int64)
    for s in range(grid.neighbours.shape[1]):
        j = np.maximum(grid.neighbours[b, s], 0)
        ok = (partner < 0) & (grid.neighbours[b, s] >= 0) & (plate[j] != plate[b])
        partner[ok] = plate[j[ok]]
    return np.where(plates.boundary_type[b] == CONVERGENT,
                    np.where(conv.overriding[b], plate[b], partner), -1)


def reading_points(grid, plates: Plates, params: PlateParams, seed, todo):
    """Where the cells `todo` read the boundaries from, and how far the nearest is from there.

    Their own places moved by noise of about `wander_km`, fading to nothing at the boundary
    itself. With `wander_km` 0 the places and the plain distances.
    """
    from scipy.spatial import cKDTree

    from terrain import noise

    p = params
    radius = float(plates.radius_km or grid.radius_km)
    xyz = np.ascontiguousarray(grid.xyz, dtype=np.float64)
    dist = plates.boundary_dist_km.astype(np.float32)[todo]
    b = np.flatnonzero(plates.boundary_type != NONE)
    q = xyz[todo].copy()
    if p.wander_km > 0.0 and b.size:
        shift = np.empty(grid.cell_count, dtype=np.float64)
        fade = (dist / (dist + p.wander_km)).astype(np.float64)
        for a, tag in enumerate(("influence_x", "influence_y", "influence_z")):
            noise.fbm(xyz, noise.permutation(noise.sub_seed(tag, seed)), noise.GRAD3, 6, 8.0,
                      2.0, 0.5, shift)
            q[:, a] += p.wander_km / radius * fade * shift[todo]
        q /= np.linalg.norm(q, axis=1)[:, None]
        chord, _ = cKDTree(xyz[b]).query(q, workers=-1)
        near = 2.0 * radius * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))
        # Cells past the reach keep the far value build_plates gives them.
        dist = np.where(plates.nearest_boundary[todo] >= 0, near, dist).astype(np.float32)
    return q, dist


@njit(cache=True, parallel=True)
def _blend_values(cells, plate, q, at, count, upper, both, mine, radius_km, reach_km,
                  blend_km, blend_share, out):
    """The weighted averages of `blend_boundary`, as `_blend` takes them."""
    m = at.shape[0]
    na, nm = both.shape[0], mine.shape[0]
    for t in prange(cells.shape[0]):
        i = cells[t]
        best = -2.0
        for k in range(m):
            c = q[t, 0] * at[k, 0] + q[t, 1] * at[k, 1] + q[t, 2] * at[k, 2]
            if c > best:
                best = c
        near = radius_km * np.arccos(min(1.0, best))
        if near > reach_km:
            continue
        span = blend_km + blend_share * near
        least = np.cos(min(np.pi, (near + 6.0 * span) / radius_km))
        total = 0.0
        acc = np.zeros(na + nm)
        for k in range(m):
            c = q[t, 0] * at[k, 0] + q[t, 1] * at[k, 1] + q[t, 2] * at[k, 2]
            if c < least:
                continue
            w = np.exp(-(radius_km * np.arccos(min(1.0, c)) - near) / span)
            total += w * count[k]
            for a in range(na):
                acc[a] += w * both[a, k]
            if upper[k] == plate[i]:
                for a in range(nm):
                    acc[na + a] += w * mine[a, k]
        if total > 0.0:
            for a in range(na + nm):
                out[a, i] = acc[a] / total


def blend_boundary(grid, plate_id, b, upper, both, mine, params: PlateParams, radius_km,
                   cells=None, q=None):
    """Values of the boundary cells `b`, averaged at each cell over the boundary near it.

    The average `influence` takes, for any values: `both` is (A, b.size), one row a value,
    and `mine` (M, b.size) are values that count only at a cell whose plate is the upper one
    there (`upper`, as `upper_plate` gives it), and as 0 at every other cell. Returns
    (A + M, N) f32, 0 beyond the uplift reach of `b` and outside `cells`. `q` is where the
    cells of `cells` read from, their own places without it.
    """
    p = params
    n = grid.cell_count
    xyz = np.ascontiguousarray(grid.xyz, dtype=np.float64)
    both = np.atleast_2d(np.asarray(both, dtype=np.float64))
    mine = np.atleast_2d(np.asarray(mine, dtype=np.float64))
    out = np.zeros((both.shape[0] + mine.shape[0], n), dtype=np.float32)
    todo = np.arange(n) if cells is None else np.flatnonzero(cells)
    if b.size == 0 or todo.size == 0:
        return out
    clump = np.floor(xyz[b] * radius_km / max(p.blend_km, 1e-9)).astype(np.int64)
    _, at = np.unique(np.column_stack([clump, upper]), axis=0, return_inverse=True)
    at = at.ravel()
    m = int(at.max()) + 1

    def total(v):
        return np.bincount(at, weights=v, minlength=m)

    centre = np.column_stack([total(xyz[b, a]) for a in range(3)])
    centre /= np.linalg.norm(centre, axis=1)[:, None]
    top = np.empty(m, dtype=np.int64)
    top[at] = upper
    _blend_values(todo, np.asarray(plate_id).astype(np.int64),
                  np.ascontiguousarray(xyz[todo] if q is None else q),
                  np.ascontiguousarray(centre), total(np.ones(b.size)), top,
                  np.ascontiguousarray(np.stack([total(v) for v in both])
                                       if both.shape[0] else np.zeros((0, m))),
                  np.ascontiguousarray(np.stack([total(v) for v in mine])
                                       if mine.shape[0] else np.zeros((0, m))),
                  float(radius_km), UPLIFT_REACH_R * float(radius_km), p.blend_km,
                  p.blend_share, out)
    return out


def upper_advance(grid, plates: Plates, upper, b, params: PlateParams = None):
    """How fast the upper plate at each boundary cell of `b` moves toward the line, mm/yr.

    `plate_advance` for the plate on top, read at the boundary: negative where it draws
    back from its trench. 0 where the boundary does not close.
    """
    p = params or PlateParams()
    cells, _, _, normal = _boundary_normal(grid.xyz, grid.neighbours, plates.plate_id,
                                           p.stress_smoothing_passes)
    out = np.zeros(b.size)
    has = upper >= 0
    if cells.size == 0 or not has.any():
        return out
    vel = plate_velocity(grid.xyz[b[has]], plates.euler_axis, plates.euler_rate, upper[has],
                         plates.radius_km or grid.radius_km)
    toward = np.einsum("ij,ij->i", vel, normal[np.searchsorted(cells, b[has])])
    out[has] = np.where(plates.plate_id[b[has]] == upper[has], toward, -toward)
    return out


def influence(grid, plates: Plates, conv: Convergence, params: PlateParams = None, seed=0,
              cells=None) -> Influence:
    """Closing, opening and sliding at each cell, averaged over the boundaries near it.

    `PlateParams.blend_km` says how near. Boundary cells are first gathered into clumps of
    about `blend_km`, kept apart by which plate is on top, which changes the averages little
    and makes the sum affordable. A cell counts as upper or lower at each boundary by its own
    plate, whichever pair the boundary belongs to. `cells` limits the work to a mask; the rest
    get 0 and their plain distance.
    """
    p = params or PlateParams()
    radius = float(plates.radius_km or grid.radius_km)
    n = grid.cell_count
    xyz = np.ascontiguousarray(grid.xyz, dtype=np.float64)
    out = np.zeros((5, n), dtype=np.float32)
    dist = plates.boundary_dist_km.astype(np.float32).copy()
    b = np.flatnonzero(plates.boundary_type != NONE)
    todo = np.arange(n) if cells is None else np.flatnonzero(cells)
    if b.size == 0 or todo.size == 0:
        return Influence(*out, dist_km=dist)

    plate = plates.plate_id.astype(np.int64)
    kind = plates.boundary_type[b]
    upper = upper_plate(grid, plates, conv, b)

    rate = np.clip(np.abs(plates.boundary_stress[b].astype(np.float64))
                   / p.full_uplift_rate_mm_per_yr, 0.0, 1.5)
    clump = np.floor(xyz[b] * radius / max(p.blend_km, 1e-9)).astype(np.int64)
    _, at = np.unique(np.column_stack([clump, upper]), axis=0, return_inverse=True)
    at = at.ravel()
    m = int(at.max()) + 1

    def total(v):
        return np.bincount(at, weights=v, minlength=m)

    centre = np.column_stack([total(xyz[b, a]) for a in range(3)])
    centre /= np.linalg.norm(centre, axis=1)[:, None]
    top = np.empty(m, dtype=np.int64)
    top[at] = upper

    q, dist[todo] = reading_points(grid, plates, p, seed, todo)
    closes = kind == CONVERGENT
    _blend(todo, plate, np.ascontiguousarray(q), np.ascontiguousarray(centre),
           total(np.ones(b.size)), top, total(np.where(closes, rate, 0.0)),
           total(np.where(closes, rate * conv.subduction[b], 0.0)),
           total(np.where(kind == DIVERGENT, rate, 0.0)),
           total(np.where(kind == TRANSFORM, rate, 0.0)),
           radius, UPLIFT_REACH_R * radius, p.blend_km, p.blend_share, out)
    out[:, plates.nearest_boundary < 0] = 0.0
    return Influence(*out, dist_km=dist)


def _foreland_band(dist_km, p: PlateParams):
    off = (dist_km / p.orogen_decay_km - 2.5) / 0.6
    return np.exp(-off ** 2)


def foreland(plates: Plates, is_continental, params: PlateParams = None,
             convergence: Convergence = None, influence: Influence = None):
    """(N,) f32: how strongly the load of a mountain belt bends this ground down.

    A trough 2.5 decay lengths from a closing boundary, on continental crust either side of
    it, scaled by the closing rate. It lies beside a collision belt or behind an arc. At
    production size that is 5.1 km from the boundary, 500 km on Earth; the Ganges plain lies
    some 300 to 500 from the suture it belongs to. Scaled by `foreland_share` inside
    `derive_uplift`.
    """
    p = params or PlateParams()
    if plates.radius_km:
        p = p.for_radius(plates.radius_km)
    if influence is not None:
        return np.where(is_continental, _foreland_band(influence.dist_km, p) * influence.load,
                        0.0).astype(np.float32)
    near_type, strength = boundary_strength(plates, p)
    weight = 1.0 if convergence is None else np.maximum(*convergence.weights())
    off = (plates.boundary_dist_km / p.orogen_decay_km - 2.5) / 0.6
    return np.where((near_type == CONVERGENT) & is_continental,
                    np.exp(-off ** 2) * strength * weight, 0.0).astype(np.float32)


def derive_uplift(plates: Plates, is_continental, land_mask, params: PlateParams = None,
                  contrast_cap=None, convergence: Convergence = None,
                  influence: Influence = None):
    """Uplift from boundary type, stress and distance. A separate operator on purpose.

    Splitting it from crust generation means uplift models can be swapped without
    regenerating plates -- and uplift is the thing worth iterating on most, because Stage 2
    equilibrates against whatever it is given.

    Cases follow the boundary table in terrain-algorithms.md: continental collision gives a
    broad orogen peaked on the boundary; an oceanic-continental trench puts the arc ~150 km
    inland on the continental side; the load of either bends down a foreland basin outboard
    of it; continental rifting gives uplifted shoulders flanking a
    subsiding graben; transform boundaries do little vertically.

    `contrast_cap` raises the cratonic floor to bound the craton-to-orogen ratio. Earth's
    real contrast is 50x or more, but Stage 2 measurements showed uplift contrast dominates
    the slope-area regression above ~4x, so bounding it is what keeps the concavity metric
    comparable to published values. Leave it None for realistic tectonics.

    `convergence` says where a closing boundary subducts and which plate is on top. Without
    it every continental cell beside a closing boundary gets both the collision belt and
    the arc, on both plates.

    `influence` (Earth size) replaces the one nearest boundary by an average of those near,
    and the background uplift is then added everywhere instead of being a minimum. As a
    minimum it left every weak trough sinking once troughs had no hard edge: 16% of land on
    seed 42, against 5% before and 3% with it added.
    """
    p = params or PlateParams()
    if plates.radius_km:  # 0.0 means a Plates built without one; leave params alone
        p = p.for_radius(plates.radius_km)
    if influence is not None:
        return _blended_uplift(influence, is_continental, land_mask, p,
                               foreland(plates, is_continental, params, influence=influence))
    d = plates.boundary_dist_km
    near_type, strength = boundary_strength(plates, p)
    collision_weight, arc_weight = ((1.0, 1.0) if convergence is None
                                    else convergence.weights())

    u = np.zeros(d.shape[0], dtype=np.float64)

    conv = (near_type == CONVERGENT) & is_continental
    # Continental collision: broad orogen, peaked on the boundary, decaying ~200 km.
    u += np.where(conv, np.exp(-d / p.orogen_decay_km) * strength * collision_weight, 0.0)
    # Volcanic arc: offset inland from the trench, on the overriding plate.
    u += np.where(conv, 0.6 * np.exp(-((d - p.arc_offset_km) / p.arc_width_km) ** 2)
                  * strength * arc_weight, 0.0)

    u -= p.foreland_share * foreland(plates, is_continental, params, convergence)

    # Continental rifting: shoulders up, graben down.
    rift = (near_type == DIVERGENT) & is_continental
    shoulder = np.exp(-((d[rift] - p.rift_shoulder_km) / p.rift_shoulder_km) ** 2)
    graben = np.exp(-(d[rift] / (0.5 * p.rift_shoulder_km)) ** 2)
    u[rift] += (0.45 * shoulder - 0.35 * graben) * strength[rift]

    # Transform: little vertical motion, a little at restraining bends.
    trans = near_type == TRANSFORM
    u[trans] += 0.12 * np.exp(-d[trans] / p.transform_decay_km) * strength[trans]

    # Clamp the SHAPE before scaling. The collision and arc terms overlap, so letting them
    # sum unbounded pushed peak uplift to 4943 m/Myr against a 3000 cap.
    #
    # The lower bound is -1, not 0. Rift grabens SUBSIDE -- that is what the boundary table
    # specifies and what the rift term above computes -- and clipping at zero silently threw
    # it away. The consequence showed up two stages later: with nothing subsiding, the world
    # had essentially no closed basins, so Stage 6 found four tiny coastal lakes and not a
    # single endorheic one. Tectonic subsidence is where the Dead Sea, Baikal and the East
    # African rift lakes come from.
    u = np.clip(u, -1.0, 1.0) * p.u_max_m_per_myr
    # The cratonic floor applies to ground that is rising, not to ground that is dropping.
    u = np.where(u >= 0.0, np.maximum(u, p.craton_floor_m_per_myr), u)

    if contrast_cap is not None:
        # Bound the ratio across RISING ground only. Applying the floor to everything would
        # lift subsiding grabens back out of the ground.
        rising = u > 0.0
        if rising.any():
            u[rising] = np.maximum(u[rising], u[rising].max() / contrast_cap)

    u[~land_mask] = 0.0  # ocean is base level
    return u.astype(np.float32)


def _blended_uplift(inf: Influence, is_continental, land_mask, p: PlateParams, sink):
    """`derive_uplift` from averaged boundaries: the same shapes, all of them at once."""
    d = inf.dist_km.astype(np.float64)
    belt = inf.collision * np.exp(-d / p.orogen_decay_km)
    arc = 0.6 * inf.arc * np.exp(-((d - p.arc_offset_km) / p.arc_width_km) ** 2)
    shoulder = np.exp(-((d - p.rift_shoulder_km) / p.rift_shoulder_km) ** 2)
    graben = np.exp(-(d / (0.5 * p.rift_shoulder_km)) ** 2)
    u = np.where(is_continental,
                 belt + arc - p.foreland_share * sink
                 + inf.opening * (0.45 * shoulder - 0.35 * graben), 0.0)
    u += 0.12 * inf.sliding * np.exp(-d / p.transform_decay_km)
    u = np.clip(u, -1.0, 1.0) * p.u_max_m_per_myr + p.craton_floor_m_per_myr
    u = np.minimum(u, p.u_max_m_per_myr)
    u[~np.asarray(land_mask, dtype=bool)] = 0.0  # ocean is base level
    return u.astype(np.float32)


def classify_margins(grid, land_mask, plates: Plates, active_within_km=None):
    """Coastal cells tagged passive or active by the nearest boundary type.

    Exported alongside the fields so anything drawing coasts can use it: an active margin
    puts mountains within tens of km of the water, a passive one gets a wide shelf and low
    coastal relief. Nothing in this pipeline consumes it yet -- shelf width, deltas versus
    plunging river mouths, and fjords versus barrier islands are all downstream of a renderer
    that does not exist. It ships because it is nearly free to compute here and impossible to
    recover later.

    `active_within_km` defaults to a fraction of the sphere, not the old fixed 400 km, which
    on this world was larger than the whole uplift reach and so never excluded anything.
    """
    nbr = grid.neighbours
    coastal = np.zeros(land_mask.shape[0], dtype=bool)
    for s in range(nbr.shape[1]):
        j = nbr[:, s]
        ok = j >= 0
        coastal[ok] |= land_mask[ok] & ~land_mask[j[ok]]

    out = np.full(land_mask.shape[0], INLAND, dtype=np.uint8)
    src = plates.nearest_boundary
    near_type = np.zeros(land_mask.shape[0], dtype=np.uint8)
    near_type[src >= 0] = plates.boundary_type[src[src >= 0]]
    near_active = (near_type == CONVERGENT) | (near_type == TRANSFORM)
    if active_within_km is None:
        active_within_km = ACTIVE_MARGIN_R * (plates.radius_km or grid.radius_km)
    close = plates.boundary_dist_km <= active_within_km

    out[coastal] = PASSIVE
    out[coastal & near_active & close] = ACTIVE
    return out
