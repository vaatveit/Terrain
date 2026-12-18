"""Rock type at the surface, and how fast rivers cut it.

Eight classes, placed by the process that makes each: arcs lay down volcanic rock, belts
metamorphic rock and granite, old quiet continent is shield, sinking ground fills with
sediment, warm shallow seas leave carbonate, and a closed ocean leaves slivers of its floor.
Each takes a set share of the land, the shares of a published map of the world's surface
rocks (mineral-plan.md, addition 6), by ranking the ground on how strongly its process
worked there. The shares are ceilings. A world short of arcs or forelands falls short of
those classes and the rest is plain clastic sediment, as it is on Earth's platforms.

ERODIBILITY is judgement. That loose fill cuts fastest and shield slowest is well known; the
spread measured on Earth is orders of magnitude, and here it is kept to about fourfold so
that the relief the model is calibrated on survives.

LIMITS. This is a map of the surface with nothing under it. Beds do not dip, so there are no
cuestas or hogbacks, and erosion never uncovers a different rock below. It is drawn before
erosion runs, on the Stage 1 surface, because erosion needs it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from terrain import flow, noise, plates
from terrain.grid import R_WORLD_KM

WATER = 0
SHIELD = 1
METAMORPHIC = 2
GRANITE = 3
VOLCANIC = 4
CARBONATE = 5
CLASTIC = 6
BASIN_FILL = 7
OPHIOLITE = 8

NAMES = {
    WATER: "water", SHIELD: "shield", METAMORPHIC: "metamorphic", GRANITE: "granite",
    VOLCANIC: "volcanic", CARBONATE: "carbonate", CLASTIC: "clastic sediment",
    BASIN_FILL: "basin fill", OPHIOLITE: "ophiolite",
}

# Roughly the conventions of a geological map: pinks and reds for what cooled from melt,
# blue for limestone, yellows for what rivers laid down.
COLOURS = {
    WATER: (0.06, 0.16, 0.34), SHIELD: (0.86, 0.52, 0.62), METAMORPHIC: (0.58, 0.46, 0.66),
    GRANITE: (0.90, 0.30, 0.32), VOLCANIC: (0.42, 0.20, 0.20), CARBONATE: (0.38, 0.66, 0.86),
    CLASTIC: (0.82, 0.74, 0.48), BASIN_FILL: (0.98, 0.94, 0.62), OPHIOLITE: (0.16, 0.48, 0.32),
}


@dataclasses.dataclass
class LithologyParams:
    # Share of land each class may take. The rest is clastic.
    shares: dict = dataclasses.field(default_factory=lambda: {
        OPHIOLITE: 0.010, VOLCANIC: 0.067, METAMORPHIC: 0.041, GRANITE: 0.074,
        SHIELD: 0.115, CARBONATE: 0.152, BASIN_FILL: 0.155})
    # River incision relative to the mean rock. JUDGEMENT, see the module docstring.
    erodibility: dict = dataclasses.field(default_factory=lambda: {
        OPHIOLITE: 0.9, VOLCANIC: 1.0, METAMORPHIC: 0.8, GRANITE: 0.7, SHIELD: 0.6,
        CARBONATE: 0.8, BASIN_FILL: 2.5, CLASTIC: 1.5})
    # Ocean floor is caught up within this of a suture. World-scale, 50 km on Earth.
    suture_km: float = 0.5
    # Limestone forms in warm water: full below the first latitude, none past the second,
    # both as of `carbonate_age_myr` ago.
    carbonate_lat: tuple = (35.0, 50.0)
    carbonate_age_myr: float = 100.0
    # Ground sinking faster than this, m/Myr, buries its limestone.
    carbonate_max_sinking: float = 3.0
    # A process weaker than this leaves no mark. Distances decay, they never reach zero.
    least_score: float = 0.05
    # How ragged the edges of a province are: noise on the scores, as a share of them.
    raggedness: float = 0.3
    raggedness_frequency: float = 12.0


def build(grid, crust, fossil, params: LithologyParams = None, seed: int = 0,
          plate_params: plates.PlateParams = None):
    """(N,) uint8 rock code per cell, from a `stage1.TectonicCrust` and its fossil epoch."""
    p = params or LithologyParams()
    pl = crust.plates
    pp = (plate_params or plates.PlateParams()).for_radius(grid.radius_km)
    suture_km = p.suture_km * grid.radius_km / R_WORLD_KM
    n = grid.cell_count
    land = np.asarray(crust.land_mask, dtype=bool)
    ground = land & np.asarray(crust.is_continental, dtype=bool)

    near_type, strength = plates.boundary_strength(pl, pp)
    strength = np.where(near_type == plates.CONVERGENT, strength, 0.0)
    d = pl.boundary_dist_km.astype(np.float64)
    old_d = np.minimum(fossil.belt_dist_km.astype(np.float64), 1e6)   # 1e30 is out of reach
    old = plates.Convergence(fossil.subduction, fossil.overriding)

    def belt(dist, collision):
        return collision * np.exp(-dist / pp.orogen_decay_km)

    def arc_band(dist, arc):
        return arc * np.exp(-((dist - pp.arc_offset_km) / pp.arc_width_km) ** 2)

    def suture(dist, subduction):
        return subduction * np.clip(1.0 - dist / suture_km, 0.0, 1.0)

    old_collision, old_arc = old.weights()
    if getattr(fossil, "collision", None) is not None:   # Earth size: averaged along the belt
        old_collision, old_arc = fossil.collision, fossil.arc
    inf = getattr(crust, "influence", None)
    if inf is None:
        collision, arc = crust.convergence.weights()
        axis, volcanic = strength * belt(d, collision), strength * arc_band(d, arc)
    else:                                       # Earth size: the averages uplift was made from
        near = inf.dist_km.astype(np.float64)
        axis, volcanic = belt(near, inf.collision), arc_band(near, inf.arc)

    # Low ground joined to the sea: `filled` is the lowest level at which water coming in
    # from the coast would reach a cell.
    filled = flow.route(crust.elevation, grid.neighbours, grid.arc_dist, grid.area, ~land,
                        metrics=False, slope=False).filled.astype(np.float64)
    typical = max(float(np.median(filled[land])), 1.0) if land.any() else 1.0
    past = np.abs(plates.paleolatitude(grid.xyz, pl, p.carbonate_age_myr))
    warm = np.clip((p.carbonate_lat[1] - past) / (p.carbonate_lat[1] - p.carbonate_lat[0]),
                   0.0, 1.0)
    uplift = np.asarray(crust.uplift, dtype=np.float64)
    flooded = warm / (1.0 + np.maximum(filled, 0.0) / typical)

    if inf is None:
        caught = np.minimum(strength, 1.0) * suture(d, crust.convergence.subduction)
        old_caught = suture(old_d, fossil.subduction)
    else:
        # The same, averaged over the boundary near a cell, read from where uplift read it.
        b = np.flatnonzero(pl.boundary_type == plates.CONVERGENT)
        todo = ground & (near < suture_km)
        rate = np.clip(np.abs(pl.boundary_stress[b].astype(np.float64))
                       / pp.full_uplift_rate_mm_per_yr, 0.0, 1.0)
        q, _ = plates.reading_points(grid, pl, pp, seed, np.flatnonzero(todo))
        went_down, = plates.blend_boundary(
            grid, pl.plate_id, b, np.full(b.size, -1), [rate * crust.convergence.subduction[b]],
            np.zeros((0, b.size)), pp, grid.radius_km, cells=todo, q=q)
        caught = went_down * np.clip(1.0 - near / suture_km, 0.0, 1.0)
        # `fossil.collision` is 1 - s + 0.4 x `fossil.arc`, s the old belt's subduction.
        old_caught = suture(old_d, 1.0 - old_collision + 0.4 * old_arc)
    scores = {
        OPHIOLITE: np.maximum(caught, old_caught),
        VOLCANIC: volcanic,
        METAMORPHIC: axis,
        GRANITE: np.maximum(axis, np.maximum(arc_band(old_d, old_arc),
                                             belt(old_d, old_collision))),
        # How far inside its craton, against the deepest there is.
        SHIELD: np.where(fossil.craton, fossil.quiet_km / max(float(fossil.quiet_km.max()), 1e-9),
                         0.0),
        CARBONATE: np.where(uplift > -p.carbonate_max_sinking, flooded, 0.0),
        BASIN_FILL: np.maximum(-uplift, 0.0) / pp.u_max_m_per_myr,
    }
    least = {BASIN_FILL: 0.0, SHIELD: 0.0, CARBONATE: 0.0}

    ragged = np.empty(n, dtype=np.float64)
    noise.fbm(np.ascontiguousarray(grid.xyz), noise.permutation(noise.sub_seed("rock", seed)),
              noise.GRAD3, 3, p.raggedness_frequency, 2.0, 0.5, ragged)
    ragged = 1.0 + p.raggedness * np.clip(ragged, -1.0, 1.0)

    area = grid.area.astype(np.float64)
    land_area = area[land].sum()
    rock = np.where(land, CLASTIC, WATER).astype(np.uint8)
    free = ground.copy()
    for code, share in p.shares.items():
        score = scores[code]
        took = _strongest(np.where(free & (score > least.get(code, p.least_score)),
                                   score * ragged, 0.0), area, share * land_area)
        rock[took] = code
        free[took] = False
    return rock


def _strongest(score, area, total):
    """Cells of the highest scores whose area comes to `total`, or all that score at all."""
    cells = np.flatnonzero(score > 0.0)
    cells = cells[np.argsort(-score[cells], kind="stable")]
    return cells[np.cumsum(area[cells]) <= total]


def relabel_sediment(rock, sediment_m, min_m=10.0):
    """`rock`, with ground that erosion buried under `min_m` or more marked BASIN_FILL."""
    buried = (np.asarray(sediment_m) >= min_m) & (np.asarray(rock) != WATER)
    return np.where(buried, BASIN_FILL, rock).astype(np.uint8)


def erodibility(rock, area, land, params: LithologyParams = None):
    """(N,) f64 multiplier on `LemParams.K`, with a geometric mean of 1 over the land."""
    p = params or LithologyParams()
    table = np.ones(max(NAMES) + 1)
    for code, k in p.erodibility.items():
        table[code] = k
    k = table[np.asarray(rock)]
    land = np.asarray(land, dtype=bool)
    if land.any():
        k = k / np.exp(np.average(np.log(k[land]), weights=np.asarray(area)[land]))
    return np.where(land, k, 1.0)
