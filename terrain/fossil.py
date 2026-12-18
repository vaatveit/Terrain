"""A fossil plate epoch: where the belts and rifts of an older world ran.

The model has one snapshot of plates, and much of a continent's geology is older than any
snapshot. Most granite, most metamorphic rock and most ore stand in belts whose plates have
long since stopped, and cratons are what neither those belts nor the present ones reached.

So a second, unrelated set of plates is laid over the same continents, as if from some
300 Myr ago, and only its traces are kept: how far each cell is from an old collision or
subduction belt, which side of it carried the arc, how far from an old rift, and which
ground no boundary of either set came near. IT MOVES NO GROUND. Mountains that old are worn
down, and letting them rise here would double the relief the model is calibrated on.

What it leaves out: the continents did not move or grow between the epochs, and there is one
old epoch where Earth has had several.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from terrain import plates
from terrain.stage1 import area_quantile

SEED_OFFSET = 7919
"""Added to the world seed to draw the old plates."""

CRATON_FRACTION = 0.30
"""Share of continental crust that is craton; `minerals.MineralParams.craton_fraction`."""


@dataclasses.dataclass
class FossilEpoch:
    belt_dist_km: np.ndarray    # (N,) f32 to the nearest old convergent boundary on continental crust; 1e30 beyond reach
    subduction: np.ndarray      # (N,) f32, of that boundary, as in plates.Convergence
    overriding: np.ndarray      # (N,) bool, likewise
    rift_dist_km: np.ndarray    # (N,) f32 to the nearest old divergent boundary on continental crust
    craton: np.ndarray          # (N,) bool
    quiet_km: np.ndarray        # (N,) f32 to the nearest closing or opening boundary of either epoch
    # The two weights of `plates.Convergence.weights`, each (N,) f32, averaged over the old
    # belt near a cell. None unless `PlateParams.blend_km` is set, and then they stand in
    # for `subduction` and `overriding`: those are copied from the one nearest cell of the
    # belt, and jump along a straight line wherever which cell that is changes. Rock took
    # its class from them, and changed 4 to 5.5 times as often on those lines as beside them.
    collision: np.ndarray = None
    arc: np.ndarray = None


def fossil_epoch(grid, is_continental, present: plates.Plates,
                 params: plates.PlateParams = None, seed: int = 0,
                 craton_fraction: float = CRATON_FRACTION) -> FossilEpoch:
    """Draw the old plates and keep their traces on today's continents."""
    p = params or plates.PlateParams()
    n = grid.cell_count
    cont = np.asarray(is_continental, dtype=bool)
    old = plates.build_plates(grid, p, seed + SEED_OFFSET)
    reach = plates.UPLIFT_REACH_R * grid.radius_km

    def distance(sources, max_km):
        dist = np.empty(n, dtype=np.float32)
        source = np.empty(n, dtype=np.int32)
        plates.boundary_distance(sources, grid.xyz, grid.radius_km, dist, source, max_km)
        return dist, source

    # Where a present belt runs along an old one, the present one has overprinted it.
    to_present, _ = distance(present.boundary_type == plates.CONVERGENT, reach)
    kept = cont & (to_present > p.for_radius(grid.radius_km).orogen_decay_km)
    belt_dist, belt = distance(kept & (old.boundary_type == plates.CONVERGENT), reach)
    rift_dist, _ = distance(kept & (old.boundary_type == plates.DIVERGENT), reach)

    conv = plates.convergence(grid, old, cont, p)
    reached = belt >= 0
    subduction = np.where(reached, conv.subduction[np.maximum(belt, 0)], 0.0)

    moving = (plates.CONVERGENT, plates.DIVERGENT)
    # Uncapped: the plates' own distance stops at the uplift reach, and the ground past it
    # is exactly the ground to be ranked here.
    quiet, _ = distance(np.isin(present.boundary_type, moving)
                        | np.isin(old.boundary_type, moving), np.inf)
    craton = np.zeros(n, dtype=bool)
    if cont.any():
        craton = cont & (quiet > area_quantile(quiet[cont], grid.area[cont],
                                               1.0 - craton_fraction))
    collision = arc = None
    if p.blend_km > 0.0:
        b = np.flatnonzero(kept & (old.boundary_type == plates.CONVERGENT))
        s = conv.subduction[b].astype(np.float64)
        mean, upper = plates.blend_boundary(
            grid, old.plate_id, b, plates.upper_plate(grid, old, conv, b), [s], [s], p,
            grid.radius_km, cells=cont & reached)
        # `Convergence.weights`: 1 - 0.6 s on the upper plate, 1 - s on the lower.
        collision = np.where(cont & reached, 1.0 - mean + 0.4 * upper, 1.0).astype(np.float32)
        arc = upper
    return FossilEpoch(belt_dist_km=belt_dist, subduction=subduction.astype(np.float32),
                       overriding=conv.overriding & reached, rift_dist_km=rift_dist,
                       craton=craton, quiet_km=quiet, collision=collision, arc=arc)
