"""Feasibility spike: what does the world look like if the sphere is Earth-sized?

Runs the pipeline from tectonics to hydrology on one seed in up to four versions and prints
the numbers behind earth-radius.md:

    today       64.9 km sphere, shipped parameters
    untouched   Earth radius, shipped parameters
    thin-crust  Earth radius, retuned except the five crust values
    retuned     Earth radius, everything retuned

`retuned` fails `climate.MIN_ANCHOR_RATIO` on its first climate solve, because the thicker
crust starts the land off as a high plateau. This spike waives the check for that one solve
and restores it for the rest. That is a way to get a measurement, not a fix.
`--rain-check` measures which value trips it.

Amplification, biomes, minerals and export are not run. Each n=785 world takes about half an
hour. Small n misleads here (see earth-radius.md), so use it only to check the script runs.

Run:  .venv\\Scripts\\python.exe spikes\\earth_radius.py
      .venv\\Scripts\\python.exe spikes\\earth_radius.py --n 96 --worlds today retuned
      .venv\\Scripts\\python.exe spikes\\earth_radius.py --rain-check
"""

import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from terrain import (  # noqa: E402
    climate, coupled, flow, glacial, hydrology, metrics, plates, stage1, stage2,
)
from terrain.grid import (  # noqa: E402
    R_EARTH_KM, Grid, build_goldberg, radius_for_cell_km,
)

WORLDS = ("today", "untouched", "thin-crust", "retuned")
PASSES, STEPS_PER_PASS = 3, 200

# Earth-radius values. All predate commit b51bf30 except `max_subsidence_m`, which did not
# exist then and is a guess. `K` was set with rivers that only cut, so deposition is off.
#
# The numbers in earth-radius.md were measured at commits up to 1056f0c. Uplift, climate, ice and
# lakes have changed since, and the sinking limit now covers the whole run instead of
# starting again each pass, so this does not reproduce them.
CRUST_THICKNESS = dict(t_continental_km=35.0, t_oceanic_km=7.0, relief_km=3.0)
BOUNDARY_THICKNESS = dict(convergent_thickening_km=15.0, divergent_thinning_km=8.0)
UPLIFT = dict(u_max_m_per_myr=1200.0, craton_floor_m_per_myr=20.0)
LEM = dict(K=3.7e-6, D=0.05, G=0.0, max_subsidence_m=1500.0)
GLACIAL = dict(K=2e-2, slope_baseline_km=120.0, min_flux_km3_per_yr=1e-2,
               max_incision_per_step_m=25.0)
HYDROLOGY = dict(endorheic_margin_m=5.0, channel_threshold_km3_per_yr=0.5,
                 min_lake_area_km2=400.0)
MIN_ISLAND_AREA_KM2 = 1000.0


def load_grid(n, earth):
    """The shipped grid at `n`, stretched to Earth radius if `earth`."""
    cached = ROOT / "data" / f"grid_n{n}_r{radius_for_cell_km(n) * 1000:.0f}m.npz"
    g = Grid.load(cached) if cached.exists() else build_goldberg(n)
    if not earth:
        return g
    f = R_EARTH_KM / g.radius_km
    return dataclasses.replace(
        g, radius_km=R_EARTH_KM,
        arc_dist=(g.arc_dist * f).astype(g.arc_dist.dtype),
        edge_len=(g.edge_len * f).astype(g.edge_len.dtype),
        area=(g.area * f * f).astype(g.area.dtype))


def parameters(world):
    """(crust, plates, lem, climate, glacial, hydrology) parameters for one world."""
    if world in ("today", "untouched"):
        return (stage1.CrustParams(), plates.PlateParams(), stage2.LemParams(),
                climate.ClimateParams(), glacial.GlacialParams(), hydrology.HydrologyParams())
    thick = world == "retuned"
    return (stage1.CrustParams(min_island_area_km2=MIN_ISLAND_AREA_KM2,
                               **(CRUST_THICKNESS if thick else {})),
            plates.PlateParams(**UPLIFT, **(BOUNDARY_THICKNESS if thick else {})),
            stage2.LemParams(**LEM),
            climate.ClimateParams(),
            glacial.GlacialParams(**GLACIAL),
            hydrology.HydrologyParams(**HYDROLOGY))


class FirstSolveUnchecked:
    """Waive the rainfall check on the first `compute_seasons` call inside the block."""

    def __enter__(self):
        self.solve, self.limit = climate.compute_seasons, climate.MIN_ANCHOR_RATIO
        first = True

        def wrapped(*args, **kwargs):
            nonlocal first
            climate.MIN_ANCHOR_RATIO, first = (0.0 if first else self.limit), False
            try:
                return self.solve(*args, **kwargs)
            finally:
                climate.MIN_ANCHOR_RATIO = self.limit

        climate.compute_seasons = wrapped

    def __exit__(self, *exc):
        climate.compute_seasons, climate.MIN_ANCHOR_RATIO = self.solve, self.limit


def local_maxima(z, neighbours):
    top = np.ones(len(z), bool)
    for slot in range(neighbours.shape[1]):
        j = neighbours[:, slot]
        ok = j >= 0
        top[ok] &= z[ok] > z[j[ok]]
    return top


def run_world(world, n, seed):
    """Generate one world and return the numbers earth-radius.md quotes."""
    start = time.time()
    g = load_grid(n, earth=world != "today")
    crust_p, plate_p, lem_p, clim_p, glac_p, hydro_p = parameters(world)

    crust = stage1.generate_crust_tectonic(g, crust_p, plate_params=plate_p, seed=seed)
    ocean = ~crust.land_mask

    def erode():
        return coupled.run(g, crust.elevation, crust.uplift, ocean, lem=lem_p, clim=clim_p,
                           passes=PASSES, steps_per_pass=STEPS_PER_PASS, verbose=True)

    if world == "retuned":
        with FirstSolveUnchecked():
            res = erode()
    else:
        res = erode()

    z = glacial.erode(g, res.elevation, res.climate.temperature_season,
                      res.climate.precipitation_season, ocean, glac_p).elevation
    land = stage1.reflood(z, np.ascontiguousarray(g.neighbours), g.area,
                          np.empty(g.cell_count, np.int32), np.empty(g.cell_count, np.int32))
    ocean = ~land
    q = coupled.routed_discharge(g, z, res.discharge_weight, ocean)
    clim = climate.compute_seasons(g, z, land, clim_p, discharge=q)
    hyd = hydrology.analyse(g, z, ocean, clim.precipitation_mm, clim.temperature_c, hydro_p)
    route = flow.route(z, g.neighbours, g.arc_dist, g.area, ocean)
    report = metrics.report(z, g.neighbours, g.arc_dist, g.area, is_sink=ocean,
                            channel_threshold_km2=float(np.median(g.area) * 40), label=world)

    zl, area, width = z[land], g.area[land], hyd.river_width_m
    mean = float(np.average(zl, weights=area))
    cell_km = float(g.arc_dist[g.neighbours >= 0].mean())
    return {
        "cell spacing, km": cell_km,
        "highest peak, m": float(zl.max()),
        "mean land height, m": mean,
        "median land height, m": float(np.median(zl)),
        "land height std, m": float(np.sqrt(np.average((zl - mean) ** 2, weights=area))),
        "land below 100 m, %": float(100 * (zl < 100).mean()),
        "median slope, deg": math.degrees(math.atan(float(np.median(route.slope[land])))),
        "peak / radius, %": float(zl.max()) / 10 / g.radius_km,
        "mean ocean depth, m": -float(np.average(z[ocean], weights=g.area[ocean])),
        "land cells with a river, %": float(100 * (width[land] > 0).mean()),
        "median river width, m": float(np.median(width[width > 0])),
        "widest river, m": float(width.max()),
        "widest river, cells": float(width.max()) / 1000 / cell_km,
        "largest discharge, km3/yr": float(hyd.discharge.max()),
        "largest basin, km2": float(route.acc[land].max()),
        "lakes": len(hyd.lakes),
        "lake share of land, %": float(100 * g.area[hyd.lake_mask].sum() / area.sum()),
        "local maxima, % of land": float(100 * local_maxima(z, g.neighbours)[land].mean()),
        "median drainage, cells": float(np.median(route.acc[land] / area)),
        "theta per basin": float(report["basin_theta_median"]),
        "seconds": time.time() - start,
    }


def rain_check(n, seed):
    """Median / mean land rainfall at Earth radius, with and without the thicker crust."""
    g = load_grid(n, earth=True)
    limit, climate.MIN_ANCHOR_RATIO = climate.MIN_ANCHOR_RATIO, 0.0   # measure, don't raise
    try:
        print(f"median / mean land rainfall at Earth radius (the check needs {limit:.0%})")
        for label, world, lem in (("today's crust", "untouched", stage2.LemParams()),
                                  ("retuned crust", "retuned", stage2.LemParams(**LEM))):
            crust_p, plate_p, *_ = parameters(world)
            crust_p = dataclasses.replace(crust_p, min_island_area_km2=MIN_ISLAND_AREA_KM2)
            crust = stage1.generate_crust_tectonic(g, crust_p, plate_params=plate_p, seed=seed)
            land = crust.land_mask

            def ratio(z, params, discharge=None):
                p = climate.compute_seasons(g, z, land, params,
                                            discharge=discharge).precipitation_mm
                mean = np.average(p[land], weights=g.area[land])
                return float(climate._area_median(p, g.area, land) / mean), p

            r, p = ratio(crust.elevation, climate.ClimateParams())
            print(f"  {label}: first solve, before erosion          {r:.4f}", flush=True)
            weight = coupled.discharge_weight(g.area, p, land)
            z = stage2.evolve(g, crust.elevation, crust.uplift, ~land, lem, n_steps=60,
                              discharge_weight=weight).elevation
            q = coupled.routed_discharge(g, z, weight, ~land)
            r, _ = ratio(z, climate.ClimateParams(), q)
            print(f"  {label}: after 60 steps, with rivers         {r:.4f}", flush=True)
    finally:
        climate.MIN_ANCHOR_RATIO = limit


def main():
    ap = argparse.ArgumentParser(description="Compare today's world with an Earth-sized one.")
    ap.add_argument("--n", type=int, default=785)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worlds", nargs="+", choices=WORLDS, default=list(WORLDS))
    ap.add_argument("--rain-check", action="store_true",
                    help="measure which values trip the rainfall check, and stop")
    ap.add_argument("--json", type=pathlib.Path, help="also write the results here")
    args = ap.parse_args()

    if args.rain_check:
        rain_check(args.n, args.seed)
        return

    results = {}
    for world in args.worlds:
        print(f"--- {world}", flush=True)
        results[world] = run_world(world, args.n, args.seed)
        if args.json:   # after each world, so a late failure does not lose the earlier ones
            args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"\nn={args.n} seed={args.seed}")
    print(f"{'':28s}" + "".join(f"{w:>13s}" for w in results))
    for key in next(iter(results.values())):
        print(f"{key:28s}" + "".join(f"{r[key]:13.5g}" for r in results.values()))


if __name__ == "__main__":
    main()
