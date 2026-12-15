"""Feasibility spike: simulate one Earth-size landmass at 1 km and summarise it per 10 km cell.

A 10 km cell is too coarse to hold a valley, so its shares of valley floor, slope, high
ground and climate zones have to come from something finer. This takes the `retuned` world
from spikes/earth_radius.py, cuts out one landmass, erodes it again on a flat patch of small
hexagons, and counts what lands inside each 10 km cell. The numbers are in earth-radius.md,
"A pilot at 1 km".

A whole landmass, because the sea is then the only edge and no river is cut. Uplift and the
starting crust are interpolated from the 10 km world, and so is climate, with temperature
moved to each small cell's own height. Nothing feeds back to the 10 km world. Ice is not run.

The first run generates the 10 km world and keeps it in data/. That takes about 25 minutes
at n=785; after it, a small landmass takes about a minute.

The slope exponent is 2, in the 10 km world as well as here. At 1, slope is proportional to
uplift, so plains rising at 20 m/Myr beside mountains rising at 1,200 come out nearly flat.
Each exponent gets its own saved 10 km world, because one eroded at another exponent stands at
other heights and the 1 km run would not match it.

`K` depends on cell size and means something different for each exponent, so change them
together. At 1 km, 3.2e-8 keeps the pilot landmass's mountains at their 10 km height with
exponent 2, and 5.5e-6 does with exponent 1.

Run:  .venv\\Scripts\\python.exe spikes\\region_1km.py --list
      .venv\\Scripts\\python.exe spikes\\region_1km.py
      .venv\\Scripts\\python.exe spikes\\region_1km.py --landmass 83 --km 2
      .venv\\Scripts\\python.exe spikes\\region_1km.py --exponent 1 --K 5.5e-6
      .venv\\Scripts\\python.exe spikes\\region_1km.py --map pilot.png
"""

import argparse
import dataclasses
import pathlib
import sys
import time

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spikes import earth_radius as er  # noqa: E402
from terrain import climate, coupled, flow, glacial, koppen, stage1, stage2  # noqa: E402
from terrain.grid import R_EARTH_KM, Grid  # noqa: E402

LAPSE_C_PER_M = climate.ClimateParams().lapse_rate_c_per_km / 1000.0
PAD_KM = 30.0               # sea kept around the landmass
CHANNEL_KM2 = 25.0          # drainage that makes a cell a channel, for heights above one
FLOOR_M = 30.0              # height above the channel that still counts as valley floor
SLOPED_DEG, STEEP_DEG = 2.0, 10.0
CONCAVITY = 0.45            # m/n, as in the 10 km world
SLOPE_EXPONENT = 2.0        # n; at 1 the plains come out nearly flat
LANDFORMS = ("valley floor", "sloped", "high ground")
ZONES = [koppen.NAMES[i].split()[0] for i in range(len(koppen.NAMES))]


# --- the 10 km world ------------------------------------------------------------------

def build_world(g, seed, exponent=1.0):
    """`earth_radius.run_world("retuned")`, keeping fields instead of statistics.

    At another slope exponent, `K` is set so ground rising at `u_max` keeps its steady slope.
    """
    crust_p, plate_p, lem_p, clim_p, glac_p, _ = er.parameters("retuned")
    if exponent != 1.0:
        u_max = plate_p.u_max_m_per_myr / 1e6
        lem_p = dataclasses.replace(lem_p, n=exponent, m=CONCAVITY * exponent,
                                    K=lem_p.K ** exponent * u_max ** (1.0 - exponent))
    crust = stage1.generate_crust_tectonic(g, crust_p, plate_params=plate_p, seed=seed)
    ocean = ~crust.land_mask
    with er.FirstSolveUnchecked():
        res = coupled.run(g, crust.elevation, crust.uplift, ocean, lem=lem_p, clim=clim_p,
                          passes=er.PASSES, steps_per_pass=er.STEPS_PER_PASS, verbose=True)
    z = glacial.erode(g, res.elevation, res.climate.temperature_season,
                      res.climate.precipitation_season, ocean, glac_p).elevation
    label = np.empty(g.cell_count, np.int32)
    stack = np.empty(g.cell_count, np.int32)
    nbr = np.ascontiguousarray(g.neighbours)
    land = stage1.reflood(z, nbr, g.area, label, stack)
    q = coupled.routed_discharge(g, z, res.discharge_weight, ~land)
    clim = climate.compute_seasons(g, z, land, clim_p, discharge=q)
    stage1.label_components(crust.land_mask, nbr, label, stack)
    return dict(
        crust=crust.elevation, uplift=crust.uplift, crust_land=crust.land_mask,
        landmass=label, z=z, land=land,
        temperature_season=clim.temperature_season,
        precipitation_season=clim.precipitation_season,
        precipitation_mm=clim.precipitation_mm,
        # How much faster or slower than average each cell erodes for its rainfall.
        wetness=coupled.discharge_weight(g.area, clim.precipitation_mm, crust.land_mask)
        / g.area)


def load_world(n, seed, exponent):
    g = er.load_grid(n, earth=True)
    tag = "" if exponent == 1.0 else f"_n{exponent:g}"
    path = ROOT / "data" / f"earth_retuned{tag}_n{n}_s{seed}.npz"
    if not path.exists():
        print(f"generating the 10 km world (n={n}, seed={seed}, exponent {exponent:g})",
              flush=True)
        path.parent.mkdir(exist_ok=True)
        np.savez(path, **build_world(g, seed, exponent))
    with np.load(path) as d:
        return g, {k: d[k] for k in d.files}


# --- one landmass on small cells ------------------------------------------------------

class Region:
    """Hexagons `km` apart over one landmass, on a Lambert equal-area plane at its centre."""

    def __init__(self, g, world, landmass, km):
        self.coarse, self.world, self.km = g, world, km
        self.members = (world["landmass"] == landmass) & world["crust_land"]
        if not self.members.any():
            sys.exit(f"no landmass {landmass}; see --list")

        up = g.xyz[self.members].mean(0)
        up /= np.linalg.norm(up)
        east = np.cross([0.0, 0.0, 1.0], up)
        east /= np.linalg.norm(east)
        self.axes = up, east, np.cross(up, east)

        reach = np.arccos(np.clip(g.xyz[self.members] @ up, -1, 1)).max() * R_EARTH_KM + PAD_KM
        self.near = np.flatnonzero(g.xyz @ up > np.cos((1.5 * reach + 60.0) / R_EARTH_KM))
        self.near_xy = self.project(g.xyz[self.near])
        self.triangles = Delaunay(self.near_xy)

        self._lay_hexagons(self.project(g.xyz[self.members]))
        self.land = self.interpolate(self.members.astype(float)) > 0.5
        self.parent = self.near[cKDTree(self.near_xy).query(self.xy)[1]]

    def project(self, xyz):
        up, east, north = self.axes
        k = np.sqrt(2.0 / (1.0 + xyz @ up))
        return R_EARTH_KM * np.stack([k * (xyz @ east), k * (xyz @ north)], 1)

    def _lay_hexagons(self, outline):
        km, row_km = self.km, self.km * np.sqrt(3.0) / 2.0
        low, high = outline.min(0) - PAD_KM, outline.max(0) + PAD_KM
        nx, ny = (int((high[0] - low[0]) / km) + 1, int((high[1] - low[1]) / row_km) + 1)
        row, col = np.mgrid[0:ny, 0:nx]
        odd = (row & 1).astype(bool)                 # odd rows sit half a cell to the east
        self.shape = ny, nx
        self.xy = np.stack([(low[0] + (col + 0.5 * odd) * km).ravel(),
                            (low[1] + row * row_km).ravel()], 1)

        n = nx * ny
        nbr = np.full((ny, nx, 6), -1, np.int32)
        steps = ((1, 1, 0), (0, 1, 1), (-1, 0, 1), (-1, -1, 0), (-1, 0, -1), (0, 1, -1))
        for slot, (even_dx, odd_dx, dy) in enumerate(steps):
            c, r = col + np.where(odd, odd_dx, even_dx), row + dy
            ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
            nbr[..., slot] = np.where(ok, r * nx + c, -1)

        # Back onto the sphere: latitude is needed for the Koppen rules.
        up, east, north = self.axes
        rho = np.hypot(*self.xy.T)
        angle = 2.0 * np.arcsin(rho / 2.0 / R_EARTH_KM)
        k = np.divide(np.sin(angle), rho, out=np.zeros(n), where=rho > 0)
        xyz = (np.cos(angle)[:, None] * up + (k * self.xy[:, 0])[:, None] * east
               + (k * self.xy[:, 1])[:, None] * north)

        def everywhere(value):
            return np.full((n, 6), value, np.float32)

        self.grid = Grid(
            n=0, radius_km=R_EARTH_KM, xyz=xyz,
            lat=np.degrees(np.arcsin(xyz[:, 2])).astype(np.float32),
            lon=np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])).astype(np.float32),
            neighbours=nbr.reshape(n, 6), arc_dist=everywhere(km),
            edge_len=everywhere(km / np.sqrt(3.0)),
            area=np.full(n, km * row_km, np.float32))

    def interpolate(self, field):
        """A 10 km field at every small cell, linear between 10 km cell centres."""
        values = np.asarray(field, float)[self.near]
        return LinearNDInterpolator(self.triangles, values, fill_value=0.0)(self.xy)

    def erode(self, K, steps, exponent=SLOPE_EXPONENT):
        w, on_land = self.world, self.world["crust_land"]
        lem = stage2.LemParams(**{**er.LEM, "K": K, "n": exponent, "m": CONCAVITY * exponent})
        # Up to 1 m of roughness, or the smooth interpolated surface drains in straight lines.
        rough = np.random.default_rng(0).uniform(0, 1, len(self.land))
        z0 = np.where(self.land, np.maximum(self.interpolate(w["crust"]), 1.0) + rough, -100.0)
        craton = er.UPLIFT["craton_floor_m_per_myr"]
        uplift = np.where(self.land,
                          self.interpolate(np.where(on_land, w["uplift"], craton)), 0.0)
        wet = np.where(self.land, self.interpolate(np.where(on_land, w["wetness"], 1.0)), 1.0)
        weight = self.grid.area * np.maximum(wet, coupled.DISCHARGE_FLOOR)
        return stage2.evolve(self.grid, z0.astype(np.float32), uplift.astype(np.float32),
                             ~self.land, lem, n_steps=steps,
                             discharge_weight=weight.astype(np.float32))

    # --- what is in each 10 km cell ---

    def landforms(self, z):
        """(by slope, by position, slope in degrees): codes index LANDFORMS.

        By slope: anything past SLOPED_DEG is sloped, and the rest is split by height above
        the channel it drains to. That calls nearly all mountain land sloped. By position:
        the lowest 15% of a 10 km cell's local relief is valley floor unless steep, and the
        top 40% is high ground.
        """
        g = self.grid
        route = flow.route(z, g.neighbours, g.arc_dist, g.area, ~self.land)
        channel = np.where((route.acc >= CHANNEL_KM2) | ~self.land,
                           np.arange(len(z)), route.rec)
        while True:                                  # follow the flow down to a channel
            further = channel[channel]
            if (further == channel).all():
                break
            channel = further
        z = z.astype(float)
        above = np.maximum(z - np.maximum(z[channel], 0.0), 0.0)
        slope = np.degrees(np.arctan(route.slope))

        flat = np.where(above < FLOOR_M, 0, 2)
        by_slope = np.where(slope >= SLOPED_DEG, 1, flat)

        relief = np.zeros(self.coarse.cell_count)
        np.maximum.at(relief, self.parent[self.land], above[self.land])
        relief = relief[self.parent]
        floor = (above < np.maximum(FLOOR_M, 0.15 * relief)) & (slope < STEEP_DEG)
        top = (above > 0.6 * relief) & (above >= FLOOR_M)
        return by_slope, np.where(floor, 0, np.where(top, 2, by_slope)), slope

    def climate_zones(self, z):
        """Koppen codes, from 10 km climate moved to each small cell's own height."""
        w = self.world
        # Sea cells borrow the nearest land cell's climate, so coasts don't blend in sea rain.
        ours = self.near[w["land"][self.near] & self.members[self.near]]
        source = np.arange(self.coarse.cell_count)
        source[self.near] = ours[
            cKDTree(self.project(self.coarse.xyz[ours])).query(self.near_xy)[1]]

        sea_level = w["temperature_season"] + LAPSE_C_PER_M * np.maximum(w["z"], 0.0)
        here = LAPSE_C_PER_M * np.maximum(z.astype(float), 0.0)
        temperature = np.stack([self.interpolate(t[source]) - here for t in sea_level])
        rain = np.stack([self.interpolate(p[source]) for p in w["precipitation_season"]])
        annual = self.interpolate(w["precipitation_mm"][source])
        return koppen.classify(temperature, rain, self.land, self.grid.lat,
                               annual_precip_mm=annual)

    def whole_cells(self):
        """10 km cells of this landmass that are at least 90% covered by small land cells."""
        covered = self.total(self.land)
        return np.flatnonzero(self.members & (covered > 0.9 * self.coarse.area))

    def total(self, mask, values=None):
        """Area, or area-weighted sum of `values`, of the masked small cells per 10 km cell."""
        weights = None if values is None else values[mask].astype(float)
        return (np.bincount(self.parent[mask], weights, self.coarse.cell_count)
                * float(self.grid.area[0]))

    def shares(self, codes, count, cells):
        """(count, cells) share of each 10 km cell in each class."""
        covered = self.total(self.land)[cells]
        return np.stack([self.total(self.land & (codes == i))[cells] / covered
                         for i in range(count)])


# --- reporting ------------------------------------------------------------------------

def heights(z):
    return (f"mean {z.mean():.0f}  median {np.median(z):.0f}  "
            f"p99 {np.percentile(z, 99):.0f}  peak {z.max():.0f} m")


def mixed(shares):
    return 100 * ((shares >= 0.05).sum(0) >= 2).mean()


def in_words(names, values):
    return ", ".join(f"{n} {100 * v:.0f}%" for n, v in zip(names, values) if v >= 0.005)


def list_landmasses(g, world):
    on_land, label = world["crust_land"], world["landmass"]
    area = np.bincount(label[on_land], g.area[on_land])
    print("  id   area, km2  mean height  peak, m")
    for i in np.argsort(-area)[:30]:
        if area[i] > 0:
            z = world["z"][on_land & (label == i)]
            print(f"{i:4d} {area[i]:11,.0f} {z.mean():12.0f} {z.max():8.0f}")


def draw(path, region, z, landform_shares, zone_shares, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (x0, y0), (x1, y1) = region.xy.min(0), region.xy.max(0)
    ny, nx = region.shape
    yy, xx = np.mgrid[y0:y1:ny * 1j, x0:x1:nx * 1j]
    at = cKDTree(region.xy).query(np.stack([xx.ravel(), yy.ravel()], 1))[1].reshape(xx.shape)

    def per_cell(values):
        out = np.full(region.coarse.cell_count, np.nan)
        out[cells] = 100 * values
        return out[region.parent]

    panels = [("Height, 10 km cells, m", np.maximum(region.world["z"], 0)[region.parent]),
              (f"Height, {region.km:g} km cells, m", z)]
    panels += [(f"{n.capitalize()}, % of each 10 km cell", per_cell(s))
               for n, s in zip(LANDFORMS, landform_shares)]
    panels += [("Largest climate zone, % of each 10 km cell", per_cell(zone_shares.max(0)))]
    fig, axes = plt.subplots(2, 3, figsize=(17, 12), constrained_layout=True)
    for i, (ax, (title, values)) in enumerate(zip(axes.ravel(), panels)):
        img = np.where(region.land, values, np.nan)[at]
        shown = ax.imshow(img, origin="lower", extent=(x0, x1, y0, y1), aspect="equal",
                          cmap="YlOrBr" if i < 2 else "viridis", vmin=0,
                          vmax=np.percentile(z[region.land], 99.9) if i < 2 else 100)
        ax.set(title=title, xlabel="km", facecolor="#ccdeeb")
        fig.colorbar(shown, ax=ax, shrink=0.7)
    fig.savefig(path, dpi=90)
    print(f"map written to {path}")


def main():
    ap = argparse.ArgumentParser(description="Simulate one Earth-size landmass at 1 km.")
    ap.add_argument("--n", type=int, default=785, help="size of the coarse world")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--landmass", type=int, default=85,
                    help="id from --list; ids change with --n, --seed and the generator")
    ap.add_argument("--km", type=float, default=1.0, help="small-cell spacing")
    ap.add_argument("--K", type=float, default=3.2e-8,
                    help="stream-power erodibility; needs retuning when --exponent changes")
    ap.add_argument("--exponent", type=float, default=SLOPE_EXPONENT, help="slope exponent n")
    ap.add_argument("--steps", type=int, default=er.PASSES * er.STEPS_PER_PASS)
    ap.add_argument("--list", action="store_true", help="list the landmasses and stop")
    ap.add_argument("--map", type=pathlib.Path, help="also draw the result here")
    args = ap.parse_args()

    g, world = load_world(args.n, args.seed, args.exponent)
    if args.list:
        list_landmasses(g, world)
        return

    region = Region(g, world, args.landmass, args.km)
    print(f"landmass {args.landmass}: {g.area[region.members].sum():,.0f} km2, "
          f"{region.land.sum():,} land cells at {args.km:g} km, "
          f"K={args.K:g}, n={args.exponent:g}", flush=True)
    result = region.erode(args.K, args.steps, args.exponent)
    z, land = result.elevation, region.land
    print(f"eroded in {result.seconds:.0f} s; still moving {result.history[-1][1]:.1f} m/Myr")

    by_slope, by_position, slope = region.landforms(z)
    zones = region.climate_zones(z)
    cells = region.whole_cells()
    covered = region.total(land)[cells]
    mean = region.total(land, z)[cells] / covered
    spread = np.sqrt(np.maximum(region.total(land, z.astype(float) ** 2)[cells] / covered
                                - mean ** 2, 0))
    print(f"heights, 10 km world  {heights(world['z'][region.members])}")
    print(f"heights, this run     {heights(z[land])}")
    print(f"correlation over {len(cells)} whole 10 km cells "
          f"{np.corrcoef(mean, world['z'][cells])[0, 1]:.2f}")
    print("slope p50/p90/p99     "
          + " / ".join(f"{q:.1f}" for q in np.percentile(slope[land], [50, 90, 99])) + " deg")

    high = world["z"][cells] > 1000              # the same cells whatever K is
    low = world["uplift"][cells] < 1.25 * er.UPLIFT["craton_floor_m_per_myr"]
    if high.any():
        print(f"mean of the {high.sum()} cells above 1,000 m at 10 km "
              f"{world['z'][cells][high].mean():.0f} m, here {mean[high].mean():.0f} m")
    if low.any():
        print(f"the {low.sum()} plains cells: median height {np.median(mean[low]):.0f} m, "
              f"spread inside {np.median(spread[low]):.1f} m")
    for label, codes in (("by slope", by_slope), ("by position", by_position)):
        s = region.shares(codes, 3, cells)
        overall = [(codes[land] == i).mean() for i in range(3)]
        print(f"\nlandforms {label}: {in_words(LANDFORMS, overall)}")
        if high.any():
            print(f"  {high.sum()} cells above 1,000 m: {in_words(LANDFORMS, s[:, high].mean(1))}")
        print(f"  cells with two or more {mixed(s):.0f}%, "
              f"at least 95% one landform {100 * (s.max(0) >= 0.95).mean():.0f}%")

    zone_shares = region.shares(zones, len(ZONES), cells)
    print(f"\nclimate zones: {in_words(ZONES, [(zones[land] == i).mean() for i in range(len(ZONES))])}")
    rugged = spread >= 200
    print(f"  cells with two or more {mixed(zone_shares):.0f}%")
    if rugged.any():
        print(f"  where height spread inside the cell is 200 m or more "
              f"({100 * rugged.mean():.0f}% of cells) {mixed(zone_shares[:, rugged]):.0f}%")

    if args.map:
        draw(args.map, region, z, region.shares(by_position, 3, cells), zone_shares, cells)


if __name__ == "__main__":
    main()
