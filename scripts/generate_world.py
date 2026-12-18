"""Run the whole pipeline and export a world.

Stages 0-9 end to end: grid, tectonic crust, landscape evolution coupled with climate,
glacial erosion, hydrology, land shares (Earth size only), biomes, soil, export. The output
is the native mesh archive; scripts/render_world.py turns it into a picture.

Run:  .venv\\Scripts\\python.exe scripts\\generate_world.py --n 256 --size small --out data/world01
      (the 100 m-cell planet; without --size small it is Earth size, which is fitted and
      judged at --n 785 only)
"""

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import (  # noqa: E402
    biomes, climate, coupled, export, flow, glacial, hydrology, koppen, lithology, metrics,
    minerals, plates, scale, shares, soil, stage1,
)
from terrain.grid import Grid, build_goldberg, radius_for_cell_km  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Real terrain, measured over nine SRTM 1-arcsec tiles (see scripts/validate_metrics.py).
# `basin_theta_median` is the PER-BASIN pool -- 102 basins at the same 40-cell threshold
# used below -- because that is the statistic printed here.
#
# This was `SRTM_EAST = {"concavity_theta": 0.516, ...}` and the line below printed the
# per-basin theta against it. Two mismatches in one comparison: 0.516 is a whole-window
# fit, and it is the highest of the nine tiles. East's own per-basin median is 0.398 and
# the nine-tile pool is 0.290.
SRTM = {"basin_theta_median": 0.290, "hack_h": 0.513}


def load_or_build(n, radius_km=None):
    """The grid at `n`: 100 m cells, or stretched to `radius_km` if given.

    Only the 100 m grid is cached. Another radius is the same mesh with its distances and
    areas scaled, as spikes/earth_radius.py `load_grid` does, so it needs no second file.
    """
    # The radius is in the filename because it is no longer Earth's: a cached grid built
    # before the rescale has the same n and a 98x larger sphere, and would be loaded
    # silently. Everything downstream would then be tuned for the wrong world.
    cached = ROOT / "data" / f"grid_n{n}_r{radius_for_cell_km(n) * 1000:.0f}m.npz"
    if cached.exists():
        g = Grid.load(cached)
    else:
        g = build_goldberg(n, verbose=True)
        cached.parent.mkdir(parents=True, exist_ok=True)
        g.save(cached)
    if radius_km is None:
        return g
    f = radius_km / g.radius_km
    return dataclasses.replace(
        g, radius_km=radius_km,
        arc_dist=(g.arc_dist * f).astype(g.arc_dist.dtype),
        edge_len=(g.edge_len * f).astype(g.edge_len.dtype),
        area=(g.area * f * f).astype(g.area.dtype))


def recorded_radius_km(world_dir):
    """The radius a saved world was made at, as `load_or_build` takes it: None for 100 m cells.

    Read from the archive's `_radius_km`, or from the manifest's `grid.radius_km` when the
    archive records none. The archive comes first because it is the world itself; a manifest
    can be copied in from another. A radius equal to the 100 m-cell one for that n is the
    small planet, and so is a world that records none.
    """
    world_dir = pathlib.Path(world_dir)
    with np.load(world_dir / "world.npz", allow_pickle=False) as d:
        n = int(d["_n"])
        radius = float(d["_radius_km"]) if "_radius_km" in d.files else None
    manifest = world_dir / "manifest.json"
    if radius is None and manifest.exists():
        radius = json.loads(manifest.read_text()).get("grid", {}).get("radius_km")
    if radius is None or np.isclose(radius, radius_for_cell_km(int(n)), rtol=1e-9):
        return None
    return float(radius)


# The grid Earth size is fitted and judged at: the share rules are fitted to 9.81 km
# hexagons, and the three checked worlds are n=785.
EARTH_N = 785


def default_n(size):
    return 256 if size.name == "small" else EARTH_N


def grid_warning(size, n):
    """The warning printed for Earth size at a grid other than `EARTH_N`, or None."""
    if size.name == "small" or n == EARTH_N:
        return None
    return (f"WARNING: Earth size at n={n} has cells about {9.81 * EARTH_N / n:.0f} km apart. "
            f"The land-share rules are fitted to 9.81 km cells and Earth size is checked at "
            f"n={EARTH_N} only, so nothing is known of how good this world is.")


def default_out_dir(size, n, seed):
    """Where a world goes without --out. Earth size has its own name, so a command without
    --size or --out does not replace a small world made before --size existed."""
    name = f"world_n{n}_s{seed}" + ("" if size.name == "small" else f"_{size.name}")
    return ROOT / "data" / name


def load_world_grid(world_dir):
    """The grid a saved world was made on, at the radius it records."""
    world_dir = pathlib.Path(world_dir)
    with np.load(world_dir / "world.npz", allow_pickle=False) as d:
        n = int(d["_n"])
    return load_or_build(n, recorded_radius_km(world_dir))


# Named bundles of the world-shape flags. A flag passed explicitly beats the preset, and
# the preset beats the dataclass default, so `--preset continents --plate-count 24` is the
# preset with fewer plates.
#
# `continents` trades Earth-likeness for usefulness: several large landmasses instead of
# one dominant one, and more of each in mountain belts. Measured on Stage 1 alone at n=256,
# seeds 1-3, against the defaults:
#
#                                   default        continents
#     landmasses >= 5% of land      3 / 2 / 3      4 / 5 / 4
#     top-three share of land       81-90%         62-71%
#     landmasses kept               50-56          49-76
#     land uplifting > 20 m/Myr     9-13%          21-25%
#     land uplifting > 50 m/Myr     --             10-12%
#
# How each knob earns its place:
#   * crust_frequency 1.0 splits the land into more continents. On its own it also doubles
#     the islands (82-106 landmasses); 1.2 gives more continents still but ~130 landmasses.
#   * crust_octaves 2 and continental_fraction 0.33 take most of those islands back: less
#     outline detail, and less drowned shelf above which relief texture pokes as speckle.
#   * plate_count 30 puts more boundaries across the land. Alone it moves mountain land
#     only 9-13% -> 12-14%; 40 plates does no better than 30.
#   * belt_width is the larger lever: 2 takes mountain land to 18-20% with 30 plates, 3 to
#     21-25%. It widens the belts and leaves the peak uplift RATE alone, since
#     u_max_m_per_myr is a spent budget -- see PlateParams. The eroded peaks still come out
#     higher, because rivers have more rising ground to cross before they reach the sea.
#     The preset was 2 at first; 3 was kept after the full-pipeline run below showed it
#     costs nothing further in the rivers.
#
# Full pipeline, n=256, seed 2, steps 600, passes 3, measured on the exported coastline:
#
#                             earth     belt 2*   continents (belt 3)
#     landmasses >= 5%        2         6         6
#     land above 300 m        2%        4%        6%
#     land above 1,000 m      0%        0.5%      1.0%
#     peaks after erosion     760 m     1,402 m   1,565 m
#     largest basin           88 km^2   32 km^2   25 km^2
#     per-basin theta         0.315     nan       nan
#     Hack h                  0.567     0.590     0.570    (SRTM 9-tile 0.513)
#
# Seed 2 is the high end for relief. The preset on seeds 1-5:
#
#     seed                    1      2      3      4      5
#     landmasses >= 5%        4      6      5      5      5
#     largest, % of land      29%    30%    32%    33%    34%
#     land above 300 m        3%     6%     4%     4%     7%
#     peaks after erosion     680    1565   940    909    1662 m
#     largest basin, km^2     38     25     41     36     39
#     Hack h                  0.534  0.570  0.520  0.518  0.457
#
# * Re-measured after the moisture solver change (climate._solve_moisture) except the
#   belt-2 column, which was measured before it. The landmass and relief rows barely
#   moved; Hack h moved by up to 0.03 and the seed-2 basin from 34 to 25 km^2, and the
#   default world's per-basin theta from 0.416 to 0.315 (see climate.py on why).
#
# The continents hold up on every seed; the relief does not, and the default was only run
# on seed 2, so the gain on the others is not measured.
#
# The nan is the cost to know about. Smaller continents with more divides give shorter
# rivers: no basin reaches the 400 channel cells `slope_area_by_basin` asks for, and none
# fits with r2 > 0.5 even at 100. The default world only clears that bar with 2 basins at
# n=256, so it is partly a resolution limit -- but the drainage metrics on a world built
# with this preset do not compare with the defaults' and were not tuned for it.
#
# More land brings the rivers back. Adding --target-land-fraction 0.35
# --continental-fraction 0.39 --crust-frequency 1.1 on the same seed gave 34% land, 5
# landmasses >= 5%, peaks 1,908 m, a 138 km^2 basin and per-basin theta 0.291 -- but the
# central continents joined into one holding half the land, and erosion was still moving
# 19 m a pass at the end against 6-9 m for the others. One seed; not made the preset.
PRESETS = {
    "earth": {},
    "continents": {
        "crust_frequency": 1.0, "crust_octaves": 2, "continental_fraction": 0.33,
        "plate_count": 30, "belt_width": 3.0,
    },
}


def plate_params_for(plate_count, separation_deg, belt_width, base=None):
    """PlateParams for the CLI's three plate knobs; anything left None keeps `base`'s value.

    The minimum separation follows the plate count unless given: 18 degrees was chosen for
    18 plates, and spacing on a sphere goes as 1/sqrt(count), so 30 plates get ~13.9. Left at
    18 the Poisson-disk sampler cannot fit them and falls back on relaxing the bar in steps.

    `belt_width` scales the collision-orogen decay and the volcanic-arc width together --
    the two terms that make a range. Arc offset, rift shoulders and transforms are left
    alone: the sweep that chose the preset only measured those two.
    """
    d = base or plates.PlateParams()
    count = d.plate_count if plate_count is None else plate_count
    if separation_deg is None:
        separation_deg = d.min_separation_deg * (d.plate_count / count) ** 0.5
    w = 1.0 if belt_width is None else belt_width
    return dataclasses.replace(
        d, plate_count=count, min_separation_deg=separation_deg,
        orogen_decay_km=d.orogen_decay_km * w, arc_width_km=d.arc_width_km * w)


def main():
    crust_defaults = stage1.CrustParams()
    plate_defaults = plates.PlateParams()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int,
                    help="grid frequency, 10n^2+2 cells (default: 785 at Earth size, which is "
                         "checked there only; 256 at small size)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--passes", type=int, default=3,
                    help="erosion passes, at least; an Earth-size world goes on, up to its "
                         "size's limit, until a pass moves land by under its settling "
                         "height. --steps is shared among these first passes, and any "
                         "further pass is as long (default %(default)s)")
    ap.add_argument("--size", choices=sorted(scale.SIZES), default="earth",
                    help="planet size: 'earth' is radius 6,371 km, 'small' the 100 m-cell "
                         "planet every stage default was tuned on (default %(default)s)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="earth",
                    help="named world shape; explicit flags below override it. 'continents' "
                         "gives several large landmasses with more mountain belts "
                         "(default %(default)s)")
    # World-shape flags default to None so an explicit value can be told apart from "not
    # given", which is what lets them override the preset.
    ap.add_argument("--target-land-fraction", type=float, default=None,
                    help="share of the globe above sea level; sea level is solved to hit it "
                         f"(default {crust_defaults.target_land_fraction})")
    ap.add_argument("--continental-fraction", type=float, default=None,
                    help="share of SURFACE that is continental crust; the excess drowns as "
                         f"shelf (default {crust_defaults.continental_fraction})")
    ap.add_argument("--crust-frequency", type=float, default=None,
                    help="continent size: higher breaks land into more, smaller continents "
                         f"(default {crust_defaults.crust_frequency})")
    ap.add_argument("--crust-octaves", type=int, default=None,
                    help="detail in the continent outline; fewer means fewer offshore "
                         f"islands (default {crust_defaults.crust_octaves})")
    ap.add_argument("--plate-count", type=int, default=None,
                    help="tectonic plates; more puts more mountain-building boundaries "
                         f"across the land (default {plate_defaults.plate_count})")
    ap.add_argument("--plate-separation-deg", type=float, default=None,
                    help="minimum spacing between plate seeds; follows --plate-count unless "
                         f"given (default {plate_defaults.min_separation_deg} at "
                         f"{plate_defaults.plate_count} plates)")
    ap.add_argument("--belt-width", type=float, default=None,
                    help="multiplier on mountain-belt width; same peak uplift rate, but "
                         "eroded peaks come out higher (default 1.0)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-glacial", action="store_true")
    ap.add_argument("--export-monthly", action="store_true",
                    help="also store twelve monthly rows of temperature and rainfall, which "
                         "export.load_native otherwise rebuilds from the four seasons; for "
                         "readers that open world.npz directly (adds ~0.6 GB at n=785)")
    args = ap.parse_args()

    # The first line says which size, because a command written before --size existed now
    # builds an Earth-size world.
    size = scale.get(args.size)
    args.n = args.n or default_n(size)
    if size.name == "earth":
        print(f"Earth size (radius {size.radius_km:,.0f} km); use --size small for the 100 m "
              "world")
    else:
        print(f"Small size (100 m cells, radius {radius_for_cell_km(args.n):.1f} km)")
    if (warning := grid_warning(size, args.n)) is not None:
        print(warning)
    # Read now, so a missing or broken rules file fails in seconds, not after erosion.
    share_rules = shares.ShareRules.fitted() if size.name != "small" else None

    preset = PRESETS[args.preset]

    def pick(name):
        v = getattr(args, name)
        return preset.get(name) if v is None else v

    crust_params = dataclasses.replace(size.crust, **{
        k: v for k in ("target_land_fraction", "continental_fraction", "crust_frequency",
                       "crust_octaves")
        if (v := pick(k)) is not None})
    plate_params = plate_params_for(pick("plate_count"), pick("plate_separation_deg"),
                                    pick("belt_width"), base=size.plates)

    # One set of climate parameters for the coupled loop, the re-solve on the final coastline,
    # the month labels and the provenance record.
    clim_params = dataclasses.replace(size.climate, wind_seed=args.seed)
    hyd_params = size.hydrology

    out_dir = pathlib.Path(args.out or default_out_dir(size, args.n, args.seed))
    t_start = time.perf_counter()

    print(f"[0] grid n={args.n}")
    grid = load_or_build(args.n, size.radius_km)
    print(f"    {grid.cell_count:,} cells, "
          f"{np.mean(grid.arc_dist[grid.neighbours >= 0]):.2f} km spacing")

    if size.lem.crossing_spread > 0.0:
        grid.ease = flow.crossing_ease(grid.neighbours, args.seed, size.lem.crossing_spread)

    print(f"[1] tectonic crust (preset {args.preset})")
    crust = stage1.generate_crust_tectonic(grid, crust_params, plate_params=plate_params,
                                           seed=args.seed)
    land, is_ocean = crust.land_mask, ~crust.land_mask
    areas = crust.landmass_areas
    print(f"    land {crust.land_fraction:.1%}, {len(areas)} landmasses "
          f"({int((areas >= 0.05 * areas.sum()).sum())} holding >= 5% of land), "
          f"relief {crust.elevation.min():,.0f}..{crust.elevation.max():,.0f} m")
    print(f"    {crust.plates.sites.shape[0]} plates, "
          f"{grid.area[land & (crust.uplift > 20.0)].sum() / grid.area[land].sum():.1%} "
          f"of land uplifting > 20 m/Myr")

    rock = lithology.build(grid, crust, crust.fossil, size.lithology, seed=args.seed,
                           plate_params=plate_params)
    print("[1b] rocks: " + ", ".join(
        f"{lithology.NAMES[k]} {grid.area[rock == k].sum() / grid.area[land].sum():.0%}"
        for k in sorted(lithology.NAMES) if k != lithology.WATER))

    # `passes` is the minimum. The size says how far beyond it to go and what counts as
    # settled; a small world's limit is 3 and its settling height 0, which is exactly
    # `passes` passes, as before. A --passes above the limit raises the limit.
    max_passes = max(size.max_passes, args.passes)
    if size.settle_m > 0:
        print(f"[2-4] landscape evolution, {args.passes} to {max_passes} passes coupled with "
              f"climate, until a pass moves land under {size.settle_m:.0f} m")
    else:
        print(f"[2-4] landscape evolution, {args.passes} passes coupled with climate")
    per_pass = max(1, args.steps // args.passes)
    cres = coupled.run(grid, crust.elevation, crust.uplift, is_ocean,
                       lem=size.lem, passes=args.passes, steps_per_pass=per_pass,
                       clim=clim_params, hydro=hyd_params,
                       erodibility=lithology.erodibility(rock, grid.area, land, size.lithology),
                       verbose=True, max_passes=max_passes, settle_m=size.settle_m)
    z, clim = cres.elevation, cres.climate
    sediment = cres.sediment_m
    last_dz = cres.convergence[-1][1]
    print(f"    {cres.seconds:.0f} s, {cres.passes} passes, peaks {z[land].max():,.0f} m")
    if size.settle_m > 0 and last_dz > size.settle_m:
        print(f"    NOT SETTLED: the last pass moved land {last_dz:.1f} m on average, "
              f"against {size.settle_m:.0f} m")

    if not args.no_glacial:
        print("[5] glacial erosion")
        gres = glacial.erode(grid, z, clim.temperature_season, clim.precipitation_season,
                             is_ocean, size.glacial)
        moved = np.abs(gres.elevation - z)
        print(f"    glaciated {gres.glaciated[land].mean():.1%} of land, "
              f"{moved[land & gres.glaciated].mean():.0f} m mean lowering under ice")
        # Ice takes the loose ground first.
        sediment = np.maximum(sediment - np.maximum(z - gres.elevation, 0.0), 0.0)
        z = gres.elevation
    rock = lithology.relabel_sediment(rock, sediment)
    # Starting land now more than 100 m below the sea, before the reflood lets the sea into
    # some of it: troughs that sank where deposition should have filled them.
    sunk = float(grid.area[crust.land_mask & (z < -100.0)].sum()
                 / grid.area[crust.land_mask].sum())

    # The coastline is not a constant of the pipeline. Erosion -- glacial erosion above
    # all, which cuts below its own outlet -- leaves ground below the datum that is joined
    # to the sea, and it has to be let in or those are dry fjords.
    print("[5b] reflood")
    labels = np.empty(grid.cell_count, dtype=np.int32)
    stack = np.empty(grid.cell_count, dtype=np.int32)
    land = stage1.reflood(z, np.ascontiguousarray(grid.neighbours), grid.area,
                          labels, stack)
    is_ocean = ~land
    print(f"    land {crust.land_fraction:.1%} -> "
          f"{grid.area[land].sum() / grid.area.sum():.1%}")
    # Margins follow the coastline, so they have to be re-derived on the one that ships for
    # the same reason the climate below does. The plates themselves are untouched -- boundary
    # type and distance are geometry, not elevation -- so this is just the coastal test again.
    margin = plates.classify_margins(grid, land, crust.plates)

    # Re-solve the climate on the coastline that actually ships. Everything below reads
    # absolute millimetres and degrees against the new mask, and the old fields were solved
    # for a continent that is now part sea -- coast distance, the ocean moisture source and
    # the sea-surface anomaly all move when a fifth of the land floods. This does NOT feed
    # back into erosion: Stages 2 and 5 have run, so it is the reported climate that is
    # being made consistent, not the landscape. Stage 5 therefore still sees the pre-reflood
    # temperature, which is correct -- that is the coastline the ice grew on.
    # The rivers have to be re-routed before that solve, not carried over. River evaporation
    # reads the discharge field, and both of its inputs moved: glacial erosion recut the
    # valleys and the reflood moved the outlets. Solving here without one at all would be
    # worse still -- it would export an ocean-only climate onto terrain that was eroded with
    # rivers, which is the drier world the whole of item 2c was about.
    print("[5c] climate on the new coastline")
    q = coupled.routed_discharge(grid, z, cres.discharge_weight, is_ocean)
    # And the lakes as they now lie, sized by the climate the erosion ended on.
    lakes = hydrology.analyse(grid, z, is_ocean, clim.precipitation_mm,
                              clim.temperature_c, hyd_params).lake_mask
    clim = climate.compute_seasons(grid, z, land, clim_params, discharge=q, lake_mask=lakes)
    print(f"    land mean {clim.temperature_c[land].mean():.1f} C, "
          f"precip median "
          f"{climate._area_median(clim.precipitation_mm, grid.area, land):,.0f} mm, mean "
          f"{np.average(clim.precipitation_mm[land], weights=grid.area[land]):,.0f} mm")

    # The ice that ships, on the coastline and climate that ship. Stage 5's own mask is of
    # the ice that did the carving, before the reflood.
    ice, ice_flux = glacial.ice_cover(grid, z, clim.temperature_season,
                                      clim.precipitation_season, is_ocean, size.glacial)
    print(f"    ice on {grid.area[ice].sum() / grid.area[land].sum():.1%} of land")

    print("[6] hydrology")
    hyd = hydrology.analyse(grid, z, is_ocean, clim.precipitation_mm, clim.temperature_c,
                            hyd_params, temperature_season=clim.temperature_season,
                            precipitation_season=clim.precipitation_season)
    endo = sum(1 for L in hyd.lakes if L["endorheic"])
    print(f"    {len(hyd.lakes)} lakes ({endo} endorheic), "
          f"{(hyd.river_width_m > 0).sum():,} river cells, "
          f"max discharge {hyd.discharge.max():,.3g} km^3/yr")

    fr = flow.route(z, grid.neighbours, grid.arc_dist, grid.area, is_ocean, ease=grid.ease)
    slope = flow.ground_slope(fr, is_ocean)
    cell_km = float(np.mean(grid.arc_dist[grid.neighbours >= 0]))
    wetness = np.where(land, hydrology.wetness_index(
        fr.acc, slope, cell_km, clim.precipitation_mm,
        hydrology.potential_evapotranspiration(clim.temperature_c, hyd_params)),
        0.0).astype(np.float32)
    wetland = hydrology.wetland(wetness, land, hyd.lake_mask, ice, hyd_params.wetland_wetness)
    print(f"    wetland on {grid.area[wetland].sum() / grid.area[land].sum():.1%} of land")
    salt = hydrology.salt_flat(
        grid, fr.rec, hyd.discharge, land, hyd.lake_mask, ice, sediment, slope,
        clim.precipitation_mm, clim.temperature_c, hyd_params)
    print(f"    salt flat on {grid.area[salt].sum() / grid.area[land].sum():.2%} of land")

    # The land inside each cell: valley floor, gentle, steep and cold ground, height bands
    # and climate zones. Earth size only, where a cell is 10 km across; a small world stays
    # format 2. Made from the fields as they ship (the seasons are stored as float32), so
    # scripts/check_earth.py can make them again from the archive alone. The receivers are
    # the routing the hydrology ran on, `fr` above, which is also `flow_receiver`.
    cell_shares = riparian = steep_share = None
    if share_rules is not None and clim.temperature_season is not None:
        print("[6b] land shares")
        spread_m = shares.neighbour_spread_m(z, grid.neighbours)
        cell_shares = shares.compute(
            grid, z, land, hyd.lake_mask, fr.rec, hyd.discharge,
            np.asarray(clim.temperature_season, dtype=np.float32),
            np.asarray(clim.precipitation_season, dtype=np.float32), clim.precipitation_mm,
            share_rules, drainage_km2=fr.acc, lapse_c_per_km=clim_params.lapse_rate_c_per_km,
            spread_m=spread_m, hydro=hyd_params)
        dry = land & ~hyd.lake_mask
        floor = cell_shares["share_floor"].astype(np.float64)
        # How steep the ground outside the floor is, cold ground included: share_steep has
        # cold taken out, which leaves about none on a mountain above the tree line.
        steep_share = np.where(dry, shares.steep_fraction(
            z, spread_m, share_rules), 0.0)
        # Riparian at Earth size: dry country with valley floor on half the cell or more.
        riparian = dry & (floor >= 0.5 * shares.SHARE_FULL)
        a = grid.area[dry].astype(np.float64)
        part = {k: float((a * cell_shares[f"share_{k}"][dry]).sum() / a.sum()) / shares.SHARE_FULL
                for k in shares.KINDS}
        print("    " + ", ".join(f"{k} {v:.1%}" for k, v in part.items()) + " of dry land")
        wet_floor = cell_shares["share_floor_watered"][dry]
        print(f"    floor with enough water to farm: "
              f"{float((a * wet_floor).sum() / a.sum()) / shares.SHARE_FULL:.1%} of dry land")

    print("[7] biomes")
    biome = biomes.classify(clim.temperature_c, clim.precipitation_mm, land, z, grid.lat,
                            lake_mask=hyd.lake_mask, ice_mask=ice,
                            temperature_season=clim.temperature_season,
                            precipitation_season=clim.precipitation_season, wetland=wetland,
                            salt_flat=salt,
                            river_width_m=hyd.river_width_m, neighbours=grid.neighbours,
                            riparian=riparian)
    biome_shares = biomes.summary(biome, grid.area, land)
    print("    " + ", ".join(f"{n} {s:.0%}" for n, s in biome_shares[:4]))

    ground = soil.classify(land, hyd.lake_mask, ice, wetland, rock, sediment, slope,
                           clim.temperature_c, clim.precipitation_mm, steep_share=steep_share)
    print("    soil: " + ", ".join(
        f"{soil.NAMES[k]} {grid.area[land & (ground == k)].sum() / grid.area[land].sum():.0%}"
        for k in soil.NAMES if (land & (ground == k)).any()))

    kop = months = None
    if clim.temperature_season is not None:
        # Month k sits at k/12 of the year, on the same clock as SEASON_PHASE. The
        # declination is the lagged one the climate was solved with, so its sign is which
        # hemisphere is having summer in that row.
        frac = np.arange(12) / 12.0
        months = {"year_fraction": frac.tolist(),
                  "declination_deg": [float(climate.declination_deg(
                                         f * clim_params.days_per_year, clim_params))
                                      for f in frac]}
        kop = koppen.classify(clim.temperature_season, clim.precipitation_season, land,
                              grid.lat, annual_precip_mm=clim.precipitation_mm)
        print("    koppen: " + ", ".join(
            f"{n.split()[0]} {s:.0%}" for n, s in koppen.summary(kop, grid.area, land)[:5]))

    print("[9] metrics on the mesh")
    # 40 cells of drainage, not 6. The threshold has to sit ABOVE the channel head or the
    # slope-area regression is fitted across the hillslope limb as well as the fluvial one,
    # and theta comes out meaningless. At 9.77 km cells this could not happen -- 6 cells was
    # 500 km^2, far above any channel head -- but at 100 m cells 6 cells IS the head.
    #
    # Re-measured on the n=785 world, seed 42, exported mask, after the moisture solver
    # change (it read 0.285 / 0.289 / 0.280 / 0.271 / 0.265 / 0.310 / 0.203 before it):
    #
    #     cells      6      13      20      40      80     120     400
    #     theta  0.302   0.302   0.302   0.292   0.296   0.294   0.223
    #     r2     0.936   0.914   0.918   0.880   0.852   0.818   0.648
    #
    # 40 is kept, but the reason has changed and it is worth being honest about: theta is
    # FLAT across every sensible threshold here, so the choice barely matters and 40 is no
    # longer buying what it was chosen to buy. This comment used to record 0.392 / 0.467 /
    # 0.556 at 6 / 40 / 400 with r2 0.904, which said theta RISES with the threshold. It
    # falls. Those figures predate the climate work -- precipitation feeds discharge weight,
    # which feeds erosion -- and no longer describe anything this code produces.
    #
    # READ `basin_theta_median`, NOT `concavity_theta`. Measured across three n=785 worlds
    # differing only in seed, at a 40-cell threshold:
    #
    #     seed            42      149   deadbeef      mean      sd      CV
    #     planet-wide  0.2919   0.2063     0.2729    0.2570  0.0450   17.5%
    #     per basin    0.2913   0.2791     0.2877    0.2860  0.0063    2.2%
    #     hack h       0.5582   0.5636     0.5720    0.5646  0.0070    1.2%
    #
    # (Before the moisture solver change: per basin 0.2850 +/- 0.0102, hack h 0.5586 +/-
    # 0.0036, planet-wide 0.2566 +/- 0.0557 -- every shift inside the seed spread.)
    #
    # The planet-wide figure is mostly seed -- a global regression pools basins with
    # different uplift, and how many of each a world grows is an accident of the crust seed.
    # At a 400-cell threshold its CV reaches 35%. It is no longer reported at all, for the
    # reason given at `summary` below. The per-basin figure is the one to compare with real
    # terrain, and it lands on it: 0.286 +/- 0.006 across seeds against 0.290 pooled over
    # 102 basins in nine SRTM tiles. This comment read "well short of" SRTM east's 0.516,
    # which is a whole-window fit on the highest of those nine.
    thr = float(np.median(grid.area) * 40)
    m = metrics.report(z, grid.neighbours, grid.arc_dist, grid.area, is_sink=is_ocean,
                       channel_threshold_km2=thr, label="mesh", ease=grid.ease)
    # `concavity_theta` is deliberately absent. It was reported here for a long time and it
    # is a number that cannot be acted on: 0.2710 / 0.1951 / 0.3037 on three worlds that
    # differ only in seed. Leaving it in the manifest meant every world shipped with a
    # headline concavity that was mostly noise, and it was duly quoted as one. Nothing reads
    # it; `metrics.report` still computes it for anyone who wants it deliberately.
    summary = {k: (float(m[k]) if np.isfinite(m[k]) else None) for k in
               ("basin_theta_median", "hack_h",
                "hypsometric_integral", "horton_bifurcation_ratio")}
    print(f"    per-basin theta {m['basin_theta_median']:.3f} "
          f"(SRTM 9-tile {SRTM['basin_theta_median']}), "
          f"Hack h {m['hack_h']:.3f} (SRTM 9-tile {SRTM['hack_h']})")

    # A post-process on what Stage 1 knew and the coastline that ships. Nothing reads it
    # back: it is here so the archive says where a sim should look for each resource.
    print("[7b] mineral prospectivity")
    # Stage 1's plates, as generated. Unlike `margin` these are not re-derived after the
    # reflood: boundary type, motion and distance are geometry, not coastline. `uplift` is the
    # one field here that was masked by the Stage 1 coast, and it is exported as the field
    # erosion actually ran on.
    tectonics = dict(
        plate_id=crust.plate_id, boundary_type=crust.boundary_type,
        boundary_stress=crust.boundary_stress,
        boundary_speed=crust.plates.boundary_speed,
        boundary_slip=crust.plates.boundary_slip,
        boundary_dist_km=crust.plates.boundary_dist_km,
        nearest_boundary=crust.plates.nearest_boundary,
        subduction=crust.convergence.subduction,
        overriding_plate=crust.convergence.overriding,
        plate_advance=plates.plate_advance(grid, crust.plates, plate_params),
        fossil_belt_dist_km=crust.fossil.belt_dist_km,
        fossil_subduction=crust.fossil.subduction,
        fossil_overriding=crust.fossil.overriding,
        fossil_rift_dist_km=crust.fossil.rift_dist_km, craton=crust.fossil.craton,
        fossil_collision=crust.fossil.collision, fossil_arc=crust.fossil.arc,
        uplift=crust.uplift, is_continental=crust.is_continental,
        rock=np.where(land, rock, lithology.WATER).astype(np.uint8))
    # Where iron formation lies inside the cratons, and which tin belts are rich, is invented,
    # from noise on sub-seeds of the world seed. See terrain/minerals.py.
    ore = minerals.resources(minerals.score_world(grid, args.seed, dict(
        tectonics, land_mask=land, elevation=z, margin_class=margin,
        foreland=crust.foreland, wetland=wetland, glacier=ice, lake_mask=hyd.lake_mask,
        # The climate that ships, solved on the reflooded coastline.
        precipitation_mm=clim.precipitation_mm, temperature_c=clim.temperature_c,
        # The rivers that ship, for what they carry off a lode and drop downstream.
        flow_receiver=fr.rec, slope=slope, river_width_m=hyd.river_width_m), plate_params,
        size.minerals, drawn=crust.plates), size.minerals)
    print("    " + ", ".join(
        f"{name} on {grid.area[land & (score > 0.1)].sum() / grid.area[land].sum():.1%} "
        f"of land (peak {score.max():.2f})" for name, score in ore.items()))

    print(f"[9] export -> {out_dir}")

    def record(p):
        return scale.recorded(p, size)

    params = {
        # Recorded for Earth only, so a small world's record is as it was before --size.
        **({} if size.name == "small" else {"size": size.name}),
        # The one that RAN, not a fresh default -- the two now differ whenever a crust flag
        # is passed, and the provenance file is the only record of which world this is.
        # Plates likewise: they were a fresh default here until the plate flags existed.
        "preset": args.preset,
        "crust": record(crust_params), "plates": record(plate_params),
        "lem": record(size.lem), "climate": record(clim_params),
        "glacial": None if args.no_glacial else record(size.glacial),
        "hydrology": record(hyd_params),
        "lithology": record(size.lithology),
        "minerals": record(size.minerals),
        "minerals_invented": (
            "field_resource_iron rests on iron-formation provinces drawn from noise inside "
            "field_craton by minerals.invent_cratons. The model has none of its own."),
        "steps": args.steps, "passes": args.passes,
    }
    if size.name != "small":
        # How the erosion loop ended, for scripts/check_earth.py. Earth only, so a small
        # world's record is as it was before the loop could run on.
        params["erosion"] = {
            "max_passes": max_passes, "settle_m": size.settle_m, "passes_run": cres.passes,
            "last_pass_mean_dz_m": last_dz, "sunk_start_land_share": sunk}
    res = export.export_world(
        out_dir, grid, z, land, args.seed, slope=slope, drainage_km2=fr.acc,
        temperature_c=clim.temperature_c, precipitation_mm=clim.precipitation_mm,
        biome=biome, koppen=kop, flow_receiver=fr.rec, discharge=hyd.discharge,
        river_width_m=hyd.river_width_m, margin_class=margin,
        flow_peak_month=hyd.flow_peak_month, flow_peak_ratio=hyd.flow_peak_ratio,
        flow_low_ratio=hyd.flow_low_ratio, wetness_index=wetness, wetland=wetland,
        salt_flat=salt,
        lake_mask=hyd.lake_mask,
        lake_level_m=hyd.lake_level_m, lake_depth_m=hyd.lake_depth_m,
        lake_id=hyd.lake_id, endorheic=hyd.endorheic, lakes=hyd.lakes,
        glacier=ice, ice_flux=ice_flux,
        temperature_season_c=clim.temperature_season,
        precipitation_season_mm=clim.precipitation_season, months=months,
        export_monthly=args.export_monthly,
        **tectonics, foreland=crust.foreland, soil=ground,
        sediment_m=np.where(land, sediment, 0.0).astype(np.float32),
        paleolatitude_100myr_deg=plates.paleolatitude(
            grid.xyz, crust.plates, 100.0).astype(np.float32),
        crust_thickness=crust.crust_thickness,
        resources=ore, resource_amounts=size.minerals.amount,
        shares=cell_shares, share_rules=None if cell_shares is None else share_rules,
        params=params, metrics_summary=summary)
    for name, path in res.files.items():
        mb = pathlib.Path(path).stat().st_size / 1e6
        print(f"    {name:10s} {mb:8.1f} MB  {pathlib.Path(path).name}")

    print(f"\ndone in {time.perf_counter() - t_start:.0f} s")
    print(json.dumps({k: v for k, v in res.manifest.items()
                      if k in ("grid", "land_fraction", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
