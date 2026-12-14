"""Run Stage 1 then Stage 2 and measure whether erosion actually produced realism.

The success criterion is specific: slope-area concavity theta must move from the noise-only
baseline of ~0.11 into the 0.4-0.6 band that real terrain occupies. Theory says a stream
power model at steady state gives theta = m/n exactly, so this is an end-to-end check on
the solver, the flow routing, the spherical geometry and the metrics all at once.

Run:  .venv\\Scripts\\python.exe scripts\\run_stage2.py --n 256 --steps 300
"""

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import metrics, stage1, stage2  # noqa: E402
from terrain.grid import Grid, build_goldberg, radius_for_cell_km  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Nine SRTM tiles, not the east one alone -- and note the per-basin and whole-window
# references are DIFFERENT NUMBERS (0.290 against 0.311 mean). This dict held east's
# whole-window 0.516 and the `.get` fallback below served it to the per-basin row too,
# which is the comparison that produced a 0.23 concavity gap that does not exist.
SRTM = {"basin_theta_median": 0.290, "concavity_theta": 0.311, "hack_h": 0.513}
STAGE1_BASELINE = {"concavity_theta": 0.106, "hack_h": 0.469}


def load_or_build(n):
    cached = ROOT / "data" / f"grid_n{n}_r{radius_for_cell_km(n) * 1000:.0f}m.npz"
    if cached.exists():
        return Grid.load(cached)
    g = build_goldberg(n, verbose=True)
    cached.parent.mkdir(parents=True, exist_ok=True)
    g.save(cached)
    return g


def measure(grid, z, is_ocean, label):
    thr = float(np.median(grid.area) * 6)
    return metrics.report(
        np.ascontiguousarray(z, dtype=np.float32), grid.neighbours, grid.arc_dist,
        grid.area, is_sink=is_ocean, channel_threshold_km2=thr, label=label,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--K", type=float, default=2.5e-6)
    ap.add_argument("--m", type=float, default=0.45)
    ap.add_argument("--n-exp", type=float, dest="n_exp", default=1.0)
    ap.add_argument("--D", type=float, default=0.05)
    ap.add_argument("--G", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=0.5, help="timestep, Myr")
    ap.add_argument("--uplift", type=float, default=800.0, help="max uplift, m/Myr")
    ap.add_argument("--tectonic", action="store_true",
                    help="use the full Stage 1 (plates, Euler poles, derived uplift) "
                         "instead of the throwaway crust and stand-in uplift")
    ap.add_argument("--contrast-cap", type=float, default=None,
                    help="bound craton-to-orogen uplift contrast; ~4 keeps theta "
                         "comparable to published values, None is realistic tectonics")
    ap.add_argument("--coupled", type=int, default=0, metavar="PASSES",
                    help="run stage 4: alternate erosion and climate for N passes, so "
                         "precipitation feeds back into where erosion happens")
    ap.add_argument("--glacial", action="store_true",
                    help="run stage 5 glacial erosion after the coupled loop")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    print(f"Grid n={args.n}...")
    grid = load_or_build(args.n)
    print(f"  {grid.cell_count:,} cells, spacing "
          f"{grid.arc_dist[grid.neighbours >= 0].mean():.2f} km")

    print(f"\nStage 1 ({'tectonic' if args.tectonic else 'throwaway'})...")
    if args.tectonic:
        from terrain import plates as plates_mod
        crust = stage1.generate_crust_tectonic(
            grid, seed=args.seed, uplift_contrast_cap=args.contrast_cap, verbose=True)
        uplift = crust.uplift
        bt = crust.boundary_type
        print(f"  boundaries: convergent {int((bt == plates_mod.CONVERGENT).sum()):,}  "
              f"divergent {int((bt == plates_mod.DIVERGENT).sum()):,}  "
              f"transform {int((bt == plates_mod.TRANSFORM).sum()):,}")
        mc = crust.margin_class
        print(f"  margins: passive {int((mc == plates_mod.PASSIVE).sum()):,}  "
              f"active {int((mc == plates_mod.ACTIVE).sum()):,}")
    else:
        crust = stage1.generate_crust(grid, seed=args.seed)
        uplift = stage2.uplift_field(grid, crust.land_mask, seed=args.seed,
                                     u_max_m_per_myr=args.uplift)
    is_ocean = ~crust.land_mask
    print(f"  land {crust.land_fraction:.1%}, relief "
          f"{crust.elevation.min():,.0f}..{crust.elevation.max():,.0f} m")

    before = measure(grid, crust.elevation, is_ocean, "stage1")

    u_land = uplift[crust.land_mask]
    print(f"  uplift {u_land.min():.0f}..{u_land.max():.0f} m/Myr "
          f"(contrast {u_land.max() / max(u_land.min(), 1e-9):.0f}x, "
          f"mean {u_land.mean():.0f})")

    p = stage2.LemParams(K=args.K, m=args.m, n=args.n_exp, D=args.D, G=args.G,
                         dt_myr=args.dt)
    print(f"\nStage 2: {args.steps} steps x {args.dt} Myr = "
          f"{args.steps * args.dt:,.0f} Myr")
    print(f"  K={p.K:g}  m={p.m}  n={p.n}  D={p.D}  G={p.G}")
    print(f"  predicted steady-state theta = m/n = {p.m / p.n:.3f}")

    land = crust.land_mask
    if args.coupled:
        from terrain import climate, coupled, glacial
        per_pass = max(1, args.steps // args.coupled)
        print(f"  stage 4: {args.coupled} coupled passes x {per_pass} steps")
        cres = coupled.run(grid, crust.elevation, uplift, is_ocean, p,
                           passes=args.coupled, steps_per_pass=per_pass, verbose=True,
                           clim=climate.ClimateParams(wind_seed=args.seed))
        z = cres.elevation
        print(f"  coupled in {cres.seconds:.1f} s")
        cp = cres.climate.precipitation_mm
        wet = land & (cp > np.percentile(cp[land], 75))
        dry = land & (cp < np.percentile(cp[land], 25))
        print(f"  precip land mean {cp[land].mean():.0f} mm, "
              f"wettest quartile {cp[wet].mean():.0f}, driest {cp[dry].mean():.0f}")
        print(f"  elevation: wet quartile {z[wet].mean():.0f} m, "
              f"arid quartile {z[dry].mean():.0f} m")
        print(f"  temperature {cres.climate.temperature_c[land].mean():.1f} C mean on land")

        if args.glacial:
            gres = glacial.erode(grid, z, cres.climate.temperature_season,
                                 cres.climate.precipitation_season, is_ocean, verbose=True)
            iced = land & gres.glaciated
            moved = np.abs(gres.elevation - z)
            print(f"  stage 5: glaciated {iced.sum() / land.sum():.1%} of land, "
                  f"mean lowering {moved[iced].mean():.0f} m under ice vs "
                  f"{moved[land & ~gres.glaciated].mean():.2f} m off it")
            print(f"  overdeepened basins {gres.overdeepened.sum():,} cells")
            z = gres.elevation

        from terrain import biomes
        ice, _ = glacial.ice_cover(grid, z, cres.climate.temperature_season,
                                   cres.climate.precipitation_season, is_ocean)
        biome = biomes.classify(cres.climate.temperature_c, cres.climate.precipitation_mm,
                                land, z, grid.lat, ice_mask=ice)
        print("  biomes, share of land:")
        for name, share in biomes.summary(biome, grid.area, land):
            print(f"    {name:28s} {share:6.1%}")
    else:
        res = stage2.evolve(grid, crust.elevation, uplift, is_ocean, p,
                            n_steps=args.steps, verbose=True,
                            report_every=max(1, args.steps // 8))
        print(f"  evolved in {res.seconds:.1f} s "
              f"({res.seconds / args.steps * 1000:.0f} ms/step)")
        z = res.elevation
    print(f"  relief now {z[land].min():,.0f}..{z[land].max():,.0f} m "
          f"(was {crust.elevation[land].min():,.0f}..{crust.elevation[land].max():,.0f})")

    if args.coupled:
        first, last = cres.convergence[0][1], cres.convergence[-1][1]
        label, unit, verb = "between passes", "m", "settling"
    else:
        first, last = res.history[0][1], res.history[-1][1]
        label, unit, verb = "", "m/Myr", "converging"
    print(f"  mean |dz| {label} {first:,.1f} -> {last:,.2f} {unit} "
          f"({verb if last < first else 'NOT ' + verb})")

    print("\nMeasuring...")
    t0 = time.perf_counter()
    after = measure(grid, z, is_ocean, "stage2")
    print(f"  measured in {time.perf_counter() - t0:.1f} s")

    print(f"\n  {'metric':22s} {'stage1':>9s} {'stage2':>9s} {'SRTM x9':>10s}   verdict")
    for key, name, lo, hi in (
        ("basin_theta_median", "theta, per-basin", 0.165, 0.438),
        ("concavity_theta", "theta, whole planet*", 0.130, 0.516),
        ("hack_h", "Hack exponent h", 0.434, 0.602),
    ):
        v = after[key]
        ok = np.isfinite(v) and lo <= v <= hi
        print(f"  {name:22s} {before[key]:9.3f} {v:9.3f} {SRTM[key]:10.3f}   "
              f"{'INSIDE' if ok else 'outside'} 9-tile {lo}-{hi}")
    print("  *whole-planet theta mixes cratons and orogens, so it is NOT comparable to")
    print("   published values or to a DEM window. Per-basin is the like-for-like number.")
    if after["basin_count"]:
        print(f"  {'  basins measured':22s} {after['basin_count']:9d}   "
              f"IQR {after['basin_theta_p25']:.3f}-{after['basin_theta_p75']:.3f}")
    for key, name in (("hack_r2", "  hack fit R^2"),
                      ("hypsometric_integral", "hypsometric integral"),
                      ("horton_bifurcation_ratio", "Horton Rb"),
                      ("channel_cells", "channel cells")):
        print(f"  {name:22s} {before[key]:9.3f} {after[key]:9.3f}")

    if args.render:
        from run_stage1 import render_equirect
        crust.elevation = z
        crust.land_mask = z > 0
        out = str(ROOT / "data" / f"stage2_n{args.n}_seed{args.seed}.png")
        print(f"\nRendering {out}...")
        theta = after["basin_theta_median"]
        render_equirect(grid, crust, out, title=(
            f"Stage 2 — {args.steps * args.dt:,.0f} Myr of erosion, "
            f"peaks {z[land].max():,.0f} m, per-basin θ {theta:.3f}"))
        if args.coupled:
            from run_stage1 import render_biomes
            bout = str(ROOT / "data" / f"biomes_n{args.n}_seed{args.seed}.png")
            print(f"Rendering {bout}...")
            render_biomes(grid, biome, bout, title=(
                f"Biomes (Whittaker) — {args.coupled} coupled climate-erosion passes"))


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    main()
