"""The numbers a generated world is judged by, and a hash of its fields.

Two uses. `--hash` answers "did this refactor change anything?": regenerate a small world
and compare. The table answers "what did this fix move?", side by side for several worlds.
Shares are of land AREA; a world that lacks a field reports nan for what rests on it.

Run:  .venv\\Scripts\\python.exe scripts\\world_stats.py data/world_a [data/world_b] [--hash]
"""

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import biomes, climate, export, koppen, metrics, plates  # noqa: E402

# Distances from the coast that count as the coast and as the interior, km. The interior was
# 16 km, the last band of the table in `climate._annual_anchor_scale`, but that far inland
# there is 0-0.2% of the land on the calibration worlds and often none at all.
COAST_KM, INTERIOR_KM = 1.0, 8.0


def field_hash(fields):
    """sha256 over every field's name, dtype, shape and bytes, in name order."""
    h = hashlib.sha256()
    for name in sorted(fields):
        a = np.ascontiguousarray(fields[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def stats(grid, fields, meta):
    area = grid.area.astype(np.float64)
    land = np.asarray(fields["land_mask"]).astype(bool)
    z = np.asarray(fields["elevation"])
    land_area = area[land].sum()
    nan = float("nan")

    def share(mask):
        return float(area[land & np.asarray(mask).astype(bool)].sum() / land_area)

    def has(name):
        return fields.get(name) is not None

    out = {"land_fraction": float(land_area / area.sum()), "peak_m": float(z[land].max())}
    out["mean_uplift"] = (float(np.average(fields["uplift"][land], weights=area[land]))
                          if has("uplift") else nan)
    m = metrics.report(z, grid.neighbours, grid.arc_dist, grid.area, is_sink=~land,
                       ease=grid.ease,
                       channel_threshold_km2=float(np.median(grid.area) * 40))
    out["basin_theta"], out["hack_h"] = m["basin_theta_median"], m["hack_h"]

    out["lake_share"] = share(fields["lake_mask"]) if has("lake_mask") else nan
    out["endorheic_share"] = share(fields["endorheic"]) if has("endorheic") else nan
    out["max_discharge"] = (float(np.max(fields["discharge_km3_per_yr"]))
                            if has("discharge_km3_per_yr") else nan)

    rain = ("median_rain_mm", "log10_sd_rain", "wettest5_share", "interior_coast_ratio")
    out.update(dict.fromkeys(rain, nan))
    if has("precipitation_mm"):
        p = np.asarray(fields["precipitation_mm"], dtype=np.float64)
        pl, al = p[land], area[land]
        out["median_rain_mm"] = climate._area_median(p, grid.area, land)
        out["log10_sd_rain"] = float(np.log10(np.maximum(pl, 1e-3)).std())
        order = np.argsort(pl)[::-1]
        wet = np.cumsum(al[order]) <= 0.05 * land_area
        out["wettest5_share"] = float((pl * al)[order][wet].sum() / (pl * al).sum())
        dist = np.empty(grid.cell_count, dtype=np.float32)
        plates.boundary_distance(~land, grid.xyz, grid.radius_km, dist,
                                 np.empty(grid.cell_count, dtype=np.int32), 1e9)
        inner, shore = land & (dist >= INTERIOR_KM), land & (dist <= COAST_KM)
        if inner.any() and shore.any():
            out["interior_coast_ratio"] = float(
                np.average(p[inner], weights=area[inner])
                / np.average(p[shore], weights=area[shore]))

    out["ice_share"] = (share(fields["glacier"]) if has("glacier")
                        else share(fields["biome"] == biomes.ICE) if has("biome") else nan)
    k = fields.get("koppen")
    for letter in "ABCDE":
        codes = [c for c, name in koppen.NAMES.items() if name.startswith(letter)]
        out[f"koppen_{letter}"] = nan if k is None else share(np.isin(k, codes))
    if has("biome"):
        for code, name in biomes.NAMES.items():
            if code != biomes.OCEAN:
                out[f"biome_{name}"] = share(fields["biome"] == code)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("worlds", nargs="+", help="world directories holding world.npz")
    ap.add_argument("--hash", action="store_true", help="print only each world's field hash")
    ap.add_argument("--json", help="also write the table to this file")
    args = ap.parse_args()

    from generate_world import load_world_grid

    table = {}
    for w in args.worlds:
        path = pathlib.Path(w) / "world.npz"
        if args.hash:
            with np.load(path, allow_pickle=False) as d:
                print(field_hash({k: d[k] for k in d.files if k.startswith("field_")}), w)
            continue
        # At the radius the world was made at: areas and distances are in its kilometres.
        grid = load_world_grid(w)
        table[pathlib.Path(w).name] = stats(*export.load_native(path, grid=grid,
                                                                     monthly=False))
    if not table:
        return
    print(f"{'':32s}" + "".join(f"{w[:14]:>16s}" for w in table))
    for key in dict.fromkeys(k for s in table.values() for k in s):
        print(f"{key:32s}" + "".join(f"{s.get(key, float('nan')):16.4g}"
                                     for s in table.values()))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
