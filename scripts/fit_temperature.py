"""Fit the Earth-size temperature settings to real land temperatures.

Runs the model's own formula (`climate.temperature`) on the real Earth's latitudes, heights
and coasts and fits it to CRU CL 2.0 (New et al. 2002): 1961-90 monthly means on a 10-minute
grid, 566,262 land points. Needs grid_10min_tmp.dat.gz and grid_10min_elv.dat.gz in --data;
nothing is downloaded. Prints the settings and what is left over; it writes nothing.

    python scripts/fit_temperature.py --data C:/Projects/Data/realclimate

The sea is not fitted: the equator is held at 28 C and the pole at -25 C or warmer, which
keep it near its real temperature, and its yearly swing is held where it was by moving
`sea_seasonal_damping` against `seasonal_gain`. The wind-carried sea warmth
(`ocean_heat_c`), at most 1 C, is left out.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import pathlib
import sys
import types

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import climate, koppen, scale  # noqa: E402
from terrain.grid import R_EARTH_KM, R_WORLD_KM  # noqa: E402

FREE = ("seasonal_gain", "seasonal_continentality", "continentality_scale_km",
        "seasonal_land_share", "lapse_rate_c_per_km", "profile_power", "t_pole_c")
LOW = (0.3, 0.0, 150.0, 0.0, 3.0, 1.0, -25.0)
HIGH = (3.0, 4.0, 3000.0, 6.0, 7.0, 1.3, -20.0)
SEA_SWING = 1.39 * 0.35            # gain x damping before the land-share term: kept


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def read(folder):
    """lat, lon, height (m), (12, n) monthly means, coast distance (km), the land map."""
    def table(name):
        with gzip.open(pathlib.Path(folder) / name, "rt") as f:
            return np.loadtxt(f)

    t, e = table("grid_10min_tmp.dat.gz"), table("grid_10min_elv.dat.gz")

    def key(a):
        return (np.round((a[:, 0] + 90) * 6 - 0.5).astype(int) * 2160
                + np.round((a[:, 1] + 180) * 6 - 0.5).astype(int) % 2160)

    ke = key(e)
    o = np.argsort(ke)
    at = np.minimum(np.searchsorted(ke[o], key(t)), len(o) - 1)
    hit = ke[o][at] == key(t)
    t, z = t[hit], e[o[at[hit]], 2] * 1000.0
    land = np.zeros((1080, 2160), dtype=bool)
    land.ravel()[key(t)] = True
    land[:180] = True                  # Antarctica is missing from the file, not sea
    lab, _ = label(~land)
    sea = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) > 5000)) & ~land
    r, c = np.nonzero(sea)
    tree = cKDTree(_xyz((r + 0.5) / 6 - 90, (c + 0.5) / 6 - 180))
    chord, _ = tree.query(_xyz(t[:, 0], t[:, 1]), workers=-1)
    return t[:, 0], t[:, 1], z, t[:, 2:].T, 2 * R_EARTH_KM * np.arcsin(chord / 2), land


def land_share(lat, lon, land, km):
    """`climate.land_share` of the real land map, read at the data's points."""
    r, c = np.divmod(np.arange(land.size), land.shape[1])
    la = np.concatenate([(r + 0.5) / 6 - 90, lat])
    g = types.SimpleNamespace(
        lat=la, lon=np.concatenate([(c + 0.5) / 6 - 180, lon]), radius_km=R_EARTH_KM,
        area=np.concatenate([np.cos(np.radians(la[:land.size])), np.zeros(lat.size)]))
    return climate.land_share(g, np.concatenate([land.ravel(), np.ones(lat.size, bool)]),
                              km)[land.size:]


def months(p, lat, z, coast, share):
    g = types.SimpleNamespace(lat=lat)
    mean = climate._mean_annual_insolation(lat, p)
    on = np.ones(lat.size, dtype=bool)
    return koppen.monthly_from_seasons(np.array([
        climate.temperature(g, z, coast, p, mean_insol=mean, land_mask=on, land_share=share,
                            decl_deg=climate.declination_deg(f * p.days_per_year, p))[0]
        for f in climate.SEASON_PHASE]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=40_000)
    args = ap.parse_args()
    lat, lon, z, real, coast, land = read(args.data)
    w = np.cos(np.radians(lat))
    goal = np.array([real.mean(0), real.max(0), real.min(0)])
    i = np.random.default_rng(0).choice(lat.size, args.sample, replace=False, p=w / w.sum())
    start = scale.earth().climate
    earth = R_EARTH_KM / R_WORLD_KM

    def show(p, share, title):
        m = months(p, lat, z, coast, share)
        e = np.array([m.mean(0), m.max(0), m.min(0)]) - goal
        print(f"\n{title}\n  all land, annual / warmest / coldest month: bias "
              + " / ".join(f"{np.average(x, weights=w):+.2f}" for x in e) + "  rms "
              + " / ".join(f"{np.sqrt(np.average(x * x, weights=w)):.2f}" for x in e)
              + f"  polar {np.average(m.max(0) < 10, weights=w):.3f} "
                f"(real {np.average(goal[1] < 10, weights=w):.3f})")
        low = z < 300
        for a in range(-60, 80, 10):
            k = low & (lat >= a) & (lat < a + 10)
            if k.sum() >= 150:
                print(f"  {a:4d} {k.sum():6d}  annual {e[0][k].mean():+5.1f}  warmest "
                      f"{e[1][k].mean():+5.1f}  coldest {e[2][k].mean():+5.1f}")
        edges = (0, 300, 1000, 2000, 3500, 9000)
        print("  annual error by height: " + ", ".join(
            f"{a}-{b} m {np.average(e[0][k], weights=w[k]):+.1f}"
            for a, b in zip(edges, edges[1:]) if (k := (z >= a) & (z < b)).any()))

    def km(p):                         # the stored scale is the small planet's
        return dataclasses.replace(p, continentality_scale_km=p.continentality_scale_km * earth)

    show(km(start), land_share(lat, lon, land, start.land_share_km), "settings in use")
    for share_km in (1000.0, 2000.0, 3000.0):
        share = land_share(lat, lon, land, share_km)

        def at(x):
            return dataclasses.replace(start, t_equator_c=28.0, land_share_km=share_km,
                                       **dict(zip(FREE, map(float, x))))

        def left(x):
            m = months(at(x), lat[i], z[i], coast[i], share[i])
            return (np.array([m.mean(0), m.max(0), m.min(0)]) - goal[:, i]).ravel()

        x0 = (0.8, 0.5, 600.0, 1.5, 4.2, 1.1, -24.0)
        fit = least_squares(left, x0, bounds=(LOW, HIGH), x_scale=np.abs(x0), loss="soft_l1",
                            f_scale=3.0, diff_step=1e-3)
        p = at(fit.x)
        show(p, share, f"land share within {share_km:.0f} km, cost {fit.cost:.0f}: "
             + ", ".join(f"{k} {v:.3f}" for k, v in zip(FREE, fit.x))
             + f"; stored scale {p.continentality_scale_km / earth:.2f}"
             + f", sea_seasonal_damping {SEA_SWING / p.seasonal_gain:.3f}")


if __name__ == "__main__":
    main()
