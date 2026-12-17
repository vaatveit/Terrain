"""Earth-size rain settings measured on one saved world, for the design's Part 2 table.

Loads data/earth_retuned_n2_n785_s42.npz (seed 42, slope exponent 2, made on the grid from
`earth_radius.load_grid(785, earth=True)`), solves the seasonal climate once per setting on
its heights, and prints per setting:

    neighbours whose rain differs 2x or more   land-land edges            pass <= 5%
    mean land rain, mm                         area-weighted
    wettest 1% of land gets at least, mm       99th percentile of cells   pass <= 7,000
    total river flow, km^3/yr                  hydrology.runoff_mm x area pass 30,000-60,000
    largest river, km^3/yr                     hydrology.analyse
    Koppen B                                   share of land area         pass 20-40%
    ratio                                      land median / mean, year   pass >= 0.03
    first-solve ratio                          the same, on raw crust     pass >= 0.03

The first-solve ratio is taken on the unanchored seasons, so the check is reported rather
than raised; `climate.MIN_ANCHOR_RATIO` is never changed. About 2 minutes a solve.

Run:  .venv\\Scripts\\python.exe spikes\\earth_rain.py
      .venv\\Scripts\\python.exe spikes\\earth_rain.py now drift20 spread0.25 spread0.5 drift10
"""

import argparse
import dataclasses
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spikes import earth_radius as er  # noqa: E402
from terrain import climate, coupled, hydrology, koppen, scale, stage1  # noqa: E402

WORLD = ROOT / "data" / "earth_retuned_n2_n785_s42.npz"
SEED = 42
ARID = (koppen.BWH, koppen.BWK, koppen.BSH, koppen.BSK)


def settings():
    """Named settings: the Earth values (drift 30 km), the plan's first value (drift 20 km)
    and the fallbacks it lists, which were tried on drift 20."""
    e = scale.earth().climate
    r = dataclasses.replace
    d20 = r(e, rain_drift_km=20.0)
    return {
        "now": climate.ClimateParams(),
        "earth": e,
        "drift20": d20,
        "spread0.25": r(d20, rain_drift_spread=0.25),
        "spread0.5": r(d20, rain_drift_spread=0.5),
        "drift10": r(e, rain_drift_km=10.0),
        "mean900": r(e, target_mean_precip_mm=900.0),
        "mean1000": r(e, target_mean_precip_mm=1000.0),
    }


def land_edges(nbr, land):
    i = np.repeat(np.arange(nbr.shape[0]), nbr.shape[1])
    j = nbr.ravel()
    ok = (j >= 0) & (i < j)
    i, j = i[ok], j[ok]
    ok = land[i] & land[j]
    return i[ok], j[ok]


def ratio(p, area, land):
    mean = np.average(p[land].astype(np.float64), weights=area[land])
    return climate._area_median(p, area, land) / mean


def first_solve_ratio(g, z, land, p):
    """Land median / mean of the year's unanchored rain, as compute_seasons would check it."""
    setup = climate.ClimateSetup(g, land, p)
    decls = [climate.declination_deg(f * p.days_per_year, p) for f in climate.SEASON_PHASE]
    rain = np.mean([climate.compute_climate(g, z, land, p, decl_deg=d, anchor=False,
                                            setup=setup).precipitation_mm for d in decls],
                   axis=0)
    return ratio(rain, g.area, land)


def measure(g, z, land, q, edges, hp, p):
    area = g.area.astype(np.float64)
    c = climate.compute_seasons(g, z, land, p, discharge=q)
    rain, t = c.precipitation_mm.astype(np.float64), c.temperature_c
    i, j = edges
    jump = np.abs(np.log(np.maximum(rain[i], 1e-3) / np.maximum(rain[j], 1e-3)))
    flow = float((hydrology.runoff_mm(rain, t, hp)[land] * 1e-6 * area[land]).sum())
    river = float(hydrology.analyse(g, z, ~land, rain.astype(np.float32), t,
                                    hp).discharge[land].max())
    kop = koppen.classify(c.temperature_season, c.precipitation_season, land, g.lat,
                          annual_precip_mm=c.precipitation_mm)
    arid = float(area[land & np.isin(kop, ARID)].sum() / area[land].sum())
    return dict(jump=float((jump > np.log(2.0)).mean()),
                mean=float(np.average(rain[land], weights=area[land])),
                wet1=float(np.percentile(rain[land], 99)), flow=flow, river=river,
                arid=arid, ratio=float(ratio(rain, area, land)))


def passes(r):
    return {"neighbours": r["jump"] <= 0.05, "wettest": r["wet1"] <= 7000.0,
            "flow": 30000.0 <= r["flow"] <= 60000.0, "koppen B": 0.20 <= r["arid"] <= 0.40,
            "ratio": r["ratio"] >= climate.MIN_ANCHOR_RATIO,
            "first ratio": r["first"] >= climate.MIN_ANCHOR_RATIO}


def main():
    named = settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", default=["earth"], choices=list(named))
    args = ap.parse_args()

    g = er.load_grid(785, earth=True)
    d = np.load(WORLD)
    z, land = d["z"], d["land"].astype(bool)
    hp = scale.earth().hydrology
    q = coupled.routed_discharge(
        g, z, coupled.discharge_weight(g.area, d["precipitation_mm"], land), ~land)
    edges = land_edges(np.ascontiguousarray(g.neighbours), land)
    e = scale.earth()
    crust = stage1.generate_crust_tectonic(g, e.crust, plate_params=e.plates, seed=SEED)

    rows = {}
    for name in args.names:
        start = time.time()
        p = named[name]
        r = measure(g, z, land, q, edges, hp, p)
        r["first"] = float(first_solve_ratio(g, crust.elevation, crust.land_mask, p))
        rows[name] = r
        fails = [k for k, ok in passes(r).items() if not ok]
        print(f"{name:11s} nb2x {r['jump']:6.1%}  mean {r['mean']:6,.0f}  "
              f"wettest1% {r['wet1']:7,.0f}  flow {r['flow']:8,.0f}  "
              f"largest {r['river']:7,.0f}  B {r['arid']:5.1%}  ratio {r['ratio']:.3f}  "
              f"first {r['first']:.3f}  {'PASS' if not fails else 'fails: ' + ', '.join(fails)}"
              f"  ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
