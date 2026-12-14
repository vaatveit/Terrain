"""Stage 5: glacial erosion.

Glacial erosion is the only one of the survey's four secondary processes that is implemented,
and the reason is no longer the one this docstring used to give. At the old 9.81 km cells the
other three were flatly sub-grid; at 100 m cells they are not, and the honest statement is
that they are unbuilt rather than impossible:

  * Thermal talus needs the slope between two cells to exceed the angle of repose. At 9.81 km
    cells, 33 degrees was 6,371 m of drop between neighbours and no cell pair could ever
    qualify. At 100 m cells it is 65 m, which mountain terrain clears easily -- the shipped
    world measures p99 62.5 degrees and max 83.7. So a large share of the steep ground sits
    PAST repose and stays there, because nothing removes it. This is the biggest gap here.
  * Dunes (0.05-2 km) and cirques (0.5-3 km) were two to four orders of magnitude below the
    old grid and are now resolved. Wave-cut notches are metre-scale and remain marginal.

Glacial erosion is still the one worth building first, because its signature spans the scales
this world can hold -- U-shaped troughs at 1-10 km and fjords at 20-200 km -- and because the
survey calls it "unmistakably wrong if absent from high-latitude or high-altitude maps". Note
the trade ran the other way at the top of the range: ice sheets are 500-4,000 km features and
this sphere is 64.9 km in radius, so continental glaciation is no longer something this world
can express. See terrain-algorithms.md, "Stage 5: secondary erosion", for the full table.

THE ONE THING THAT MAKES GLACIAL TERRAIN LOOK GLACIAL, at this resolution, is that ice can
carve below its own outlet. Rivers cannot: water needs a downhill path, so the fluvial
solver forbids cutting below the receiver, and every fluvial valley drains monotonically to
the sea. Ice is driven by its SURFACE slope, not the bed, so a glacier will happily gouge a
closed basin and flow up out of it. That is what overdeepenings, fjord sills and the lake
districts of formerly glaciated shields are. Allowing it here -- and only here -- is what
separates the two erosion styles, and the depressions it leaves become lakes when Stage 6
runs its fill.

The mass balance and flux model is deliberately simple: accumulate the snow of the
Stage 3 cold months, melt it by the warmth of the warm ones, route ice down the existing flow
graph, and erode as a power law on ice flux. This is not a shallow-ice-approximation
solver; it is the abrasion law with a plausible flux, which is what the resolved scales can
actually support.

WHAT THIS DOES AND DOES NOT DELIVER, measured. It reliably confines erosion to cold ground:
mean lowering under ice against 0.00 m off it, with a handful of exceptions where routing
shifted mid-run. It does NOT reliably flatten channel long profiles. That is the
textbook glacial signature and it did not survive measurement -- concavity in glaciated
channels went 0.507 -> 0.408 at n=256 (flattening, as predicted) but 0.559 -> 0.631 at
n=128 (steepening). The sign flips with resolution, so concavity is not a usable glacial
diagnostic at continental cell sizes and no test asserts it. Overdeepenings do form once the
driving slope is regional; the count of "only a handful of cells" was measured at 30 km
spacing, where a 1-50 km feature was at the edge of what the grid could hold, and has not
been re-measured since the rescale put 10 to 500 cells across the same feature.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit

from terrain import flow, koppen


@dataclasses.dataclass
class GlacialParams:
    # Mass balance: what snows in a year less what melts, month by month. Stage 3's
    # temperature carries the lapse rate, so latitude and altitude are both in it, and its
    # seasons carry the summer, which is what decides. A balance on the annual mean alone
    # (0.35 m of ice per degree below -2 C) glaciated anywhere with a cold enough winter and
    # gave a polar desert as much ice as a wet coast.
    #
    # Rain turns to snow near 1 C of air temperature. The degree-day factor is one number
    # for a surface that is snow first (about 3 mm per C per day in ice-sheet models) and
    # bare ice after (about 8): 5 sits between them. Judgement, within that range.
    snow_threshold_c: float = 1.0
    melt_mm_per_degc_day: float = 5.0
    max_balance_m_per_yr: float = 3.0
    # Abrasion law, E = K * Q_ice^m * S^n. m is lower than the fluvial 0.45 on purpose: a
    # weaker dependence on flux gives a flatter long profile, which is the U-shaped trough
    # with its overdeepened floor rather than a concave river valley.
    #
    # K WAS 2.0e-2 AND THAT WAS TOO HIGH, though not for the reason the old comment implied.
    # It cut 148 m of mean lowering under ice over the 300 kyr run, which is 0.49 mm/yr and
    # sits comfortably inside the published 0.1-10 mm/yr band -- so "calibrated to the band"
    # was true and still wrong. The band spans two orders of magnitude, and which END of it
    # belongs here is a question about this world's relief, not about glaciers in general.
    # The pre-glacial relief budget is 432 m; Earth's glaciated terrain has several km. At
    # 0.49 mm/yr the ice was removing 34% of the world's entire relief in 300 kyr, against
    # the 5-10% that Quaternary glaciation took off Earth's shields.
    #
    # This was invisible until the reflood pass (Stage 5b) went in, because the overdeepened
    # ground stayed dry: it read as odd elevations rather than as a drowned continent.
    #
    # K is a pure incision-depth knob: across a fourfold change the glaciated share and the
    # overdeepening count stay flat. Swept again when the mass balance became snowfall less
    # melt, n=128, 3 passes x 200 steps, seeds 1 / 2 / 3 (peaks 372 / 446 / 770 m):
    #
    #     K        lowering, m    rate, mm/yr          % of relief        land drowned, %
    #     3.0e-3   24 / 15 / 24   0.08 / 0.05 / 0.08    6.5 / 3.4 / 3.1   5.3 / 2.3 / 5.9
    #     4.0e-3   31 / 20 / 31   0.10 / 0.07 / 0.11    8.4 / 4.5 / 4.1   5.7 / 2.5 / 6.4
    #     6.0e-3   45 / 29 / 45   0.15 / 0.10 / 0.15   12.0 / 6.6 / 5.9   6.3 / 2.7 / 7.1
    #     9.0e-3   62 / 42 / 63   0.21 / 0.14 / 0.21   16.6 / 9.4 / 8.1   7.0 / 2.9 / 7.7
    #
    # 6.0e-3 is the lowest value that keeps the rate inside the published band on all three,
    # and it takes 8% of the relief on average, inside Earth's 5-10%. Ice covers 11 / 6 / 12%
    # of land (Earth 10%), where the temperature-only balance covered about half as much
    # again and needed a lower K to avoid scouring it all: 14% of land drowned under that one.
    K: float = 6.0e-3
    m: float = 0.30
    n: float = 1.0
    # Ice flux is volume/time, so it scales as the radius squared: 1e-2 / 98.125^2.
    min_flux_km3_per_yr: float = 1.04e-6   # below this there is snow, not a glacier
    # Baseline over which the driving slope is measured. Long on purpose -- see `abrade`.
    # CELL-scale, not world-scale: it is 12 cells of flow path, which is what made 120 km
    # right at 9.77 km cells and makes 1.22 km right at 100 m. Cell size no longer varies
    # with n, so this is a constant and must NOT be rescaled with the radius.
    slope_baseline_km: float = 1.22
    dt_yr: float = 5.0e3
    steps: int = 60
    # Per-step incision ceiling. Vertical, cut with the relief budget -- and it is a LIVE
    # control, not a safety rail that never trips, which is worth knowing before reading the
    # K table above as though K alone set the rate. Measured on an n=128 world: 7,417 land
    # cells hit this clamp, and the deepest total incision comes out at exactly 8.0 x 60 =
    # 480.00 m, meaning the fastest-eroding cells are clamped on every single step. Wherever
    # that is true the local erosion rate is set here rather than by K * Q^m * S^n, so the two
    # knobs are not independent and a K sweep alone does not describe the model.
    max_incision_per_step_m: float = 8.0


ICE_DENSITY = 917.0     # kg/m^3: mm of water over this is m of ice
DAYS_PER_MONTH = 365.24 / 12.0


def mass_balance(temperature_season, precipitation_season, p: GlacialParams):
    """Net annual ice balance, m of ice a year, from Stage 3's (4, N) seasonal stacks.

    Positive where more snow falls in the cold months than the warm ones can melt. It takes
    cold AND snow: a dry polar interior accumulates a few centimetres, and a place with a
    -10 C mean and a +15 C July loses everything it gets.
    """
    t, r = np.asarray(temperature_season), np.asarray(precipitation_season)
    out = np.empty(t.shape[1], dtype=np.float64)
    for a in range(0, t.shape[1], koppen.CHUNK):
        s = slice(a, a + koppen.CHUNK)
        t_m = koppen.monthly_from_seasons(t[:, s])
        snow = np.where(t_m < p.snow_threshold_c,
                        koppen.monthly_precipitation(r[:, s]), 0.0).sum(axis=0)
        melt = (p.melt_mm_per_degc_day * DAYS_PER_MONTH
                * np.maximum(t_m, 0.0).sum(axis=0))
        out[s] = (snow - melt) / ICE_DENSITY
    return np.clip(out, -p.max_balance_m_per_yr, p.max_balance_m_per_yr)


@njit(cache=True)
def accumulate_ice(order, rec, balance, area_km2, flux):
    """Route ice down the flow graph, melting it out where the balance is negative.

    Clipped at zero on the way down: a glacier that runs out of ice stops, and does not
    resume as a negative flux that would erode in reverse further downstream.
    """
    n = order.shape[0]
    for i in range(n):
        flux[i] = balance[i] * area_km2[i] * 1.0e-3   # m/yr * km^2 -> km^3/yr
    for t in range(n - 1, -1, -1):
        c = order[t]
        if flux[c] < 0.0:
            flux[c] = 0.0
        r = rec[c]
        if r != c:
            flux[r] += flux[c]
    for i in range(n):
        if flux[i] < 0.0:
            flux[i] = 0.0
    return flux


def ice_cover(grid, z, temperature_season, precipitation_season, is_ocean,
              params: GlacialParams = None):
    """Where ice stands on a finished world: (mask, ice flux in km^3/yr).

    One routing of the same balance Stage 5 erodes with, and no erosion, so it answers for
    the coastline and climate that ship whether or not Stage 5 ran. This is the model's one
    definition of ice; the biome map and the exported `glacier` field are both it.
    """
    p = params or GlacialParams()
    is_ocean = np.ascontiguousarray(is_ocean, dtype=np.bool_)
    fr = flow.route(np.ascontiguousarray(z, dtype=np.float32),
                    np.ascontiguousarray(grid.neighbours),
                    np.ascontiguousarray(grid.arc_dist), np.ascontiguousarray(grid.area),
                    is_ocean, metrics=False, slope=False)
    flux = np.empty(grid.cell_count, dtype=np.float64)
    accumulate_ice(fr.order, fr.rec,
                   mass_balance(temperature_season, precipitation_season, p),
                   np.ascontiguousarray(grid.area), flux)
    flux[is_ocean] = 0.0
    return flux >= p.min_flux_km3_per_yr, flux.astype(np.float32)


@njit(cache=True)
def abrade(z, order, rec, driving_slope, flux, is_fixed, K, m, n, dt_yr, min_flux,
           max_incision, out):
    """One explicit abrasion step.

    Two things differ from the fluvial solver, and together they are what let ice do things
    water cannot.

    There is no clamp preventing a cell from being cut below its receiver. Water needs a
    downhill path; ice does not.

    And the driving slope is REGIONAL, measured over a long flow path, not the local drop to
    the receiver. That distinction turned out to be the whole game. With a local slope,
    E goes as S and therefore vanishes exactly as a cell approaches its receiver's
    elevation -- so the bed asymptotes to flat and never crosses, and removing the clamp
    achieves nothing (measured: minimum drop-to-receiver +0.0 m, zero overdeepenings, at
    every erosion rate tried). Physically the local bed slope is the wrong driver anyway:
    ice is driven by its SURFACE slope and will flow over a flat or reversed bed quite
    happily. A regional gradient keeps driving erosion after the local one has closed up,
    which is how overdeepenings, fjord sills and glacial lake basins actually form.
    """
    n_cells = order.shape[0]
    for i in range(n_cells):
        out[i] = z[i]
    for t in range(n_cells):
        i = order[t]
        r = rec[i]
        if is_fixed[i] or r == i or flux[i] < min_flux:
            continue
        slope = driving_slope[i]
        if slope < 0.0:
            slope = 0.0
        e = K * flux[i] ** m * slope ** n * dt_yr
        if e > max_incision:
            e = max_incision
        out[i] = z[i] - e
    return out


@dataclasses.dataclass
class GlacialResult:
    elevation: np.ndarray
    ice_flux: np.ndarray      # km^3/yr
    glaciated: np.ndarray     # bool
    overdeepened: np.ndarray  # bool, cells now below their own outlet
    total_incision_m: float


def erode(grid, z0, temperature_season, precipitation_season, is_ocean,
          params: GlacialParams = None, verbose=False) -> GlacialResult:
    p = params or GlacialParams()
    z = np.ascontiguousarray(z0, dtype=np.float64).copy()
    nbr = np.ascontiguousarray(grid.neighbours)
    arc = np.ascontiguousarray(grid.arc_dist)
    area = np.ascontiguousarray(grid.area)
    is_fixed = np.ascontiguousarray(is_ocean)
    balance = mass_balance(temperature_season, precipitation_season, p)

    n = grid.cell_count
    flux = np.empty(n, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    driving = np.empty(n, dtype=np.float32)
    start = z.copy()
    buffers = flow.RouteBuffers(n)

    for s in range(p.steps):
        zf = z.astype(np.float32)
        fr = flow.route(zf, nbr, arc, area, is_fixed, metrics=False, slope=False,
                        buffers=buffers)
        accumulate_ice(fr.order, fr.rec, balance, area, flux)
        flow.flow_path_slope(fr.filled, fr.rec, fr.step,
                             np.float32(p.slope_baseline_km), driving)
        abrade(z, fr.order, fr.rec, driving.astype(np.float64), flux, is_fixed,
               p.K, p.m, p.n, p.dt_yr, p.min_flux_km3_per_yr,
               p.max_incision_per_step_m, out)
        z, out = out, z
        if verbose and (s % max(1, p.steps // 6) == 0 or s == p.steps - 1):
            g = flux >= p.min_flux_km3_per_yr
            print(f"    step {s:3d}: glaciated {g.mean():6.2%}  "
                  f"max ice flux {flux.max():8.2f} km^3/yr  "
                  f"eroded {float(np.abs(z - start).mean()):6.2f} m mean", flush=True)

    glaciated = flux >= p.min_flux_km3_per_yr
    fr = flow.route(z.astype(np.float32), nbr, arc, area, is_fixed, metrics=False,
                    slope=False, buffers=buffers)
    # A cell sitting below the neighbour it drains into: only ice can make one of these.
    below = np.zeros(n, dtype=bool)
    moving = fr.rec != np.arange(n)
    below[moving] = z[moving] < z[fr.rec[moving]] - 1.0

    return GlacialResult(
        elevation=z.astype(np.float32), ice_flux=flux.astype(np.float32),
        glaciated=glaciated, overdeepened=below & ~is_ocean,
        total_incision_m=float(np.abs(z - start).sum()))
