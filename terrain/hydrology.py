"""Stage 6: lakes, endorheic basins, and the river network.

Depression filling is a numerical device used inside the erosion loop -- it exists so water
has somewhere to go. This stage is where depressions become geography instead: some fill to
their spill point and overflow, and some never fill at all.

THE DISTINCTION THAT MATTERS is exorheic versus endorheic. A basin whose catchment delivers
more water than its lake surface can evaporate fills to the spill elevation and drains
onward; the Great Lakes work this way. A basin in an arid enough setting reaches equilibrium
far below its spill point, where evaporation from the lake surface exactly balances inflow,
and never overflows at all -- the Caspian, the Great Basin, Lake Chad. Filling every
depression to its brim, which is what the erosion loop does internally, turns every one of
those into an overflowing freshwater lake and quietly deletes a whole class of landscape.

Solving it needs a water balance rather than geometry, which is why this stage comes after
climate: runoff is precipitation minus evapotranspiration, and lake evaporation scales with
temperature. Both come from Stage 3.

Sediment is Stage 2's business: its deposition term fills lakes and lays down lowlands
before this stage runs. Deltas do not build out past the shore, because an ocean cell never
becomes land there: what reaches the sea is counted and gone.

MEANDERS are absent for a weaker reason, and it is worth being honest about which. They used
to be dismissed as sub-grid at a 0.1-10 km wavelength against ~10 km cells. That figure was
an Earth-river figure, and it does not carry over: meander wavelength tracks channel width
(Leopold & Wolman, lambda ~ 11w), and this world's channels are metres wide, so its meanders
are hundreds of metres -- a few cells across on the largest rivers, sub-cell on the rest. The
biggest rivers here are therefore wide enough to meander at a resolved scale and do not,
which makes this a gap rather than a resolution limit.

River WIDTH is the encoding: `river_width_m` is metres, and zero means no river. There is no
separate boolean, because `width > 0` is exactly the same test -- the channel threshold puts
a 0.29 m floor under every cell that qualifies, so a mask would have been a second copy of
the same fact. Width stays sub-cell even after the rescale, but for the opposite reason it
used to: cells went from ~10 km to 100 m, and the basins on a 65 km sphere shrank with them,
so `flow.channel_width_m` tops out in the tens of metres. That is precisely why the number is carried
rather than a flag -- nothing downstream can recover a river's size from cell geometry.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit

from terrain import flow, glacial, koppen


@dataclasses.dataclass
class HydrologyParams:
    # Thornthwaite-style annual potential evapotranspiration, mm/yr, from mean annual
    # temperature: 300 + 25T + 0.05T^3. About 300 mm at freezing, 600 at 10 C, 1700 at 25 C.
    pet_base_mm: float = 300.0
    pet_linear: float = 25.0
    pet_cubic: float = 0.05
    pet_max_mm: float = 2500.0
    # A lake counts as endorheic if it settles more than this far below its spill point.
    # Vertical, but cut with the relief budget: basins now hold 50-200 m of depth range
    # where they held 500-2,000 m, so 5 m would be a much stricter test than it was.
    endorheic_margin_m: float = 2.0
    # Channel definition. Its width is `flow.channel_width_m`.
    #
    # Discharge is area x depth / time, so it scales as the radius SQUARED: 0.5 km^3/yr
    # / 98.125^2. That keeps the threshold at the same ~6 cells of drainage it marked at
    # Earth radius, and 6 cells is now 0.05 km^2 -- inside the real 0.01-1 km^2 channel-
    # head band, so the fluvial/hillslope split lands where it physically should.
    channel_threshold_km3_per_yr: float = 5.2e-5
    min_lake_area_km2: float = 0.0415
    # Wetness index above which ground is wetland. Calibrated once so that wetlands cover
    # about 5% of land (Earth 5-8%), and fixed, so dry worlds keep few. n=785, seed 42: 16
    # gives 7.1%, 16.5 5.9%, 17 4.8%, 17.7 3.5%. Smaller worlds are wetter: 17 gave 9% on
    # average at n=256.
    wetland_wetness: float = 17.0
    # A salt flat is ground under this much sediment, flatter than this, where rain is less
    # than this share of PET (0.5 is the dry edge of sub-humid). JUDGEMENT but for the last.
    salt_sediment_m: float = 2.0
    salt_slope: float = 0.01
    salt_aridity: float = 0.5
    # Snow through the year, on the constants the glaciers use.
    snow_threshold_c: float = glacial.GlacialParams.snow_threshold_c
    melt_mm_per_degc_day: float = glacial.GlacialParams.melt_mm_per_degc_day


@dataclasses.dataclass
class Hydrology:
    lake_mask: np.ndarray      # (N,) bool
    lake_level_m: np.ndarray   # (N,) f32, water surface where lake_mask, else nan
    lake_depth_m: np.ndarray   # (N,) f32
    lake_id: np.ndarray        # (N,) i32, -1 off-lake
    endorheic: np.ndarray      # (N,) bool, cells belonging to a terminal lake
    runoff_mm: np.ndarray      # (N,) f32, precipitation minus evapotranspiration
    discharge: np.ndarray      # (N,) f32, km^3/yr accumulated downstream, less lake losses
    river_width_m: np.ndarray  # (N,) f32, 0 where there is no river
    lakes: list                # per lake: id, area, level, spill, endorheic, water balance
    evaporated_km3_per_yr: float = 0.0   # taken by lakes and closed basins together
    # Through the year, when the seasons were given; 0 at sea. Months count from the first
    # solved season, on the clock of `koppen.monthly_from_seasons`.
    flow_peak_month: np.ndarray = None   # (N,) u8, month of the greatest flow
    flow_peak_ratio: np.ndarray = None   # (N,) f32, that month over the mean
    flow_low_ratio: np.ndarray = None    # (N,) f32, the least month over the mean


def potential_evapotranspiration(temperature_c, p: HydrologyParams):
    t = np.clip(np.asarray(temperature_c, dtype=np.float64), -20.0, 40.0)
    pet = p.pet_base_mm + p.pet_linear * t + p.pet_cubic * t**3
    return np.clip(pet, 0.0, p.pet_max_mm)


def runoff_mm(precipitation_mm, temperature_c, p: HydrologyParams):
    """Precipitation minus what the land gives back to the air, on the Budyko curve.

        AET = P / sqrt(1 + (P/PET)^2)        (Turc-Pike)

    The obvious form, AET = min(P, PET), is wrong in a way that matters here: it puts a
    KINK at P = PET and hands back exactly zero runoff everywhere drier than that. Measured
    on an n=128 world, that was 59% of all land -- 92% of the 15-30 degree belt, 84% of
    30-45, and 65% of the tropics -- so the subtropics carried no rivers at all, not thin
    ones. Real catchments do not work that way: rain arrives in events, and some of it runs
    off before the atmosphere can take it back, however arid the annual means look.

    Turc-Pike is the standard smooth alternative and has no free parameter. It approaches
    both physical limits correctly -- AET -> PET when water is plentiful, AET -> P when it
    is not -- but reaches them asymptotically, so runoff is small in a desert instead of
    identically zero. Same world: zero-runoff land 59% -> 0%, mean runoff 530 -> 600 mm.

    That the mean runoff RISES while the deserts get their trickle back is worth reading
    correctly. It is not extra water; this pipeline already produces more land runoff than
    Earth (600 mm against ~315). What it has is the wrong distribution -- see the note on
    `convective_efficiency` in ClimateParams -- and this function is downstream of that.
    """
    pet = potential_evapotranspiration(temperature_c, p)
    pr = np.maximum(np.asarray(precipitation_mm, dtype=np.float64), 0.0)
    ratio = pr / np.maximum(pet, 1e-9)
    return np.maximum(pr - pr / np.sqrt(1.0 + ratio * ratio), 0.0)


def monthly_runoff_share(temperature_season, precipitation_season,
                         p: HydrologyParams = None):
    """(12, N) f32: the share of the year's runoff that leaves in each month. Sums to 1.

    Rain that falls below `snow_threshold_c` waits as snow and melts with the warmth. The
    year is run twice, so that the snow lying at its start is what the last one left. Snow
    that never melts goes out evenly: on a glacier that is ice arriving at its end.

    Only the SHAPE comes from here. The annual total stays `runoff_mm`, which is calibrated.
    Each month weighs `liquid^2 / (liquid + PET/12)`, the same curve in spirit: a month with
    little water gives most of it back to the air, a flood runs off.
    """
    p = p or HydrologyParams()
    n = np.asarray(temperature_season).shape[1]
    out = np.empty((12, n), dtype=np.float32)
    days = 365.25 / 12.0
    for a in range(0, n, koppen.CHUNK):
        s = slice(a, a + koppen.CHUNK)
        seasons = np.asarray(temperature_season)[:, s]
        t = koppen.monthly_from_seasons(seasons)
        rain = koppen.monthly_precipitation(np.asarray(precipitation_season)[:, s])
        frozen = t < p.snow_threshold_c
        can_melt = np.maximum(t, 0.0) * p.melt_mm_per_degc_day * days
        liquid = np.empty_like(t)
        store = np.zeros(t.shape[1])
        for _ in range(2):
            before = store.copy()
            for m in range(12):
                store += np.where(frozen[m], rain[m], 0.0)
                melt = np.minimum(store, can_melt[m])
                store -= melt
                liquid[m] = np.where(frozen[m], 0.0, rain[m]) + melt
        liquid += np.maximum(store - before, 0.0) / 12.0
        pet = potential_evapotranspiration(seasons.mean(axis=0), p) / 12.0
        w = liquid * liquid / np.maximum(liquid + pet, 1e-9)
        total = w.sum(axis=0)
        out[:, s] = np.where(total > 0.0, w / np.where(total > 0.0, total, 1.0), 1.0 / 12.0)
    return out


def _flow_through_the_year(fr, local_volume, share):
    """(peak month, peak ratio, low ratio) of the routed flow, one month at a time.

    Water is routed within its month and lakes do not hold it back, so a river below a large
    lake swings more here than it would.
    """
    n = local_volume.shape[0]
    peak, low, mean = np.full(n, -1.0), np.full(n, np.inf), np.zeros(n)
    month = np.zeros(n, dtype=np.uint8)
    routed = np.empty(n, dtype=np.float64)
    for m in range(12):
        flow.flow_accumulate(fr.order, fr.rec, local_volume * share[m] * 12.0, routed)
        higher = routed > peak
        month[higher] = m
        np.maximum(peak, routed, out=peak)
        np.minimum(low, routed, out=low)
        mean += routed / 12.0
    runs = mean > 0.0
    over = np.where(runs, mean, 1.0)
    return (month, np.where(runs, peak / over, 1.0).astype(np.float32),
            np.where(runs, low / over, 1.0).astype(np.float32))


def wetness_index(drainage_km2, slope, cell_km, precipitation_mm, pet_mm):
    """(N,) f32: how readily ground stays wet. ln(a / slope), scaled by the climate.

    `a` is the drainage area per metre of cell width, in metres: Beven & Kirkby's index of
    where water gathers and cannot leave. That knows nothing of rain, so it is scaled by
    P/PET, capped at 1.5, or a desert floodplain would be a marsh.
    """
    a = np.asarray(drainage_km2, dtype=np.float64) * 1e6 / (cell_km * 1e3)
    steep = np.maximum(np.asarray(slope, dtype=np.float64), 1e-4)
    climate = np.clip(np.asarray(precipitation_mm, dtype=np.float64)
                      / np.maximum(np.asarray(pet_mm, dtype=np.float64), 1.0), 0.0, 1.5)
    return (np.log(np.maximum(a, 1e-9) / steep) * climate).astype(np.float32)


def wetland(wetness, land, lake, ice, threshold):
    """(N,) bool: ground that stays wet, and is neither open water nor under ice."""
    return (np.asarray(land, dtype=bool) & ~np.asarray(lake, dtype=bool)
            & ~np.asarray(ice, dtype=bool) & (np.asarray(wetness) > threshold))


def salt_flat(grid, receiver, discharge, land, lake, ice, sediment_m, slope,
              precipitation_mm, temperature_c, params: HydrologyParams = None):
    """(N,) bool: filled dry basins, whose water dries on them instead of leaving.

    Rivers fill a closed desert basin with sediment up to its rim, so it no longer holds a
    lake (`stage2.deposit_sediment`), but the water balance that would have kept the lake low
    still holds. A connected patch of flat, dry, sediment-covered ground is a salt flat when
    the air can take more from it than reaches it, as rivers and as its own runoff. A desert
    floodplain with a through river fails that, and its salt is washed out.

    It is a label: `discharge` still crosses the flat as if the water went on.
    """
    p = params or HydrologyParams()
    n = grid.cell_count
    receiver, discharge = np.asarray(receiver), np.asarray(discharge, dtype=np.float64)
    rain = np.asarray(precipitation_mm, dtype=np.float64)
    pet = potential_evapotranspiration(temperature_c, p)
    flat = np.ascontiguousarray(
        np.asarray(land, dtype=bool) & ~np.asarray(lake, dtype=bool)
        & ~np.asarray(ice, dtype=bool) & (np.asarray(sediment_m) >= p.salt_sediment_m)
        & (np.asarray(slope) < p.salt_slope) & (rain < p.salt_aridity * pet))
    patch = np.empty(n, dtype=np.int32)
    k = _label_depressions(flat, np.zeros(n, dtype=np.float32),
                           np.ascontiguousarray(grid.neighbours), patch,
                           np.empty(n, dtype=np.int32))
    if k == 0:
        return flat
    area, on = np.asarray(grid.area, dtype=np.float64), patch[flat]
    runoff = runoff_mm(rain, temperature_c, p)
    enters = flat[receiver] & (patch[receiver] != patch)
    arrives = (np.bincount(patch[receiver[enters]], discharge[enters], k)
               + np.bincount(on, (runoff * area)[flat], k) * 1e-6)
    # What open water loses beyond what the ground was already charged, as for lakes.
    dries = np.bincount(on, (np.maximum(pet - (rain - runoff), 0.0) * area)[flat], k) * 1e-6
    salt = (arrives <= dries) & (np.bincount(on, area[flat], k) >= p.min_lake_area_km2)
    out = np.zeros(n, dtype=bool)
    out[flat] = salt[on]
    return out


# Two flooded cells side by side are one lake when their water stands within this of level.
# The fill tilts a lake surface by float32 round-off a cell so that it drains, about 1e-4 m;
# real steps from one depression down into the next are far larger.
SAME_LEVEL_M = 0.01


@njit(cache=True)
def _label_depressions(raised, filled, nbr, labels, stack):
    """Connected cells the fill had to raise, to one water level.

    Connectivity alone is not enough: a depression that spills straight into a lower one
    touches it, and the two are different lakes.
    """
    n = raised.shape[0]
    labels[:] = -1
    n_lab = 0
    for seed in range(n):
        if labels[seed] >= 0 or not raised[seed]:
            continue
        labels[seed] = n_lab
        stack[0] = seed
        sp = 1
        while sp > 0:
            sp -= 1
            c = stack[sp]
            for s in range(nbr.shape[1]):
                j = nbr[c, s]
                if (j >= 0 and raised[j] and labels[j] < 0
                        and abs(filled[j] - filled[c]) < SAME_LEVEL_M):
                    labels[j] = n_lab
                    stack[sp] = j
                    sp += 1
        n_lab += 1
    return n_lab


@njit(cache=True)
def _take_from_river(rec, start, amount, discharge):
    """Remove `amount` from the river at `start` and everywhere below it."""
    i = start
    while True:
        discharge[i] = max(discharge[i] - amount, 0.0)
        if rec[i] == i:
            return
        i = rec[i]


@njit(cache=True)
def _stop_at_lake(cells, rec, labels, wet, discharge, absorbed):
    """In a basin that never fills, take what its lake swallowed off the dry ground beyond.

    `cells` is the depression, donors first. The receivers lead to the spill, so past the
    lake they still carry water that in fact stayed in it.
    """
    for c in cells:
        absorbed[c] = 0.0
    for c in cells:
        passed_on = discharge[c] if wet[c] else absorbed[c]
        r = rec[c]
        if labels[r] == labels[c]:
            absorbed[r] += passed_on
    for c in cells:
        if not wet[c]:
            discharge[c] = max(discharge[c] - absorbed[c], 0.0)


def analyse(grid, z, is_ocean, precipitation_mm, temperature_c,
            params: HydrologyParams = None, temperature_season=None,
            precipitation_season=None) -> Hydrology:
    """Lakes, rivers and the water balance. With the (4, N) seasons, the flow's year too."""
    p = params or HydrologyParams()
    n = grid.cell_count
    z = np.ascontiguousarray(z, dtype=np.float32)
    nbr = np.ascontiguousarray(grid.neighbours)
    arc = np.ascontiguousarray(grid.arc_dist)
    area = np.ascontiguousarray(grid.area)
    is_ocean = np.ascontiguousarray(is_ocean)

    r_mm = runoff_mm(precipitation_mm, temperature_c, p)
    r_mm[is_ocean] = 0.0
    # mm/yr over km^2 -> km^3/yr
    local_volume = (r_mm * 1e-6) * area

    fr = flow.route(z, nbr, arc, area, is_ocean, metrics=False, ease=grid.ease)
    # float64: losses are subtracted from this all the way to the sea.
    discharge = np.empty(n, dtype=np.float64)
    flow.flow_accumulate(fr.order, fr.rec, local_volume.astype(np.float64), discharge)

    months = (None, None, None)
    if temperature_season is not None and precipitation_season is not None:
        months = _flow_through_the_year(
            fr, local_volume.astype(np.float64),
            monthly_runoff_share(temperature_season, precipitation_season, p))
        for arr in months:
            arr[is_ocean] = 0

    raised = np.ascontiguousarray(fr.raised & ~is_ocean)
    labels = np.empty(n, dtype=np.int32)
    n_lab = _label_depressions(raised, fr.filled, nbr, labels, np.empty(n, dtype=np.int32))

    # What standing water takes BEYOND what the ground under it was already charged: runoff
    # is rain less AET, so a lake surface owes PET - AET. Charging it PET in full counted the
    # AET twice and closed basins that get more rain than they can evaporate.
    aet = np.asarray(precipitation_mm, dtype=np.float64) - r_mm
    deficit = np.maximum(potential_evapotranspiration(temperature_c, p) - aet, 0.0)
    lake_loss = deficit * 1e-6 * area                 # km^3/yr if the cell is under water

    lake_level = np.full(n, np.nan, dtype=np.float32)
    lake_mask = np.zeros(n, dtype=bool)
    endorheic = np.zeros(n, dtype=bool)
    closed = np.zeros(n, dtype=bool)                  # depressions that never overflow
    lake_id = np.full(n, -1, dtype=np.int32)
    absorbed = np.empty(n, dtype=np.float64)
    evaporated = 0.0
    lakes = []

    # Every depression's cells, donors first, from one sort rather than a search per label.
    rank = np.empty(n, dtype=np.int64)
    rank[fr.order] = np.arange(n)
    members = np.flatnonzero(raised)
    members = members[np.lexsort((-rank[members], labels[members]))]
    start = np.searchsorted(labels[members], np.arange(n_lab + 1))
    basin_km2 = np.bincount(labels[members], weights=area[members], minlength=n_lab)

    # Highest water first. Water only ever moves to a lower level, so each lake is reached
    # after everything above it has taken its share.
    candidates = [] if n_lab == 0 else np.flatnonzero(basin_km2 >= p.min_lake_area_km2)
    spills = np.array([fr.filled[members[start[k]:start[k + 1]]].max() for k in candidates])
    for at in np.argsort(-spills, kind="stable"):
        lab, spill = candidates[at], float(spills[at])
        cells = members[start[lab]:start[lab + 1]]

        # Everything the catchment delivers, which is what would go over the spill.
        exits = cells[labels[fr.rec[cells]] != lab]
        inflow = float(discharge[exits].sum())

        # Equilibrium level: raise the water until the lake surface loses as much as
        # arrives. Cells are sorted by bed elevation, so the surface at level L covers the
        # cells below L and its loss is the running total.
        by_bed = cells[np.argsort(z[cells], kind="stable")]
        beds = z[by_bed]
        idx = int(np.searchsorted(np.cumsum(lake_loss[by_bed]), inflow))
        if idx >= beds.size:
            level, is_endo = spill, False           # evaporation never catches up: overflows
        else:
            level = float(beds[idx])
            if level >= spill - p.endorheic_margin_m:
                level, is_endo = spill, False
            else:
                is_endo = True

        wet = cells[z[cells] < level]
        # A closed basin keeps all it is given, with or without a lake worth recording.
        loss = inflow if is_endo else min(inflow, float(lake_loss[wet].sum()))
        has_lake = wet.size > 0 and float(area[wet].sum()) >= p.min_lake_area_km2
        if not (has_lake or is_endo):
            continue
        if inflow > 0.0:
            for c, q in zip(exits, discharge[exits] * (loss / inflow)):
                _take_from_river(fr.rec, fr.rec[c], q, discharge)
        evaporated += loss
        if has_lake:
            lake_mask[wet] = True
            lake_level[wet] = level
            lake_id[wet] = len(lakes)
            endorheic[wet] = is_endo
            lakes.append({"id": len(lakes), "cells": int(wet.size),
                          "area_km2": float(area[wet].sum()), "level_m": level,
                          "spill_m": spill, "endorheic": is_endo,
                          "inflow_km3_per_yr": inflow,
                          "evaporation_km3_per_yr": loss,
                          "outflow_km3_per_yr": inflow - loss})
        if is_endo:
            closed[cells] = True
            _stop_at_lake(cells, fr.rec, labels, lake_mask, discharge, absorbed)

    depth = np.zeros(n, dtype=np.float32)
    depth[lake_mask] = lake_level[lake_mask] - z[lake_mask]

    # In a basin that never fills, a cell whose receiver stands above it is on the way to the
    # spill, and no river runs there.
    climbing = closed & (z[fr.rec] > z)
    river = ((discharge >= p.channel_threshold_km3_per_yr) & ~is_ocean & ~lake_mask
             & ~climbing)
    width = np.zeros(n, dtype=np.float32)
    width[river] = flow.channel_width_m(discharge[river])

    return Hydrology(lake_mask=lake_mask, lake_level_m=lake_level, lake_depth_m=depth,
                     lake_id=lake_id, endorheic=endorheic,
                     runoff_mm=r_mm.astype(np.float32),
                     discharge=discharge.astype(np.float32), river_width_m=width,
                     lakes=lakes, evaporated_km3_per_yr=evaporated,
                     flow_peak_month=months[0], flow_peak_ratio=months[1],
                     flow_low_ratio=months[2])
