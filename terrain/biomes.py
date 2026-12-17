"""Stage 7: biome classification from temperature and precipitation.

Given the four solved seasons, `classify` counts the dry and the warm months and reads the
biome off a table (`from_months`). Without them it falls back on the Whittaker diagram, mean
annual temperature against annual precipitation. `koppen.py` holds Koppen-Geiger, which names
the climate rather than what grows in it.

This stage is nearly free, because Stage 3 already computed both axes. That is the whole
reason it is worth doing before the remaining erosion stages: it turns the climate fields
from numbers into something you can look at and immediately judge.

Two things the classification needs beyond the climate:

  * Permanent ice, which the diagram has no cell for. It comes from `glacial.ice_cover`,
    the balance of snowfall against melt that Stage 5 erodes with.
  * A guard for the fact that Whittaker's axes are not independent in practice. Very cold
    air cannot hold much moisture, so the cold-and-wet corner of the diagram is nearly
    empty in reality and any terrain that lands there is telling you the climate model has
    gone wrong somewhere.
"""

from __future__ import annotations

import numpy as np

from terrain import hydrology, koppen

OCEAN = 0
ICE = 1
TUNDRA = 2
BOREAL_FOREST = 3
TEMPERATE_GRASSLAND = 4
WOODLAND_SHRUBLAND = 5
TEMPERATE_SEASONAL_FOREST = 6
TEMPERATE_RAINFOREST = 7
SUBTROPICAL_DESERT = 8
SAVANNA = 9
TROPICAL_SEASONAL_FOREST = 10
TROPICAL_RAINFOREST = 11
# Arid ground outside the tropics. Without these, aridity can only be expressed where it is
# also hot, so the desert class becomes a latitude band by construction and every dry
# temperate region collapses into grassland -- which came out at 23% of land against
# Earth's 9%. The Gobi sits at 43N and Patagonia at 45S; neither is a warm desert.
TEMPERATE_DESERT = 12
COLD_DESERT = 13
# Fresh water. Not a Whittaker class -- it is a surface type, and it wins over whatever
# climate would otherwise have put here, the same way OCEAN does. Salt and fresh water need
# to be told apart by anything reading the map, and elevation cannot do it: an inland basin
# floor sits below sea level just as the abyssal plain does.
LAKE = 14
# Surfaces too: ground that stays wet, and the green strip along a river in dry country.
WETLAND = 15
RIPARIAN = 16
# A desert basin filled with sediment, where water comes in, dries and leaves its salt:
# `hydrology.salt_flat`.
SALT_FLAT = 17
RIPARIAN_WIDTH_M = 2.0   # JUDGEMENT: narrower streams water no strip of their own
_DRY = (SUBTROPICAL_DESERT, TEMPERATE_DESERT, COLD_DESERT, SAVANNA, TEMPERATE_GRASSLAND)

NAMES = {
    OCEAN: "ocean", ICE: "ice", TUNDRA: "tundra", BOREAL_FOREST: "boreal forest",
    TEMPERATE_GRASSLAND: "temperate grassland", WOODLAND_SHRUBLAND: "woodland/shrubland",
    TEMPERATE_SEASONAL_FOREST: "temperate seasonal forest",
    TEMPERATE_RAINFOREST: "temperate rainforest", SUBTROPICAL_DESERT: "subtropical desert",
    SAVANNA: "savanna", TROPICAL_SEASONAL_FOREST: "tropical seasonal forest",
    TROPICAL_RAINFOREST: "tropical rainforest",
    TEMPERATE_DESERT: "temperate desert", COLD_DESERT: "cold desert",
    LAKE: "lake", WETLAND: "wetland", RIPARIAN: "riparian",
    SALT_FLAT: "salt flat",
}

# Map colours, roughly the conventional ones so the render reads without a legend.
COLOURS = {
    OCEAN: (0.09, 0.20, 0.42), ICE: (0.94, 0.96, 0.98),
    TUNDRA: (0.60, 0.62, 0.55), BOREAL_FOREST: (0.20, 0.38, 0.29),
    TEMPERATE_GRASSLAND: (0.79, 0.76, 0.45),
    WOODLAND_SHRUBLAND: (0.65, 0.62, 0.32),
    TEMPERATE_SEASONAL_FOREST: (0.35, 0.55, 0.26),
    TEMPERATE_RAINFOREST: (0.16, 0.45, 0.33),
    SUBTROPICAL_DESERT: (0.85, 0.72, 0.48),
    SAVANNA: (0.72, 0.70, 0.33),
    TROPICAL_SEASONAL_FOREST: (0.38, 0.62, 0.24),
    TROPICAL_RAINFOREST: (0.13, 0.42, 0.16),
    TEMPERATE_DESERT: (0.76, 0.64, 0.44),
    COLD_DESERT: (0.68, 0.65, 0.58),
    # Deliberately lighter and cooler than OCEAN's navy: the two are adjacent on the map and
    # the whole point of the class is that you can tell them apart at a glance.
    LAKE: (0.29, 0.53, 0.75),
    WETLAND: (0.33, 0.50, 0.47), RIPARIAN: (0.46, 0.66, 0.27),
    SALT_FLAT: (0.93, 0.87, 0.83),
}


def snowline_m(lat_deg, equatorial_m=4900.0, polar_m=0.0):
    """Elevation of permanent snow, by latitude.

    Roughly 4900 m at the equator falling to sea level near the poles. Not linear in
    latitude -- the maximum actually sits near 25 degrees over the subtropical deserts,
    because snowline tracks dryness as much as temperature, but cos(lat) is close enough
    for a first pass and monotonic, which keeps the ice caps where they belong.

    THESE ARE EARTH'S METRES ON A WORLD THAT TRADED ABSOLUTE METRES AWAY, so the elevation
    branch of the ice test is currently dead. Production peaks are 2,428 m, which only clears
    this snowline poleward of 49.8 degrees; on an n=128 fixture peaking at 347 m it takes 79
    degrees, and the measured count of land cells above their own snowline is exactly ZERO.
    Every ICE cell the classifier assigns comes from the -12 C floor in `classify` instead,
    which is 11.3% of land on that fixture. High-altitude ice -- the thing this function
    exists to add, and what makes mountains read as mountains -- does not occur.

    Left as Earth's figures deliberately. Scaling the snowline down to this world's relief
    would paint ice on ground that is 300 m above the sea and 10 C above freezing, which is
    worse than having none: the temperature field is the honest authority on where ice
    belongs, and it is already consulted. This is the same accounting gap recorded for the
    lapse rate in climate.py -- elevation is an EMERGENT field, and the rescale's three-class
    parameter table has no row for those.
    """
    # Clip before the fractional power: cos comes back very slightly negative at the poles
    # from rounding, and a negative base to a fractional exponent is NaN, which would then
    # compare false against every elevation and silently leave the ice caps unmarked.
    c = np.clip(np.cos(np.radians(lat_deg)), 0.0, 1.0)
    return polar_m + (equatorial_m - polar_m) * c ** 1.6


# Columns: 0-2 dry months, 3-6, 7-9, 10-12.
_BY_MONTHS = np.array([
    [TROPICAL_RAINFOREST, TROPICAL_SEASONAL_FOREST, SAVANNA, SUBTROPICAL_DESERT],
    [TEMPERATE_SEASONAL_FOREST, WOODLAND_SHRUBLAND, TEMPERATE_GRASSLAND, TEMPERATE_DESERT],
    [BOREAL_FOREST, BOREAL_FOREST, COLD_DESERT, COLD_DESERT],
    [TUNDRA, TUNDRA, TUNDRA, COLD_DESERT],
], dtype=np.uint8)


def from_months(t_month, p_month, pet_mm):
    """Biome from twelve months of temperature and rain, (12, N), and the year's PET.

    What grows is set by how long the ground is dry and how long it is warm, which annual
    means cannot say: 1,200 mm spread over a tropical year grows forest, and the same rain
    in five months grows grass. A dry month has less rain than half of PET/12. The limits
    are JUDGEMENT, from how the length of the dry season separates forest from savanna.

    Savanna starts at 5 dry months, where the next class elsewhere starts at 7. The seasonal
    tropics here mostly have 4 to 6, and at 7 they left savanna on 0.3% of land.
    """
    t_month, p_month = np.asarray(t_month), np.asarray(p_month)
    dry = (p_month < np.asarray(pet_mm) / 24.0).sum(axis=0)
    warm = (t_month >= 10.0).sum(axis=0)
    mean, rain = t_month.mean(axis=0), p_month.sum(axis=0)
    row = np.where(t_month.min(axis=0) >= 18.0, 0,
                   np.where(warm == 0, 3, np.where((warm >= 4) & (mean >= 5.0), 1, 2)))
    out = _BY_MONTHS[row, np.where(row == 0, np.searchsorted([2, 4, 9], dry),
                                   np.searchsorted([2, 6, 9], dry))]
    out[(out == TEMPERATE_SEASONAL_FOREST) & (rain >= 1800.0)] = TEMPERATE_RAINFOREST
    out[(out == TEMPERATE_DESERT) & (mean >= 18.0)] = SUBTROPICAL_DESERT
    return out


def _from_seasons(temperature_season, precipitation_season):
    t, p = np.asarray(temperature_season), np.asarray(precipitation_season)
    out = np.empty(t.shape[1], dtype=np.uint8)
    hp = hydrology.HydrologyParams()
    for a in range(0, out.size, koppen.CHUNK):
        s = slice(a, a + koppen.CHUNK)
        out[s] = from_months(
            koppen.monthly_from_seasons(t[:, s]), koppen.monthly_precipitation(p[:, s]),
            hydrology.potential_evapotranspiration(t[:, s].mean(axis=0), hp))
    return out


def classify(temperature_c, precipitation_mm, land_mask, elevation_m=None, lat_deg=None,
             lake_mask=None, ice_mask=None, temperature_season=None,
             precipitation_season=None, wetland=None, river_width_m=None,
             neighbours=None, salt_flat=None, riparian=None):
    """Whittaker classification, plus permanent ice and open water.

    With the (4, N) seasons the climate class comes from `from_months`; without them, from
    the annual means.

    Surfaces then cover it, highest first: ocean, lake, ice, `wetland`, `salt_flat`,
    riparian. Riparian is a river at least `RIPARIAN_WIDTH_M` wide, and the cells beside it,
    in dry country. Where a `riparian` mask is given (Earth-size worlds: valley floor on at
    least half the cell) it replaces that rule, still only in dry country, and
    `river_width_m` and `neighbours` play no part in it.

    `ice_mask` is `glacial.ice_cover`, and where it is given it is the only ice there is.
    Without it, ice is anywhere below -12 C or above the local snowline -- a stand-in for
    callers with no seasonal climate, which knows nothing about snowfall.
    """
    t = np.asarray(temperature_c, dtype=np.float64)
    p = np.asarray(precipitation_mm, dtype=np.float64)
    out = np.full(t.shape, OCEAN, dtype=np.uint8)

    warm = t >= 20.0
    temperate = (t >= 5.0) & (t < 20.0)
    cold = (t >= -5.0) & (t < 5.0)
    frigid = t < -5.0

    # Tropical
    out[warm & (p < 250)] = SUBTROPICAL_DESERT
    out[warm & (p >= 250) & (p < 1500)] = SAVANNA
    out[warm & (p >= 1500) & (p < 2500)] = TROPICAL_SEASONAL_FOREST
    out[warm & (p >= 2500)] = TROPICAL_RAINFOREST

    # Temperate. The arid cut-offs sit below textbook Whittaker (which puts temperate
    # desert nearer 250 mm) because this pipeline's precipitation carries a heavy dry tail
    # -- land p25 is about 15 mm against Earth's ~250 -- so absolute thresholds
    # over-assign aridity. Note that lowering them barely helps: temperate desert only
    # falls from 20% of land to 16% between cut-offs of 200 mm and 80 mm. The real cause
    # is the Stage 3 precipitation skew, not the classification.
    out[temperate & (p < 120)] = TEMPERATE_DESERT
    out[temperate & (p >= 120) & (p < 400)] = TEMPERATE_GRASSLAND
    out[temperate & (p >= 400) & (p < 900)] = WOODLAND_SHRUBLAND
    out[temperate & (p >= 900) & (p < 1800)] = TEMPERATE_SEASONAL_FOREST
    out[temperate & (p >= 1800)] = TEMPERATE_RAINFOREST

    # Cold. Below this there is not enough water for closed-canopy forest.
    out[cold & (p < 90)] = COLD_DESERT
    out[cold & (p >= 90)] = BOREAL_FOREST

    out[frigid] = TUNDRA

    if temperature_season is not None and precipitation_season is not None:
        out = _from_seasons(temperature_season, precipitation_season)

    if riparian is not None:
        out[np.asarray(riparian, dtype=bool) & np.isin(out, _DRY)] = RIPARIAN
    elif river_width_m is not None:
        river = np.asarray(river_width_m) >= RIPARIAN_WIDTH_M
        bank = river
        if neighbours is not None:
            nbr = np.asarray(neighbours)
            bank = river | (river[nbr] & (nbr >= 0)).any(axis=1)
        out[bank & np.isin(out, _DRY)] = RIPARIAN
    if salt_flat is not None:
        out[np.asarray(salt_flat, dtype=bool)] = SALT_FLAT
    if wetland is not None:
        out[np.asarray(wetland, dtype=bool)] = WETLAND

    if ice_mask is not None:
        ice = np.asarray(ice_mask, dtype=bool)
    else:
        ice = t < -12.0
        if elevation_m is not None and lat_deg is not None:
            ice |= np.asarray(elevation_m) > snowline_m(np.asarray(lat_deg))
    out[ice] = ICE

    out[~np.asarray(land_mask)] = OCEAN
    # Lakes last. They sit on the land side of the mask, so they must be painted after the
    # ocean sweep or that line would have to know about them. Ice wins nothing here: a
    # frozen lake is still a lake, and the surface type is what this class exists to record.
    if lake_mask is not None:
        out[np.asarray(lake_mask)] = LAKE
    return out


def summary(biome, area, land_mask):
    """Share of land area by biome, largest first."""
    land = np.asarray(land_mask)
    total = float(area[land].sum())
    rows = []
    for code, name in NAMES.items():
        if code == OCEAN:
            continue
        m = land & (biome == code)
        if not m.any():
            continue
        rows.append((name, float(area[m].sum()) / total))
    return sorted(rows, key=lambda r: -r[1])
