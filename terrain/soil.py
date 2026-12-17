"""Stage 7c: soil, from what lies under a place and what falls on it.

Ten classes, decided by the first rule that matches. Water gathers peat and rivers lay down
alluvium whatever the rock; on steep ground soil leaves as fast as it forms; lava and
limestone make soils of their own; and on ordinary rock the climate decides. Every limit is
JUDGEMENT, set so that the classes fall where they do on Earth.
"""

from __future__ import annotations

import numpy as np

from terrain import lithology

NONE, PEAT, ALLUVIUM, THIN, VOLCANIC, DESERT, CALCAREOUS, LATERITE, PODZOL, LOAM = range(10)

NAMES = {
    NONE: "none", PEAT: "peat", ALLUVIUM: "alluvium", THIN: "thin upland",
    VOLCANIC: "volcanic", DESERT: "desert", CALCAREOUS: "calcareous",
    LATERITE: "laterite", PODZOL: "podzol", LOAM: "loam",
}

COLOURS = {
    NONE: (0.75, 0.80, 0.85), PEAT: (0.22, 0.17, 0.13), ALLUVIUM: (0.62, 0.54, 0.33),
    THIN: (0.60, 0.60, 0.58), VOLCANIC: (0.28, 0.26, 0.30), DESERT: (0.88, 0.78, 0.56),
    CALCAREOUS: (0.80, 0.78, 0.66), LATERITE: (0.70, 0.32, 0.20),
    PODZOL: (0.56, 0.52, 0.48), LOAM: (0.45, 0.33, 0.21),
}


THIN_STEEP_SHARE = 0.5      # steep part of the ground outside the floor that makes THIN


def classify(land, lake, ice, wetland, rock, sediment_m, slope, temperature_c,
             precipitation_mm, steep_share=None):
    """(N,) uint8 soil code. First match wins; 0 only on water and ice.

    `steep_share`, where given (Earth-size worlds), is the part of the ground outside the
    valley floor that is steep, cold ground included: `shares.steep_fraction`, not
    share_steep / (1 - share_floor), which has the cold taken out and so is about 0 on a
    mountain above the tree line. It replaces `slope` in the THIN rule: THIN where it is
    `THIN_STEEP_SHARE` or more. A 10 km cell's mean slope says little about how much of it
    soil can stay on. The soil then describes the ground outside the floor; the floor itself
    counts as alluvium.
    """
    t, r = np.asarray(temperature_c), np.asarray(precipitation_mm)
    rock, wet = np.asarray(rock), np.asarray(wetland, dtype=bool)
    bare = ~np.asarray(land, dtype=bool) | np.asarray(lake, dtype=bool) | np.asarray(
        ice, dtype=bool)
    rules = [
        (bare, NONE),
        (wet & (t < 18.0), PEAT),
        (wet | (np.asarray(sediment_m) >= 2.0), ALLUVIUM),
        ((np.asarray(slope) >= 0.25) if steep_share is None
         else (np.asarray(steep_share) >= THIN_STEEP_SHARE), THIN),
        (rock == lithology.VOLCANIC, VOLCANIC),
        (r < 250.0, DESERT),
        (rock == lithology.CARBONATE, CALCAREOUS),
        ((t >= 22.0) & (r >= 1200.0), LATERITE),
        (t < 5.0, PODZOL),
    ]
    return np.select([m for m, _ in rules], [c for _, c in rules], LOAM).astype(np.uint8)
