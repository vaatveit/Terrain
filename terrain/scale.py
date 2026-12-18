"""Planet sizes: one full set of stage parameters for each.

`small` is the 100 m-cell planet every stage default was tuned on (64.9 km radius at
n=785), and is exactly those defaults. `earth` is radius 6,371 km. Its values are the
retuned set in spikes/earth_radius.py, except the stream-power exponents and K, which the
Earth-scale design changes (docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md,
Part 1). The stage defaults stay small, so tests that use them keep their meaning.
"""

from __future__ import annotations

import dataclasses

from terrain import climate, glacial, hydrology, lithology, minerals, plates, stage1, stage2
from terrain.grid import R_EARTH_KM


@dataclasses.dataclass(frozen=True)
class Scale:
    name: str                 # "small" or "earth"
    radius_km: float | None   # None: 100 m cells, so the radius follows n
    crust: stage1.CrustParams
    plates: plates.PlateParams
    lem: stage2.LemParams
    climate: climate.ClimateParams
    glacial: glacial.GlacialParams
    hydrology: hydrology.HydrologyParams
    minerals: minerals.MineralParams
    lithology: lithology.LithologyParams
    max_passes: int           # most erosion passes (coupled.run); --passes is the least
    settle_m: float           # mean |dz| a pass under which erosion counts as settled


# Settings added for Earth size. A small world leaves them out of its record, so its
# files stay as they were before the settings existed.
NEW_SETTINGS: dict[type, tuple[str, ...]] = {
    climate.ClimateParams: ("rain_drift_km", "rain_drift_spread", "target_mean_precip_mm",
                            "aloft_share", "aloft_rainout_km", "profile_power",
                            "seasonal_land_share", "land_share_km", "edge_weighted"),
    stage2.LemParams: ("crossing_spread", "full_subsidence_m_per_myr"),
    plates.PlateParams: ("blend_km", "blend_share", "wander_km"),
}


def small() -> Scale:
    return Scale(name="small", radius_km=None, crust=stage1.CrustParams(),
                 plates=plates.PlateParams(), lem=stage2.LemParams(),
                 climate=climate.ClimateParams(), glacial=glacial.GlacialParams(),
                 hydrology=hydrology.HydrologyParams(), minerals=minerals.MineralParams(),
                 lithology=lithology.LithologyParams(), max_passes=3, settle_m=0.0)


def earth() -> Scale:
    return Scale(
        name="earth", radius_km=R_EARTH_KM,
        # spikes/earth_radius.py: CRUST_THICKNESS and MIN_ISLAND_AREA_KM2.
        crust=stage1.CrustParams(t_continental_km=35.0, t_oceanic_km=7.0, relief_km=3.0,
                                 min_island_area_km2=1000.0),
        # spikes/earth_radius.py: BOUNDARY_THICKNESS and UPLIFT.
        plates=plates.PlateParams(convergent_thickening_km=15.0, divergent_thinning_km=8.0,
                                  u_max_m_per_myr=1200.0,
                                  # Seed 42 at n=785 (earth-radius.md, "Smoother plains"):
                                  # the plains are steady-state relief on floor uplift, which
                                  # goes as sqrt(U/K). 40 made them twice as rough as real
                                  # land (median spread under 500 m 27.9 m against 13.7);
                                  # 15, with K 6.6e-8, gives 19.5 and mean land 379 m.
                                  craton_floor_m_per_myr=15.0,
                                  # See PlateParams.blend_km and the design of 2026-12-17.
                                  blend_km=30.0, blend_share=0.3, wander_km=150.0),
        # D and max_subsidence_m from spikes/earth_radius.py LEM. n and m from the design:
        # slope exponent 2, theta 0.45 kept. Deposition at the small planet's 0.5 fills the
        # troughs beside the belts (5.8% of starting land sank without it, 0.4% with it), but
        # doubled the peaks, so K rose from the design's 1.14e-8 to 6e-8. Seed 42, n=785.
        # 6.6e-8 (x1.1) with the craton floor at 15 holds the highest peak at 10,173 m; at 6e-8
        # with floor 12 one dry range rose to 10,899. 1.1e-7 since rivers are free of the grid
        # (crossing_spread) and uplift is blended: both raise the land, by 13% and about 4%.
        lem=stage2.LemParams(n=2.0, m=0.9, K=1.1e-7, D=0.05, G=0.5, max_subsidence_m=1500.0,
                             crossing_spread=2.0, full_subsidence_m_per_myr=20.0),
        # Rain from the design, Part 2: rain lost per metre of climb from real air's water
        # scale height, the land mean anchored at 800 mm. Drift 30 km, the one setting that
        # passed every check in spikes/earth_rain.py (earth-radius.md). Half the drift spreads
        # sideways, which the design allows and which took the wettest 1% of land down on the
        # tuned world. Runoff is the 50,827 km^3 that gave over the test world's 153 million
        # km^2 of land. The upper moisture layer (climate.aloft_rain) carries a share of the
        # ocean's evaporation inland: on the seed-42 world the surface layer alone left the
        # coast at 1,700 mm and the interior at 450, and the largest river at 440 km^3/yr.
        # Share and length from re-solves on that world's heights (earth-radius.md, "Rain
        # aloft"); 20 world km is about 2,000 km on Earth where air rises.
        #
        # Temperatures fitted to CRU CL 2.0 (1961-90 monthly means, 566,262 land points)
        # by running this formula on the real Earth's latitudes, heights and coasts (Task 5d,
        # earth-radius.md "Earth-like temperatures"). The old set left land 6.8 C too cold
        # over the year and 9.8 C in the warmest month, and 39% of it polar against 8%. The
        # equator and pole sit on the limits set to keep the sea right (27-28, -25 or
        # warmer), the profile flattens from cos^1.5, and the inland cooling goes: the data
        # has none (sea-level annual means rise inland at 45-60 N). The coast scale is 235 km
        # on Earth, stored as the small planet's equivalent because compute_climate scales it
        # by the radius.
        # Refitted by scripts/fit_temperature.py on 2026-12-17 with the land around a cell in
        # its seasons and cooling with height free: 40-50 S goes from 4.8 C too warm in the
        # warmest month to 2.5, and land above 3.5 km from 8.5 C too cold to 1.7 too warm.
        # `sea_seasonal_damping` x `seasonal_gain` is what it was, so the sea swings the same.
        # The mean rain rises from 800 to 875 mm, inside the design's 800-1,000: warmer land
        # gives more back to the air, and at 800 mm the largest river on seed 42 was
        # predicted at about 940 km^3/yr against the 1,000 it must hold.
        climate=climate.ClimateParams(orographic_coeff=4e-4, rain_drift_km=30.0,
                                      rain_drift_spread=0.5, target_mean_precip_mm=875.0,
                                      river_runoff_mm=330.0, aloft_share=0.4,
                                      aloft_rainout_km=20.0,
                                      # No rain line along the grid's seams (2026-12-18).
                                      edge_weighted=True,
                                      t_equator_c=28.0, t_pole_c=-25.0, profile_power=1.19,
                                      seasonal_gain=0.80, seasonal_continentality=0.52,
                                      seasonal_land_share=1.58, land_share_km=2000.0,
                                      sea_seasonal_damping=0.61, lapse_rate_c_per_km=4.06,
                                      continental_cooling_c=0.0,
                                      continentality_scale_km=2.40),
        # spikes/earth_radius.py: GLACIAL.
        glacial=glacial.GlacialParams(K=2e-2, slope_baseline_km=120.0,
                                      min_flux_km3_per_yr=1e-2, max_incision_per_step_m=25.0),
        # spikes/earth_radius.py: HYDROLOGY. The wetland cutoff from the tuned world's own
        # wetness (seed 42 with blended uplift and free rivers): 26.58 puts wetland on 6.5% of
        # land (Earth 5-8%; 5% at 27.48, 8% at 25.78).
        hydrology=hydrology.HydrologyParams(endorheic_margin_m=5.0,
                                            channel_threshold_km3_per_yr=0.5,
                                            min_lake_area_km2=400.0, wetland_wetness=26.58),
        # The uplift cutoffs keep their place against the uplift range, as on the small
        # planet (design, Part 1): coal at 5 x the craton floor, old belts at 0.3 x the
        # ceiling, and limestone buried by sinking faster than 0.03 x the ceiling.
        minerals=minerals.MineralParams(coal_max_uplift=75.0, old_belt_max_uplift=360.0),
        lithology=lithology.LithologyParams(carbonate_max_sinking=36.0),
        max_passes=6, settle_m=40.0)


SIZES = {"small": small, "earth": earth}


def get(name: str) -> Scale:
    return SIZES[name]()


def recorded(params, scale: Scale) -> dict:
    """A parameter set as the manifest stores it: every field, less NEW_SETTINGS when small."""
    out = dict(params.__dict__)
    if scale.name == "small":
        for name in NEW_SETTINGS.get(type(params), ()):
            out.pop(name, None)
    return out
