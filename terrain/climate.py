"""Stage 3: temperature, prevailing wind, ocean heat transport, and orographic rainfall.

Geometry alone is not realistic terrain once anything is rendered on it, and climate feeds
back into geometry: precipitation modulates erodibility, so wet windward slopes incise
deeply while arid lee slopes keep their relief. That coupling is Stage 4; this stage
produces the fields it needs.

The highest-value, lowest-cost feature here is the **rain shadow**. Compare the Olympics
against eastern Washington: same latitude, same distance from the sea, an order of
magnitude apart in rainfall, entirely because one is upwind of a mountain range and the
other is downwind.

Precipitation is solved as a steady-state advection-reaction problem rather than by
time-stepping moisture packets. Air picks up moisture over ocean, is advected along the
wind field, and loses moisture in two ways: orographically where it is forced to rise, and
by background rainout everywhere. Iterating

    M[i] <- (1 - loss[i]) * sum_j w[j->i] M[j] + source[i]

to a fixed point gives the same answer as advecting parcels, converges geometrically
because loss is strictly positive, and needs no timestep to tune.

KNOWN LIMITATION: no subtropical desert belt. Earth's great deserts sit near 25-30 degrees
because air there descends from the top of the Hadley cell having already been wrung dry
over the ITCZ -- the horse latitudes are dry because their air ARRIVES dry, not because it
refuses to rain. A surface-only model has no aloft, so it cannot represent that, and the
latitude profile here declines monotonically from the equator instead of dipping at 30.

Three surrogates were tried and measured, all failed:
  * Suppressing background rainout in subsiding bands does nothing on its own, because the
    zonal wind passes through exactly zero at 30 degrees where the circulation cells meet,
    so moisture stagnates there and the saturation cap rains it out regardless.
  * Raising the saturation ceiling made the belt WETTER (1679 mm against 1158): a bigger
    deficit lets the ocean source pump in more moisture.
  * Decoupling the source from the boosted ceiling did not help either; more capacity means
    more moisture retained, and background rainout then works on a larger base
    (horse/mid-latitude ratio went from 1.55 to 1.97, where Earth is about 0.57).

Fixing it properly needs a second vertical level, which is a much larger change than this
stage warrants. What this model does produce -- rain shadows at 1.9-2.9x, a coast-to-
interior gradient, and a wet-tropics-to-dry-poles trend -- is what Stage 4 needs to
modulate erodibility, so the limitation is recorded rather than papered over.

OCEAN HEAT TRANSPORT is the one non-zonal mechanism here. Everything else in the
temperature field is a function of where a cell IS -- its latitude, its height, its
distance from the sea -- and a field built only from those is a latitude profile with
decorations. The maritime anomaly is a function of where a cell's AIR CAME FROM, which is
the only thing on the list that can distinguish two coasts at the same latitude.

It is worth being exact about what it buys, because the honest answer is "less than the
zonality statistic wants". Temperature zonality moves 0.9926 -> 0.9898 on an n=256 world,
which looks like nothing; the same measurement says the maritime term supplies 0.66 C of
the world's 1.46 C of non-zonal temperature signal, second only to continental cooling.
Both are true. The latitude term has a standard deviation of 13.7 C and everything else put
together has 1.5 C, so no horizontal process can move the aggregate. The measurement that
actually shows the mechanism working is directional: onshore-wind coasts carry 1.9x the
maritime anomaly of offshore-wind coasts, which is Norway against Labrador, and which an
isotropic distance decay scores at 0.64x -- backwards.

The limit is vertical, not horizontal. Measured at production resolution, land elevation
above the datum has a standard deviation of 104 m against Earth's ~800, so the lapse rate
contributes 0.68 C where on Earth it would contribute around 5 -- against a latitude term
whose standard deviation is 13.7 C. Relief, not distance, is what the temperature field is
short of.

There is no knob for it IN THE TERRAIN, and that is settled rather than open. Raising uplift
is blocked by hilltop curvature, which is exactly U/D and already implies a 45 degree basal
gradient at the shipped D -- see plates.py, and note that this used to be argued from measured
slope percentiles as well ("p99 62.5 deg, already past repose"), which was withdrawn when
98.1% of those edges turned out to be land against ocean at base level. Reaching Earth's
relief by growing the world would take 2.35e9 cells, 382x the production budget. Relative to
its own size this world is already 12.7x steeper than Earth -- what it lacks is absolute
metres, which is exactly what the 100 m cell decision traded away. The lapse rate is the only
physics here denominated in absolute metres, which is why it alone reads the shrink as a
defect.

A knob for it exists HERE instead -- `climate_relief_gain`, which multiplies the elevation
the lapse rate reads and nothing else -- and it SHIPS DISABLED at 1.0, because at the value
that would close the shortfall it breaks the moisture model outright. Cold air holds little
water, the capacity term floors at -34.9 C, and a gain large enough to matter puts every
mountain past that and kills the river evaporation the continents depend on to stay wet. It
ran at n=128 and raised at n=785. See ClimateParams for the arithmetic and for what would
have to change to make it usable.

So the shortfall is real, understood, and currently unfixed, which is a better place than it
was: it used to be recorded as x13 measured on the wrong world, and the first attempt at a
remedy at least established where the wall is. (These
figures read 61 m and 0.28 C until they were measured at n=785: the originals came off a
prototype 3x smaller in radius AND were taken over land including cells below the datum,
which inverted the sign of the scaling law. See terrain-algorithms.md.)
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit, prange

from terrain.grid import R_EARTH_KM, R_WORLD_KM


@dataclasses.dataclass
class ClimateParams:
    # Temperature
    t_equator_c: float = 27.0
    t_pole_c: float = -25.0
    # Exponent of cos(latitude) in the annual profile. 1.5 is the small planet's and the
    # default. Earth size uses 1.19: fitted to CRU CL 2.0 land temperatures, it
    # also puts the zonal-mean sea within about 2 C of the real open sea from 50 S to 50 N,
    # where 1.5 ran 2-5 C cold at 25-45 degrees.
    profile_power: float = 1.5
    # Standard environmental lapse rate. Earth size uses 4.06, fitted to land (scale.py).
    lapse_rate_c_per_km: float = 6.5
    # Vertical exaggeration applied to the elevation THE LAPSE RATE READS, and to nothing
    # else. This is not physics and the docs say so in those words.
    #
    # The argument for it: the 100 m rescale redenominated every world-scale LENGTH, and
    # elevation was missed because it is an emergent field rather than a parameter -- it
    # silently shrank as roughly R^0.5. Land elevation std is 104 m against Earth's ~800, so
    # the lapse rate contributes 0.68 C where Earth gives ~5. The lapse rate is the only term
    # in this model denominated in absolute metres, which is why it alone reads the shrink as
    # a defect; 7.7 is the measured shortfall. See plan1.md item 3.
    #
    # SHIPPED AT 1.0, I.E. OFF, AND THE REASON IS THE INTERESTING PART.
    #
    # It shipped at 7.7 for exactly one commit. At n=128 that measured well: drowning
    # unmoved at 17.4%, the lapse term's contribution up from 0.26 to 2.07 C, one marginal
    # rain-shadow regression. At n=785 it does not run at all -- `_annual_anchor_scale`
    # raises, with the land median precipitation at 7.4e-6 of the land mean.
    #
    # The arithmetic, which should have been done before any of the measuring. `capacity`
    # in `precipitation` is clip(exp(saturation_gain * (T - 15)), 0.05, 4.0) and so floors
    # at T < -34.9 C. A gain of 7.7 makes the lapse term 6.5 * 7.7 = 50 C per km of
    # elevation, so land near 700 m floors and the n=785 peak at 2,289 m is cooled by 115 C.
    # Capacity multiplies the RIVER EVAPORATION source, which is this model's only land
    # moisture recycling, so it collapses and the continents cannot carry water inland --
    # precisely the degenerate state that guard exists to catch.
    #
    # WHY n=128 COULD NOT HAVE CAUGHT IT: its peak is 504 m, so the worst cooling was 25 C
    # and nothing floored. The damage scales with the world's ABSOLUTE relief, and relief
    # grows steeply with n -- the peak's local exponent runs R^0.57 to R^1.13. A
    # relief-dependent parameter was validated on the one resolution with no mountains.
    # Anything that reads elevation in metres has to be tested at n=785 or not at all.
    #
    # The mechanism is kept because it is correct in what it does, and because the
    # bookkeeping argument for it stands: the 100 m rescale redenominated every world-scale
    # LENGTH and missed elevation, which is an emergent field rather than a parameter and
    # shrank as roughly R^0.5, leaving land elevation sd at 104 m against Earth's ~800 and
    # the lapse rate contributing 0.68 C where Earth gives ~5.
    #
    # Raising this is a real option, but not as it stands. The failure is entirely in the
    # path temperature -> capacity -> river evaporation -> precipitation; every other
    # consumer (Koppen, biomes, the glacial ELA, the export) took the gain without
    # complaint. Decoupling that one path would make a large gain viable, at the cost of two
    # temperature fields in the model. Do not simply raise the number and hope: it is not
    # geomorphically free, whatever plan1.md says, and it must be measured at n=785.
    climate_relief_gain: float = 1.0
    # Seasons. Tilt drives declination; the lag is real physics but it is NOT what keeps
    # the four samples distinct -- the sample dates are.
    #
    # This model has no heat storage: each solve is a steady state, and declination is the
    # only thing that carries the date into it. So two dates with the SAME declination give
    # bit-identical climates, and sampling at the solstices and equinoxes yields three
    # distinct seasons, not four, because both equinoxes sit at declination zero. Sampling
    # four evenly spaced dates offset from them gives four. See SEASON_PHASE.
    #
    # The lag is kept because it is true -- seasons trail the sun by four to eight weeks
    # because the ocean stores heat, so what a place feels today is the sun it had a month
    # ago -- and it shifts which calendar dates those declinations fall on.
    axial_tilt_deg: float = 23.44
    seasonal_lag_days: float = 30.0
    days_per_year: float = 365.24
    # Degrees of profile shift per unit of insolation departure. 1.0 puts the seasonal
    # swing at 1.4 C on the equator, 14.6 at 45 degrees and 20.7 at the pole. Setting it to
    # 0 removes seasons entirely and every solve returns the annual mean.
    seasonal_gain: float = 1.0
    continentality_c: float = 6.0         # seasonal amplitude gain far from the sea
    # Horizontal, so it scales with the radius: 1500 km / 98.125. The temperature and
    # rainfall constants around it are NOT rescaled -- degrees, mm/yr and the lapse rate
    # per km of ELEVATION are all physical, and the advection constants are per grid step
    # on a cell graph whose topology has not changed.
    continentality_scale_km: float = 15.3
    # Annual-MEAN cooling deep inside a continent, at high latitude. Distinct from the
    # seasonal amplitude above, and the more important of the two here: the sea moderates
    # the annual mean, not just its swing. Siberia at 60N averages about -10 C where the
    # Norwegian coast at the same latitude averages +5 C.
    #
    # Without this, temperature is a pure function of latitude and elevation and comes out
    # 96% zonal, which is what drove the ruler-straight biome bands. Coast distance depends
    # on continent shape, so it is the cheapest genuinely non-zonal signal available.
    continental_cooling_c: float = 15.0
    # Wind. Bands are Hadley / Ferrel / Polar: easterly, westerly, easterly.
    wind_speed: float = 1.0               # arbitrary units; only direction and ratio matter
    meridional_fraction: float = 0.3
    # Ocean currents. Surface Ekman transport runs about 45 degrees to the right of the wind
    # in the north and to the left in the south; that deflection is what closes the trades
    # and the westerlies into a gyre instead of two opposed zonal streams.
    ekman_deg: float = 45.0
    # Distance a current carries its temperature anomaly before relaxing back to the local
    # equilibrium, in world km at the reference radius: 10 km here is 981 km on Earth.
    # Short against a real western boundary current, which reaches several thousand km --
    # this value is what the per-step form worked out to at n=785 and is kept so the change
    # of units alters nothing at production resolution. Worth revisiting on its merits.
    current_scale_km: float = 10.0
    # The sea-surface and maritime anomalies are iterated until they are within this many
    # degrees of their fixed point. They used to take 400 and 300 sweeps whatever the grid,
    # and each sweep removes `per_step_relax` of the remaining error, so how converged they
    # were depended on n: exactly at n=96, about 2% short at n=785.
    anomaly_tol_c: float = 1e-3
    # Gain on the sea surface anomaly where it comes ashore. 0.0 disables ocean heat
    # transport entirely and is the regression switch -- see `sst_anomaly` for why zeroing
    # the current speed instead does NOT give a null result.
    ocean_heat_c: float = 1.0
    # How far inland maritime air keeps its anomaly, world km at the reference radius.
    # 5 km here is 491 km on Earth, which is the right order for how far Atlantic air
    # reaches into Europe.
    maritime_scale_km: float = 5.0
    # Keep only the departure from the zonal mean; see `sst_anomaly` for why the mean has
    # to go. Off is available for diagnosing the transport itself, not for production.
    strip_zonal_mean: bool = True
    zonal_band_deg: float = 2.0
    # Moisture
    evaporation: float = 1.0              # source strength over ocean
    # Open water inland evaporates too, and this is the only moisture source in the model
    # that does not depend on the rain falling where it stands. That is the whole point of
    # it. `land_recycling` returns a fraction of what just fell, so its per-sweep gain is
    # strictly under one and zero is a fixed point: a cell far enough from the sea converges
    # to no rain at all, however the constants are tuned. A river carries water that fell
    # somewhere else, routed by the TOPOGRAPHY rather than by the wind, so it puts a source
    # in the interior that the interior did not have to earn.
    #
    # Strength is the ocean's, per unit open water, because open water is open water. What
    # has to be estimated is the AREA of it, and that comes from hydraulic geometry rather
    # than from a knob: `flow.channel_width_m`, the same width that ships as river_width_m.
    # A 1,000 km^2 basin here carries 0.6 km^3/yr in a 31 m channel, 0.31 of a 100 m cell.
    #
    # This block used to carry its own law, W ~ 0.5*sqrt(A), which made every river about
    # half as wide as that and a quarter as wide as hydrology then drew it. THE TABLES BELOW
    # WERE MEASURED WITH THE NARROW ONE, so the term is now about twice as strong as they
    # describe.
    #
    # No river on this world fills its cell, so the fraction stays small, and small is
    # correct. It matters anyway because the interior it is added to is at 4e-4 of
    # saturation: a few percent of ocean strength is still two orders of magnitude more
    # water than arrives there today.
    #
    # Measured on the full coupled pipeline, seed 1, three passes, on against off:
    #
    #                     <1mm/yr   log10 sd   wettest 5%   p50/mean   theta   max z
    #     n=256  off        5.33%      1.130        49.8%     0.2856   0.430    695
    #            on         0.00%      0.688        45.9%     0.3063   0.445    621
    #     n=785  off       13.30%      2.146        64.1%     0.1907   0.258   2014
    #            on         0.02%      0.681        53.1%     0.2506   0.313   1866
    #
    # The theta column is a comparison, not a value: it was taken on coupled-only terrain
    # against the Stage 1 ocean mask, where the pipeline measures after glacial erosion and
    # the reflood. Both arms were measured the same way so on-against-off holds, but the
    # absolute numbers run low and belong nowhere near the SRTM references. See
    # terrain-algorithms.md.
    #
    # AND IT NARROWS THE DISTRIBUTION, which is the part worth noticing. The rainfall
    # spread is the defect recorded in `_advect_step` as the one nothing moved -- six knobs
    # swept, none of them worth the trade. A moisture source that is strongest where the
    # water already collects, and bounded by saturation once it gets there, turns out to be
    # the thing that does move it: log10 sd 2.146 -> 0.681 at n=785 against Earth's ~0.45.
    # That was not the reason for building this and it is the larger of the two results.
    #
    # It is mostly the real rivers, not a floor under every cell. Cutting the source off
    # below a drainage threshold, n=256:
    #
    #     source on              share of land   <1mm/yr   log10 sd
    #     nothing                          --      5.33%      1.129
    #     drainage > 10 km^2             0.4%      2.48%      0.963
    #     drainage > 1 km^2              3.9%      0.35%      0.860
    #     everywhere                     100%      0.00%      0.688
    #
    # Trunk streams cover under 4% of the land and remove 93% of the rainless ground on
    # their own. The headwater trickle closes the rest and does most of the narrowing.
    #
    # THE COST IS THE TROPICS. Koppen Af goes 11.1% -> 18.1% of land at n=785 against
    # Earth's ~5%, because the water the interiors gain lands mostly where it is already
    # warm and wet. The arid classes come back toward Earth (BWk 18.3% -> 13.4%) and the
    # continental D classes are still missing. Straight trade, and taken, because 13.3% of
    # land under 1 mm/yr is not a climate and an over-wet tropics is.
    #
    # AND THE INTERIORS COME OUT TOO WET BY AN AMOUNT THE SEED CONTROLS. Interior/coast
    # rainfall ratio on three n=785 worlds differing only in seed, against Earth's ~0.33:
    #
    #     seed            42      149   deadbeef
    #     max drainage   902 km2  352      209
    #     interior/coast  2.35     1.29     0.67
    #
    # Exact rank order, and max drainage has a 75% coefficient of variation across those
    # three -- the noisiest quantity measured anywhere in this model, because whether a
    # world grows one big continent or several middling ones is an accident of the crust
    # seed. `open_water_fraction` goes as sqrt(A), so this term inherits that variance
    # directly. Only seed 42 actually inverts the gradient; all three are two to seven times
    # wetter inland than Earth, so the bias is consistent even where the inversion is not.
    #
    # That is the real calibration problem here, and it is not "turn it down": the strength
    # is derived from hydraulic geometry with no free parameter, and the quantity it is
    # derived from is seed-dominated. The honest levers are to argue with the geometry, or
    # to accept that inland open water evaporates at less than ocean strength because it is
    # cooler and shaded -- a real parameter rather than a fudge. Neither is done.
    #
    # Set `river_evaporation` to 0.0 for the regression, which restores the pre-2c model
    # exactly. Note the term is only available where a discharge field exists -- the first
    # pass of `coupled.run` has none and runs without it, by construction.
    river_evaporation: float = 1.0
    # A lake this large moderates temperature as the sea does. JUDGEMENT, and world-scale
    # like the continentality length it feeds: about the Caspian's share of Earth.
    inland_sea_km2: float = 50.0
    # Runoff that turns the routed drainage area into a discharge, mm/yr: this world's mean
    # over land. The routed field is precipitation-weighted already, so a mean is what is
    # left to supply.
    river_runoff_mm: float = 600.0
    # Rainout per metre of forced ascent. Expressed per metre it is resolution-robust: the
    # total climb over a range is the same however finely the range is sampled.
    #
    # Tuned against the ISOLATED orographic effect -- the windward/leeward ratio with real
    # relief divided by the same ratio on flattened terrain, sampled at the same points.
    # That control is essential: the raw ratio is ~2.4x, but flat ground scores ~2.5x on its
    # own, because walking upwind from a ridge heads toward the sea and downwind heads
    # inland. The raw number is almost entirely the coast-to-interior gradient. An earlier
    # version of this file reported 1.9-2.9x "rain shadows" that were nothing of the kind.
    orographic_coeff: float = 0.004
    # Mean distance rain travels downwind between forming and landing, in REAL km. Unlike
    # the other lengths in this class it does NOT scale with the radius: rain forms and
    # falls over about 10-30 km on any planet. 0 lands it where it forms. See `drift_rain`.
    rain_drift_km: float = 0.0
    # Share of the drift that spreads equally to every neighbour instead of along the wind.
    rain_drift_spread: float = 0.0
    # The upper moisture layer (see `aloft_rain`). Share of the ocean's evaporation that
    # rises into it, in the units of the surface source; 0 is off. And the distance over
    # which it rains out to 1/e where air rises, in world km at the reference radius as
    # `background_rainout_km` is; 0 is off too. Real water vapour stays aloft about nine
    # days and travels thousands of km. Both are set for Earth size only (`scale.earth`).
    aloft_share: float = 0.0
    aloft_rainout_km: float = 0.0
    # Moisture, sea warmth and drifting rain leave a cell through each side in proportion to
    # the side's length, not only to how the wind lines up with it. Off, every side counts
    # the same and rainfall carries a line along the grid's 30 icosahedron edges; see
    # `_outgoing_weights`. Set for Earth size only (`scale.earth`).
    edge_weighted: bool = False
    # Distance over which airborne moisture decays to 1/e, in the same units as
    # `continentality_scale_km` -- world km at the reference radius, so 8.33 here is 818 km
    # on Earth. It used to be a fraction lost per advection STEP, which is a length in CELLS
    # and therefore a different physical distance on every sphere: the same 0.012 reached
    # 0.13 R at n=785 and 0.39 R at n=256, so anything tuned at one resolution was wrong at
    # the other. 8.33 reproduces the old 0.012 exactly at n=785, where it was tuned.
    background_rainout_km: float = 8.33
    # Vertical motion of the three-cell circulation. Air rises at the ITCZ and the polar
    # front and subsides at the horse latitudes and the poles, which is why the world's
    # great deserts sit near 25-30 degrees rather than at the poles. Without this the
    # latitude profile declines monotonically from the equator and there is no desert belt.
    subsidence_floor: float = 0.10        # background rainout multiplier where air descends
    eddy: float = 0.07                    # isotropic mixing blended into pure advection
    # Low-frequency wobble applied to the band latitudes, standing in for Rossby waves.
    # Without it the circulation is perfectly zonal, so the four latitudes where the zonal
    # wind passes through zero are dead-straight lines all the way round the world -- and
    # they show up in the output as ruler-straight stripes of anomalous rainfall, most
    # obviously along the equator. Real cells meander by tens of degrees of longitude.
    meander_deg: float = 7.0
    meander_frequency: float = 1.8
    # Which meander. The scripts pass the world seed; left at one value, every world had the
    # same standing wave in its winds, and the wet and dry sectors sat at the same longitudes.
    wind_seed: int = 0
    # How far the circulation follows the subsolar point. 0.4 of a 23.44 degree declination
    # gives the ITCZ a 9.4 degree excursion each way, matching Earth's zonal mean.
    itcz_follow: float = 0.4
    # Latitude at which the seasonal migration has died away entirely. Keeps the swing in
    # the tropics where monsoons live and off the westerlies where rain shadows live.
    itcz_taper_deg: float = 45.0
    # Monsoon: how hard the wind is pulled toward summer-heated land, relative to
    # `wind_speed`, for a land-sea temperature contrast of `monsoon_ref_c`. At 0 the bands
    # still migrate with the sun but the wind never reverses, which is a wet season without
    # a monsoon.
    # IN DIRECT TENSION WITH THE RAIN SHADOW, the same way land_recycling is with
    # orographic_coeff, and worth knowing before touching it. The orographic signal needs a
    # consistent prevailing direction; a thermal wind strong enough to reverse the coast is
    # also strong enough to blur which side of a ridge is upwind. Measured on one world,
    # windward/leeward ratio against the fraction of tropical coast whose wind reverses
    # between solstices (shadow at n=96, reversal at n=256):
    #
    #   monsoon_c    0.00    0.10    0.20    0.30    0.60
    #   shadow      2.15x   2.30x   2.32x   1.91x   1.41x
    #   reversal    32.5%   34.3%   38.7%   43.2%   58.0%
    #
    # 0.20 is the knee and is shipped: it is the best shadow of the five -- better than
    # switching the monsoon off, because a little seasonal steering makes each season's wind
    # more consistent, not less -- while still moving the reversal. 0.60 buys a much
    # stronger monsoon for a third of the rain shadow, which is not a trade worth making.
    monsoon_c: float = 0.2
    # The contrast that counts as a strong thermal low, and the distance it acts over. The
    # reference length must scale with the sphere: the first version used the CELL SPACING,
    # which is 100 m at every radius, so the reference gradient came out 80 C/km and the
    # monsoon term contributed 0.006 against a wind speed of 1 -- nothing at all.
    monsoon_ref_c: float = 8.0
    monsoon_ref_km: float = 5.0
    # How much more than the sea a continent swings through the year. Land has almost no
    # heat capacity and follows the sun; the ocean stores the season and barely moves.
    # 1.8x deep inland against 0.35x at sea is what opens a thermal low over a summer
    # continent, and without it there is no monsoon to deflect anything.
    seasonal_continentality: float = 0.8
    # ...and per share of land within about `land_share_km` (`land_share`), in kilometres on
    # the planet itself. Distance to the coast alone gave small southern lands the swing of
    # northern ones: at 40-50 S the warmest month came out 5 C too warm against CRU CL 2.0.
    # Off at 0.
    seasonal_land_share: float = 0.0
    land_share_km: float = 2000.0
    sea_seasonal_damping: float = 0.35
    # Fraction of rain over land that evapotranspires and rains again further inland.
    # Without it, every drop that falls on a continent must have arrived from the coast,
    # and interiors come out as absolute desert: measured 2043 mm within 200 km of the sea
    # against 124 mm beyond 1000 km, a 16x drop where Earth is nearer 3x. The Amazon
    # recycles roughly half its rainfall this way.
    #
    # This knob is in DIRECT TENSION with the rain shadow, which is worth knowing before
    # touching either. Recycled moisture refills the lee side, so raising it flattens the
    # very contrast the orographic term exists to create. Measured on one world, varying
    # both knobs (isolated = orographic effect with the flat-terrain control divided out):
    #
    #   coeff / recycling      0.55            0.70
    #   0.0015           1.12 iso, 11.5 c/i   1.02 iso,  9.2 c/i
    #   0.0040           1.52 iso, 16.9 c/i   1.34 iso, 11.9 c/i
    #   0.0080           1.82 iso, 21.2 c/i   1.67 iso, 13.4 c/i
    #
    # No setting reaches Earth on both counts (Earth is roughly 3x coast-to-interior with a
    # clear shadow), and the numbers move with the continent layout too. This is a limit of
    # a single-layer model, not a tuning failure. 0.70 with coeff 0.004 keeps a real
    # orographic signal while holding interiors to something a continent could support.
    land_recycling: float = 0.70
    saturation_gain: float = 0.06         # how fast warm air holds more water, per degC
    # How far the sweep carries moisture before it stops, in world km at the reference
    # radius. It replaces a fixed count of 400 sweeps, which was the last transport constant
    # in this module still denominated in CELLS -- a Jacobi sweep moves information exactly
    # one cell, so a fixed count is a reach in cells and therefore a different physical
    # distance on every sphere. Precisely the failure `per_step_relax` was written to fix,
    # and the one loop it was never applied to. 400 sweeps reached 40 km: 1.9 R at n=256,
    # 0.94 R at n=512, 0.62 R at n=785. So the small worlds were solved and the big ones
    # were merely unfinished, and the deep interiors of the big ones were the part left out.
    #
    # Measured at n=512, seed 1, land precipitation median by distance from the coast,
    # against a converged 2400-sweep solve:
    #
    #     sweeps  reach       4-8 km    8-16 km      16+ km   mean |err|
    #        400  0.94 R    5.23e-04   5.19e-07    1.56e-04       0.291%
    #        600  1.42 R    6.20e-04   4.88e-06    4.70e-04
    #        800  1.89 R    6.27e-04   5.32e-06    4.70e-04       0.000%
    #       2400  5.67 R    6.27e-04   5.32e-06    4.70e-04
    #
    # The mean error is small because the unfinished part is the interior and the interior
    # holds little rain; the deep band is wrong by 10x, which is the whole subject.
    #
    # 200 km is 3.08 R, a 1.6x margin on the 1.89 R that world needed. The margin is not
    # padding: the controlling length is the STREAMLINE from the sea to the most interior
    # cell, so it grows with `target_land_fraction`, and that is a flag a caller can raise.
    #
    # CONFIRMED AT PRODUCTION SCALE rather than extrapolated, because extrapolating an
    # n<=512 fit past its largest point is the exact mistake that cost a revert one commit
    # earlier. n=785, seed 1, land precipitation median by distance from the coast:
    #
    #     span        4-8 km    8-16 km      16+ km   |err| vs 3.08 R
    #     3.08 R    7.150e-04  1.511e-05   2.616e-06        --
    #     4.62 R    7.150e-04  1.511e-05   2.616e-06      0.000%
    #     6.93 R    7.150e-04  1.511e-05   2.616e-06      0.000%
    #
    # Identical to four figures in every band at 1.5x and 2.25x the shipped span, deep
    # interiors included. Costs sweeps linearly: nothing at all at n=256, where 400 already
    # covered the world twice over, and 5x the sweeps at n=785 for 2.5x the wall clock --
    # `compute_seasons` there goes 132 s to 330 s.
    #
    # Since `_solve_moisture` replaced the Jacobi loop, the span is the CAP on sweeps rather
    # than the count: the solver stops when the moisture has converged, which at n=785 is
    # about 60 sweeps' worth of work. The cap still means what the table above says it does.
    advection_span_km: float = 200.0
    # Anchor for the final scaling. Earth's land MEDIAN, and the median is the point.
    #
    # This model produces a pattern, not depths, so the anchor is a free choice -- and the
    # mean is the wrong free choice, because this pattern has a very heavy wet tail. The
    # wettest 5% of land takes 47.5% of all the rain that falls on land, against roughly
    # 15% on Earth, so pinning the mean at Earth's 1000 mm divided everyone else down to a
    # median of 321 mm where Earth's is ~600. Half the world was arid by construction.
    #
    # Judged on the classification, which is what actually reads absolute millimetres.
    # Koppen arid share against Earth's 30%, on one n=128 world:
    #
    #   anchor       mean 1000   med 450   med 600   med 750
    #   Koppen B        41.3%     35.4%     30.5%     27.0%
    #   tropical rf     ~7%        11%       15%       18%     (earth 11%)
    #   runoff R/P       0.59      0.66      0.72      0.76    (earth ~0.40)
    #
    # 600 is Earth's figure rather than the one that scored best, and B lands on 30.5%.
    # The costs are real and are the SHAPE showing through: the wet tail overshoots the
    # rainforest share, and runoff ratio drifts further from Earth because a heavy-tailed
    # rainfall runs off more efficiently than an even one. No anchor fixes that; see the
    # note on why the shape does not respond to tuning in `_advect_step`.
    target_median_precip_mm: float = 600.0
    # Above 0, anchor the area-weighted land MEAN here instead, and the median target is
    # unused. For Earth size, where fixing the median inflates the total: see the design
    # docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md, Part 2.
    target_mean_precip_mm: float = 0.0


@dataclasses.dataclass
class Climate:
    temperature_c: np.ndarray     # (N,) f32, mean annual at the surface
    seasonality_c: np.ndarray     # (N,) f32, continentality-driven amplitude
    wind: np.ndarray              # (N,3) f32, tangent vectors
    precipitation_mm: np.ndarray  # (N,) f32, mm/yr
    moisture: np.ndarray          # (N,) f32, steady-state airborne moisture
    coast_distance_km: np.ndarray  # (N,) f32
    sst_anomaly_c: np.ndarray = None  # (N,) f32, sea surface departure from its latitude
    # Present only from `compute_seasons`. (4, N) stacks through the year, in the order of
    # SEASON_PHASE; `temperature_c` and `precipitation_mm` remain their annual summaries.
    temperature_season: np.ndarray = None
    precipitation_season: np.ndarray = None
    declination_deg: np.ndarray = None    # (4,) f32, the sun of each sample


# --------------------------------------------------------------------------------------
# Temperature and wind
# --------------------------------------------------------------------------------------


def mean_spacing_km(grid):
    """Mean centre-to-centre distance between neighbouring cells."""
    return float(np.mean(grid.arc_dist[grid.neighbours >= 0]))


def per_step_relax(grid, scale_km, spacing_km=None):
    """Convert an e-folding DISTANCE into the per-step rate the advection sweeps take.

    Every transport constant in this module was originally a fraction lost per advection
    step, which is an e-folding length denominated in CELLS. That is not a physical
    distance: the same 0.012 background rainout reached 0.13 of the radius at n=785 and
    0.39 at n=256, so a value tuned at one resolution was simply wrong at another -- the
    same failure mode as the hardcoded lengths the rescale to 100 m cells had to find.

    Expressing the constant as a distance and dividing by the cell spacing fixes the
    physical length and lets the step count follow the grid. The distance itself is in
    world km at the reference radius, exactly as `continentality_scale_km` is, so it also
    tracks the size of the sphere.
    """
    if spacing_km is None:
        spacing_km = mean_spacing_km(grid)
    scale = float(scale_km) * float(grid.radius_km) / R_WORLD_KM
    if scale <= 0.0:
        return 1.0
    # Capped below 1: a step longer than the e-folding distance would otherwise ask for
    # more than complete decay in a single sweep.
    return min(spacing_km / scale, 0.9)


def sweeps_for_span(grid, span_km, spacing_km=None):
    """How many advection sweeps it takes to carry a field `span_km` across the world.

    The counterpart to `per_step_relax`, and for the same reason. That one converts a
    distance into a per-step RATE; this converts a distance into a step COUNT. Both exist
    because a sweep is one cell wide, so anything expressed per sweep is a length in cells
    and means a different physical distance on every sphere. `advection_span_km` records
    what happened when the moisture loop was left as a bare count.
    """
    if spacing_km is None:
        spacing_km = mean_spacing_km(grid)
    span = float(span_km) * float(grid.radius_km) / R_WORLD_KM
    return max(1, int(np.ceil(span / float(spacing_km))))


# Where in the year the four samples sit, as fractions of it. Evenly spaced, because the
# harmonic fit that turns them into twelve months needs even spacing; offset off the
# solstices, because a sample set containing both equinoxes contains the same climate twice.
# The offset here puts the declinations near -22, -8, +22, +8 degrees.
SEASON_PHASE = (0.0, 0.25, 0.5, 0.75)


def declination_deg(day_of_year, p: ClimateParams):
    """Subsolar latitude on a given day, with the seasonal lag already applied.

    The lag is subtracted from the date rather than added to the answer: what a place feels
    today is the sun it had some weeks ago, because the ocean has been storing the
    difference.
    """
    phase = 2.0 * np.pi * ((day_of_year - p.seasonal_lag_days) / p.days_per_year - 0.22)
    return p.axial_tilt_deg * np.sin(phase)


def daily_insolation(lat_deg, decl_deg):
    """Daily-mean insolation, normalised to 1 at the subsolar latitude of an equinox.

    The day-length term is the reason this is not just cos(latitude - declination). That
    shortcut has no polar night: it makes the summer pole the warmest place on the planet
    and gives the winter pole an ordinary winter, when in fact one has twenty-four hours of
    low sun and the other has none at all. Koppen's D and E classes turn on exactly that
    difference, so the closed form is worth its ten lines.

        Q ~ H0 sin(lat) sin(decl) + cos(lat) cos(decl) sin(H0)

    with H0 the half-day length as an hour angle: pi under the midnight sun, 0 in polar
    night, arccos(-tan(lat) tan(decl)) in between.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    decl = np.radians(float(decl_deg))
    cos_h0 = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    h0 = np.arccos(cos_h0)
    q = h0 * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(h0)
    return np.maximum(q, 0.0) / np.pi


def equilibrium_temperature(grid, p: ClimateParams, decl_deg=0.0, mean_insol=None):
    """Sea-level temperature from latitude and the season: the profile all else departs from.

    At `decl_deg = 0` this reproduces the annual cos(lat)**profile_power profile exactly
    (1.5 by default), so every caller that does not care about seasons is unaffected.
    `t_equator_c` and `t_pole_c` go on meaning the annual means they were calibrated as; see
    the note on clipping below for why that survives.
    """
    lat = np.radians(grid.lat.astype(np.float64))
    annual = np.cos(lat) ** p.profile_power
    if decl_deg == 0.0 or p.seasonal_gain == 0.0:
        return p.t_pole_c + (p.t_equator_c - p.t_pole_c) * annual

    # ADDITIVE, not multiplicative. Scaling the annual profile by an insolation ratio was
    # the obvious first try and it leaves the poles with no seasons at all: cos(lat)**1.5
    # is zero there, so no factor can move it, and the pole sat at t_pole_c in every season
    # -- deleting the one distinction the day-length term was added to capture.
    #
    # Departing from the ANNUAL MEAN insolation at each latitude works everywhere, because
    # the mean is nonzero at the pole (it has a summer) and the departure from it is the
    # largest on the planet. Measured swings at gain 1: 1.4 C at the equator, 14.6 C at 45
    # degrees, 20.7 C at the pole, against Earth's roughly 2, 10-25 and 35.
    # Deliberately NOT clipped to [0, 1]. The insolation anomaly averages to zero over the
    # year by construction, so leaving it unclipped makes the annual mean of the seasons
    # reproduce the tuned profile EXACTLY -- `t_equator_c` and `t_pole_c` go on meaning the
    # annual means they were calibrated as. Clipping at zero cost that: it truncated the
    # winter pole and pulled the polar annual mean about 5 C above `t_pole_c`.
    #
    # The price is that the winter pole runs colder than `t_pole_c` and the summer pole
    # warmer, which is the correct shape -- Earth's north pole averages about -18 C between
    # a -34 C winter and a 0 C summer.
    # The datum does not depend on the season, so a caller solving several seasons on one
    # grid should compute it once and hand it in -- it is 24 insolation evaluations over
    # every cell, and recomputing it per season made four seasons cost 6.7x one rather
    # than 4x.
    if mean_insol is None:
        mean_insol = _mean_annual_insolation(grid.lat, p)
    anomaly = daily_insolation(grid.lat, decl_deg) - mean_insol
    return (p.t_pole_c + (p.t_equator_c - p.t_pole_c)
            * (annual + p.seasonal_gain * anomaly))


def _mean_annual_insolation(lat_deg, p: ClimateParams, samples=24):
    """Insolation averaged over the year, per latitude. The datum seasons depart from."""
    days = np.arange(samples) * p.days_per_year / samples
    total = np.zeros(np.shape(lat_deg), dtype=np.float64)
    for d in days:
        total += daily_insolation(lat_deg, declination_deg(d, p))
    return total / samples


LAND_SHARE_BIN_DEG = 2.0


@njit(cache=True, parallel=True)
def _smooth_bins(at, land, total, radians, out):
    for i in prange(at.shape[0]):
        a = b = 0.0
        for j in range(at.shape[0]):
            if total[j] <= 0.0:
                continue
            c = at[i, 0] * at[j, 0] + at[i, 1] * at[j, 1] + at[i, 2] * at[j, 2]
            d = np.arccos(min(1.0, max(-1.0, c))) / radians
            if d < 6.0:
                w = np.exp(-0.5 * d * d)
                a += w * land[j]
                b += w * total[j]
        out[i] = a / b if b > 0.0 else 0.0


def land_share(grid, land_mask, scale_km):
    """(N,) f64 0..1: share of land around each cell, under a Gaussian of `scale_km`.

    Worked on 2-degree boxes and read back between their centres, which a scale of hundreds
    of kilometres does not notice. `grid` needs `lat`, `lon`, `area` and `radius_km`.
    """
    d = LAND_SHARE_BIN_DEG
    rows, cols = int(180 / d), int(360 / d)
    lat = np.asarray(grid.lat, dtype=np.float64)
    lon = np.asarray(grid.lon, dtype=np.float64)
    y, x = (lat + 90.0) / d, ((lon + 180.0) % 360.0) / d
    box = (np.minimum(y.astype(np.int64), rows - 1) * cols
           + np.minimum(x.astype(np.int64), cols - 1))
    area = np.asarray(grid.area, dtype=np.float64)
    total = np.bincount(box, weights=area, minlength=rows * cols)
    land = np.bincount(box, weights=area * np.asarray(land_mask, dtype=bool),
                       minlength=rows * cols)
    la = np.radians((np.repeat(np.arange(rows), cols) + 0.5) * d - 90.0)
    lo = np.radians((np.tile(np.arange(cols), rows) + 0.5) * d - 180.0)
    at = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    out = np.empty(rows * cols)
    _smooth_bins(at, land, total, float(scale_km) / float(grid.radius_km), out)
    out = out.reshape(rows, cols)

    y, x = np.clip(y - 0.5, 0.0, rows - 1.0), x - 0.5
    r = np.minimum(y.astype(np.int64), rows - 2)
    c = np.floor(x).astype(np.int64)
    fy, fx = y - r, x - c
    c0, c1 = c % cols, (c + 1) % cols
    return ((1 - fy) * ((1 - fx) * out[r, c0] + fx * out[r, c1])
            + fy * ((1 - fx) * out[r + 1, c0] + fx * out[r + 1, c1]))


def temperature(grid, elevation_m, coast_distance_km, p: ClimateParams,
                maritime_anom=None, decl_deg=0.0, mean_insol=None, land_mask=None,
                land_share=None):
    """Latitude insolation, elevation lapse rate, continentality, and ocean heat transport.

    Continentality affects the annual MEAN, not only the seasonal swing. The latitude
    weighting matters: the sea moderates a cold winter far more than it moderates a warm
    one, so the effect is strong at high latitude and vanishes at the equator -- the
    interior of the Amazon is not colder than its coast.

    The maritime term is the only one here that is not a function of latitude, elevation or
    distance, and it is the reason this field can stop being zonal at all. Everything else
    varies with WHERE a cell is; the anomaly varies with where its air came FROM.
    """
    lat = np.radians(grid.lat.astype(np.float64))
    inland = 1.0 - np.exp(-np.asarray(coast_distance_km, dtype=np.float64)
                          / p.continentality_scale_km)
    t = (equilibrium_temperature(grid, p, decl_deg, mean_insol)
         # `climate_relief_gain` is a vertical exaggeration, not a lapse rate change: 6.5
         # C/km is atmospheric physics and does not care how big the planet is, whereas the
         # elevation field is emergent and shrank with the rescale. Applied here so it lands
         # on exactly one term. Ocean is unaffected -- the clamp makes its lapse term zero.
         - _lapse_c(elevation_m, p)
         - p.continental_cooling_c * inland * np.abs(np.sin(lat)) ** 1.5)

    # DIFFERENTIAL HEATING. Rock and water do not take a season the same way: land has
    # little heat capacity and swings with the sun, the sea stores the heat and barely
    # moves. That difference IS the monsoon -- a summer continent becomes hot relative to
    # the ocean beside it, the pressure over it drops, and maritime air is pulled in.
    #
    # Without this term the model had no land-sea contrast to speak of. Measured at the June
    # solstice: 0.58 C of standard deviation, with land averaging 0.42 C COLDER than the sea
    # rather than warmer, because continental cooling was the only thing distinguishing
    # them. The thermal low had nothing to form on and the monsoon wind did nothing at all.
    if decl_deg != 0.0 and p.seasonal_gain != 0.0 and land_mask is not None:
        departure = (equilibrium_temperature(grid, p, decl_deg, mean_insol)
                     - equilibrium_temperature(grid, p, 0.0))
        amplitude = np.where(np.asarray(land_mask),
                             1.0 + p.seasonal_continentality * inland
                             + (0.0 if land_share is None
                                else p.seasonal_land_share * np.asarray(land_share)),
                             p.sea_seasonal_damping)
        t += (amplitude - 1.0) * departure

    if maritime_anom is not None and p.ocean_heat_c != 0.0:
        t += p.ocean_heat_c * np.asarray(maritime_anom, dtype=np.float64)

    seasonality = p.continentality_c * inland
    return t.astype(np.float32), seasonality.astype(np.float32)


def _lapse_c(elevation_m, p: ClimateParams):
    """Cooling with height, C. Zero at and below sea level."""
    return (p.lapse_rate_c_per_km * p.climate_relief_gain
            * np.maximum(elevation_m, 0.0) / 1000.0)


def sea_level_temperature(temperature_c, elevation_m, p: ClimateParams):
    """Surface temperature with the lapse term taken back out."""
    return np.asarray(temperature_c, dtype=np.float64) + _lapse_c(elevation_m, p)


def band_shift_deg(lat_deg, decl_deg, p: ClimateParams):
    """How far the circulation slides with the sun, per latitude.

    Damped because the ITCZ does not track the subsolar point one for one: the ocean's heat
    capacity holds it back, so Earth's migrates roughly 0 to 10 degrees over a year against
    a subsolar point covering 47. Land does move further -- the monsoon trough reaches 25 N
    over India -- but that is the thermal low in `monsoon_wind`, not the zonal mean.

    TAPERED WITH LATITUDE. Shifting every band by the same 9.4 degrees moves the
    mid-latitude westerlies too, and since the bands are only 30 degrees wide that reverses
    the prevailing wind for any cell within 9 degrees of a boundary. Earth does not work
    that way: the ITCZ swings, the storm track shifts a little, and the westerlies at 45
    degrees blow from the west in every month of the year.

    Kept on those grounds alone. It was added while chasing a collapse in the rain shadow
    (1.56x to 1.08x) and did not fix it -- the cause was `compute_seasons` returning one
    season's wind beside a year's rainfall, and correcting that took the ratio to 1.48x with
    the taper contributing nothing measurable either way.
    """
    lat = np.abs(np.asarray(lat_deg, dtype=np.float64))
    taper = np.maximum(0.0, 1.0 - (lat / p.itcz_taper_deg) ** 2)
    return p.itcz_follow * float(decl_deg) * taper


def _meander(grid, p: ClimateParams):
    """The wobble of the circulation bands, in units of `meander_deg`. None when it is off."""
    if p.meander_deg <= 0.0:
        return None
    from terrain import noise
    out = np.empty(grid.cell_count, dtype=np.float64)
    noise.fbm(np.ascontiguousarray(grid.xyz), noise.permutation(noise.sub_seed("wind", p.wind_seed)),
              noise.GRAD3, 3, p.meander_frequency, 2.0, 0.5, out)
    return out


def _effective_lat(grid, p: ClimateParams, decl_deg=0.0, meander=None):
    """Latitude measured from the circulation's centre, with the bands wobbled.

    Two separate displacements of the same coordinate. The wobble is spatial and standing
    in for Rossby waves; the shift is seasonal and is what carries the wet band over a
    tropical continent in its summer and away again in its winter.
    """
    lat = grid.lat.astype(np.float64)
    lat = lat - band_shift_deg(lat, decl_deg, p)
    if p.meander_deg <= 0.0:
        return np.clip(lat, -90.0, 90.0)
    if meander is None:
        meander = _meander(grid, p)
    return np.clip(lat + p.meander_deg * meander, -90.0, 90.0)


def wind_field(grid, p: ClimateParams, decl_deg=0.0, meander=None):
    """Surface wind from the three-cell circulation, as tangent vectors.

    Bands are easterly 0-30 (trades), westerly 30-60, easterly 60-90 (polar). Writing the
    zonal component as -cos(pi*(|lat|-15)/30) puts the band centres at 15/45/75 degrees and
    zeroes the wind at 0/30/60/90 -- the doldrums, horse latitudes and polar front, which
    is where the real circulation goes slack.

    The meridional component follows from the same expression: surface flow is equatorward
    in the Hadley and Polar cells and poleward in the Ferrel cell, which is exactly where
    the zonal sign flips, so v is proportional to sign(lat) * u.
    """
    lat = _effective_lat(grid, p, decl_deg=decl_deg, meander=meander)
    u = -p.wind_speed * np.cos(np.pi * (np.abs(lat) - 15.0) / 30.0)
    v = p.meridional_fraction * np.sign(lat) * u

    xyz = grid.xyz
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(np.broadcast_to(pole, xyz.shape), xyz)
    norm = np.linalg.norm(east, axis=1, keepdims=True)
    east = np.divide(east, norm, out=np.zeros_like(east), where=norm > 1e-12)
    north = np.cross(xyz, east)

    wind = u[:, None] * east + v[:, None] * north
    return np.ascontiguousarray(wind, dtype=np.float64)


@njit(cache=True, parallel=True)
def _thermal_gradient(xyz, nbr, arc_dist, field, grad):
    """Surface gradient of a scalar on the mesh, as a tangent vector per cell.

    Same tangent construction the advection weights use, so "uphill in temperature" and
    "downwind" are measured in one geometry rather than two.
    """
    n = xyz.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        gx = gy = gz = 0.0
        total = 0.0
        for s in range(k):
            j = nbr[i, s]
            if j < 0:
                continue
            d = arc_dist[i, s]
            if d <= 0.0:
                continue
            dot = xyz[j, 0] * xyz[i, 0] + xyz[j, 1] * xyz[i, 1] + xyz[j, 2] * xyz[i, 2]
            tx = xyz[j, 0] - dot * xyz[i, 0]
            ty = xyz[j, 1] - dot * xyz[i, 1]
            tz = xyz[j, 2] - dot * xyz[i, 2]
            tn = np.sqrt(tx * tx + ty * ty + tz * tz)
            if tn <= 0.0:
                continue
            slope = (field[j] - field[i]) / d
            gx += slope * tx / tn
            gy += slope * ty / tn
            gz += slope * tz / tn
            total += 1.0
        if total > 0.0:
            grad[i, 0] = gx / total
            grad[i, 1] = gy / total
            grad[i, 2] = gz / total
        else:
            grad[i, 0] = grad[i, 1] = grad[i, 2] = 0.0
    return grad


def monsoon_wind(grid, land_mask, sea_level_c, p: ClimateParams, decl_deg=0.0,
                 meander=None):
    """The three-cell wind, plus a component blowing toward summer-heated land.

    This is the term that makes a monsoon a monsoon. Migrating the circulation bands with
    the sun (`itcz_lat`) moves the wet band over a tropical continent and gives it a wet
    season, but the wind itself never turns round: at a fixed latitude it is the same
    easterly in January as in July. A real monsoon REVERSES, because summer heating over a
    continent drops the surface pressure and pulls maritime air in, and winter cooling does
    the opposite.

    Modelled as flow up the land-sea temperature contrast -- toward the warm anomaly, which
    is inland in summer and offshore in winter. The contrast is measured against the zonal
    mean so it is a land-sea difference rather than the equator-to-pole gradient, which is
    far larger and would otherwise swamp it and simply blow everything equatorward.

    `sea_level_c` is temperature REDUCED TO SEA LEVEL (`sea_level_temperature`). Surface
    pressure answers to how warm the column is, not to how high the ground is: given surface
    temperature, every range read as a cold anomaly and generated a wind off its own flanks,
    all year, in the term that is supposed to turn round with the seasons.
    """
    wind = wind_field(grid, p, decl_deg=decl_deg, meander=meander)
    if p.monsoon_c <= 0.0:
        return wind

    t = np.asarray(sea_level_c, dtype=np.float64)
    contrast = np.ascontiguousarray(t - _band_mean(t, grid.lat, np.ones_like(t),
                                                   p.zonal_band_deg)[1])
    grad = np.empty((grid.cell_count, 3), dtype=np.float64)
    _thermal_gradient(np.ascontiguousarray(grid.xyz),
                      np.ascontiguousarray(grid.neighbours),
                      np.ascontiguousarray(grid.arc_dist, dtype=np.float64),
                      contrast, grad)

    # Scale so the term is comparable to `wind_speed` for a contrast of monsoon_ref_c
    # degrees across one cell; without a reference the units are metres and the result is
    # either nothing or everything.
    # No land mask on the result. The contrast is near zero over open water anyway -- that
    # is what makes it a land-sea signal -- so masking would only be belt and braces.
    ref = p.monsoon_ref_c / (p.monsoon_ref_km * float(grid.radius_km) / R_WORLD_KM)
    return np.ascontiguousarray(wind + (p.monsoon_c / ref) * grad)


# --------------------------------------------------------------------------------------
# Ocean currents and heat transport
# --------------------------------------------------------------------------------------


@njit(cache=True, parallel=True)
def _deflect_and_bound(xyz, nbr, lat, wind, is_ocean, ekman_rad, cur):
    """Ekman-deflect the wind over water, then make the result follow the coast.

    Two steps, and the second is the one that matters for heat transport. Deflection alone
    gives a gyre-like swirl but lets flow run straight into a continent, where the advection
    would simply stop. Removing the shoreward component instead turns the flow ALONG the
    coast -- which is how a subtropical gyre acquires a poleward western boundary, and the
    poleward western boundary is the entire Norway-against-Labrador effect.
    """
    n = xyz.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        cur[i, 0] = 0.0
        cur[i, 1] = 0.0
        cur[i, 2] = 0.0
        if not is_ocean[i]:
            continue
        # Rotate the tangent vector about the outward normal. n x v is v turned 90 degrees
        # anticlockwise seen from outside, so a positive angle turns left; the north needs
        # a right turn, hence the sign of the latitude.
        a = -ekman_rad if lat[i] >= 0.0 else ekman_rad
        ca, sa = np.cos(a), np.sin(a)
        nx, ny, nz = xyz[i, 0], xyz[i, 1], xyz[i, 2]
        wx, wy, wz = wind[i, 0], wind[i, 1], wind[i, 2]
        vx = wx * ca + (ny * wz - nz * wy) * sa
        vy = wy * ca + (nz * wx - nx * wz) * sa
        vz = wz * ca + (nx * wy - ny * wx) * sa

        # Collect the unit tangent direction toward each land neighbour, then project the
        # flow off every one of them that it still points into.
        #
        # Projecting off their AVERAGE is not enough, and the failure is not exotic: a cell
        # in a strait or at the head of a bay has land on two sides, the mean normal points
        # between them, and removing that one component leaves flow running straight into
        # one of the two. Measured before this loop: 1,580 coastal cells leaking, the worst
        # of them at full speed into the shore.
        ld = np.empty((6, 3), dtype=np.float64)
        n_land = 0
        for s in range(k):
            j = nbr[i, s]
            if j < 0 or is_ocean[j]:
                continue
            dot = xyz[j, 0] * nx + xyz[j, 1] * ny + xyz[j, 2] * nz
            dx = xyz[j, 0] - dot * nx
            dy = xyz[j, 1] - dot * ny
            dz = xyz[j, 2] - dot * nz
            dn = np.sqrt(dx * dx + dy * dy + dz * dz)
            if dn > 0.0:
                ld[n_land, 0] = dx / dn
                ld[n_land, 1] = dy / dn
                ld[n_land, 2] = dz / dn
                n_land += 1
        # Sweeping repeatedly because removing one component can reintroduce another; a
        # cell walled in on every side converges to no current at all, which is correct.
        for _ in range(8):
            worst = 0.0
            for m in range(n_land):
                into = vx * ld[m, 0] + vy * ld[m, 1] + vz * ld[m, 2]
                if into > 0.0:
                    vx -= into * ld[m, 0]
                    vy -= into * ld[m, 1]
                    vz -= into * ld[m, 2]
                    if into > worst:
                        worst = into
            if worst <= 1e-12:
                break

        # Normalise, then CHECK, and drop the cell entirely if the result still runs ashore.
        # A cell whose land neighbours span more than half the compass has no admissible
        # direction at all: the sweeps shrink the vector toward zero, and normalising that
        # turns leftover rounding into a confident unit vector pointing wherever the noise
        # lay -- often straight inland. Enforcing the invariant on the final vector is both
        # exact and self-describing, where thresholds on the magnitude only ever moved the
        # worst leak around (0.89 into the shore, then 0.028).
        speed = np.sqrt(vx * vx + vy * vy + vz * vz)
        if speed <= 1e-12:
            continue
        vx, vy, vz = vx / speed, vy / speed, vz / speed
        ok = True
        for m in range(n_land):
            if vx * ld[m, 0] + vy * ld[m, 1] + vz * ld[m, 2] > 1e-9:
                ok = False
                break
        if ok:
            cur[i, 0] = vx
            cur[i, 1] = vy
            cur[i, 2] = vz
    return cur


def current_field(grid, land_mask, p: ClimateParams, meander=None):
    """Surface ocean current, as tangent vectors. Zero on land.

    Wind-driven rather than prescribed. The three-cell circulation already alternates
    easterly (0-30) and westerly (30-60), and a constant Ekman deflection turns that
    alternation into a closed anticyclonic gyre in each basin without anything having to
    know where the basins are.
    """
    wind = wind_field(grid, p, meander=meander)
    cur = np.zeros((grid.cell_count, 3), dtype=np.float64)
    _deflect_and_bound(np.ascontiguousarray(grid.xyz), np.ascontiguousarray(grid.neighbours),
                       np.ascontiguousarray(grid.lat, dtype=np.float64), wind,
                       np.ascontiguousarray(~np.asarray(land_mask)),
                       float(np.radians(p.ekman_deg)), cur)
    return cur


@njit(cache=True, parallel=True)
def _advect_relax(field, nbr, rev, out_w, target, relax, pinned, new):
    """One relaxation sweep: what arrives from upwind, pulled back toward a local target.

    Used twice with different flow fields. Over the sea it advects temperature along the
    CURRENT, pinned on land, and gives the sea surface anomaly. Over land it advects that
    anomaly along the WIND, pinned at sea, and is how maritime air reaches inland.

    A weighted MEAN of the upwind cells, not a weighted sum. `_advect_step` below documents
    what happens with a sum: incoming weights exceed one wherever flow converges, the
    operator is not a contraction, and moisture had to be capped at saturation to stop it
    diverging to 1.3e7 mm/yr. A mean is bounded by the extremes of its inputs by
    construction, so temperature needs no cap and nothing to tune -- and it is the right
    physics anyway, since mixing two bodies of water averages their heat rather than
    accumulating it.

    Returns the largest change any cell made.
    """
    worst = 0.0
    n = field.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        if pinned[i]:
            new[i] = target[i]
            continue
        acc = 0.0
        total = 0.0
        for s in range(k):
            j = nbr[i, s]
            t = rev[i, s]
            if j < 0 or t < 0:
                continue
            w = out_w[j, t]
            if w <= 0.0:
                continue
            acc += w * field[j]
            total += w
        upstream = acc / total if total > 0.0 else target[i]
        new[i] = (1.0 - relax) * upstream + relax * target[i]
        worst = max(worst, abs(new[i] - field[i]))
    return worst


def _relax_to_target(field, nbr, rev, out_w, target, relax, pinned, tol):
    """Sweep `_advect_relax` until no cell is further than `tol` from the fixed point.

    Every sweep contracts the error by at least (1 - relax), so a sweep that moved nothing
    by more than `change` leaves at most change*(1 - relax)/relax still to go. That bound is
    the stopping test; the change alone would stop a long-reach field far too early.
    """
    new = np.empty_like(field)
    cap = int(np.ceil(20.0 / relax))
    for _ in range(cap):
        change = _advect_relax(field, nbr, rev, out_w, target, relax, pinned, new)
        field, new = new, field
        if change * (1.0 - relax) <= tol * relax:
            return field
    raise RuntimeError(f"anomaly not within {tol} C after {cap} sweeps; last moved {change:.2g}")


def sst_anomaly(grid, land_mask, equilibrium_c, p: ClimateParams, spacing_km=None,
                rev=None, meander=None):
    """Departure of sea surface temperature from its own latitude's equilibrium.

    Positive where a current has brought warmer water than belongs here, negative where it
    has brought colder. Land is zero.

    NOTE that `wind_speed = 0` is not the way to switch this off. With no wind there is no
    advection, but `_outgoing_weights` still returns the isotropic `eddy` share, so the
    sweep degenerates to Laplacian smoothing of a curved equilibrium profile and leaves a
    small anomaly near the equator and the poles. That is diffusion, and it is real; the
    switch is `ocean_heat_c = 0`.
    """
    is_ocean = np.ascontiguousarray(~np.asarray(land_mask))
    if not is_ocean.any() or p.ocean_heat_c == 0.0:
        return np.zeros(grid.cell_count, dtype=np.float32)

    nbr = np.ascontiguousarray(grid.neighbours)
    out_w = np.zeros(nbr.shape, dtype=np.float64)
    _outgoing_weights(np.ascontiguousarray(grid.xyz), nbr,
                      current_field(grid, land_mask, p, meander), p.eddy, out_w,
                      _sides(grid, p))
    if rev is None:
        rev = _reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))

    eq = np.ascontiguousarray(equilibrium_c, dtype=np.float64)
    pinned = np.ascontiguousarray(~is_ocean)
    relax = per_step_relax(grid, p.current_scale_km, spacing_km)
    sst = _relax_to_target(eq.copy(), nbr, rev, out_w, eq, relax, pinned, p.anomaly_tol_c)
    anom = np.where(is_ocean, sst - eq, 0.0)

    # Strip the zonal mean, and not as a cosmetic step. What is left after advection is a
    # net POLEWARD heat transport -- measured -5.4 C in the zonal mean at 30-45 degrees and
    # +2.8 C at 60-75 -- which is correct physics and must still not be added here, because
    # it is already in `t_equator_c` and `t_pole_c`. Those are calibrated against Earth, and
    # Earth's equator-to-pole gradient is as shallow as it is BECAUSE its oceans move heat
    # poleward. Adding a modelled transport on top of a profile that already contains one
    # counts it twice, and the result was a redistributed latitude profile rather than a
    # broken one: zonality 0.9926 -> 0.9830 with the mean left in.
    #
    # The departure from the zonal mean is the part that is genuinely new information -- it
    # is where a basin's western boundary differs from its eastern -- and it is what
    # `t_equator_c` cannot contain, because a single latitude profile has nowhere to put it.
    if p.strip_zonal_mean:
        anom -= _band_mean(anom, grid.lat, is_ocean, p.zonal_band_deg)[1]
        anom = np.where(is_ocean, anom, 0.0)
    return anom.astype(np.float32)


def maritime_anomaly(grid, land_mask, sst_anom, wind, p: ClimateParams, spacing_km=None,
                     rev=None):
    """Carry the sea surface anomaly inland ON THE WIND.

    The first version of this decayed the anomaly isotropically with distance from the
    coast, and it could not produce the effect it exists for. Measured: a mean land
    temperature change of 1.1 C and zonality 0.9926 -> 0.9805, against a maximum of 10.4 C
    at the coast. The extremes were right and the field was still a latitude profile.

    Isotropic decay was the wrong model, because the Norway-against-Labrador contrast is
    not that one coast sits next to warmer water. It is that the westerlies carry Atlantic
    air hundreds of kilometres INTO Europe, while at the same latitude in Labrador the wind
    blows from the continent out to sea and the warm water offshore never reaches the land.
    Direction is the whole mechanism, and distance alone throws it away.

    So the anomaly advects on the wind field, using the same sweep the currents use and
    relaxing toward zero over land -- an air mass losing its maritime character as the
    continent works on it. `maritime_scale_km` sets how far inland it gets.
    """
    anom = np.asarray(sst_anom, dtype=np.float64)
    if p.ocean_heat_c == 0.0 or not np.any(anom):
        return np.zeros(grid.cell_count, dtype=np.float32)

    nbr = np.ascontiguousarray(grid.neighbours)
    out_w = np.zeros(nbr.shape, dtype=np.float64)
    _outgoing_weights(np.ascontiguousarray(grid.xyz), nbr, wind, p.eddy, out_w,
                      _sides(grid, p))
    if rev is None:
        rev = _reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))

    # Ocean cells hold the sea surface anomaly; land relaxes toward zero.
    is_ocean = np.ascontiguousarray(~np.asarray(land_mask))
    target = np.ascontiguousarray(np.where(is_ocean, anom, 0.0))
    relax = per_step_relax(grid, p.maritime_scale_km, spacing_km)
    air = _relax_to_target(target.copy(), nbr, rev, out_w, target, relax, is_ocean,
                           p.anomaly_tol_c)
    return air.astype(np.float32)


def _band_mean(values, lat_deg, valid, band_deg):
    """Latitude-band means of `values` over `valid`, evaluated smoothly at each cell.

    INTERPOLATED between band centres, not held constant across each band, and the
    difference is visible from orbit. Taking a cell's own band's mean makes the subtracted
    field a staircase, so every band edge is a step -- measured at 0.11 C median and 1.55 C
    at worst on a 2 degree grid. That is small, and it still ruled the map: a large desert
    interior sits near the arid threshold over its whole area rather than at scattered
    cells, so one step flips a whole band at once. The classification came out ruled with
    horizontal stripes, and a Fourier transform of the class fraction against latitude put
    them at 2.02 degrees -- `zonal_band_deg`, exactly.

    Linear interpolation between band centres removes the steps outright and costs one
    np.interp. Bands with nothing in them are skipped rather than treated as zero, so a
    latitude with no ocean does not drag its neighbours down.
    """
    n_bands = max(int(round(180.0 / band_deg)), 1)
    lat = np.asarray(lat_deg, dtype=np.float64)
    idx = np.clip(((lat + 90.0) / 180.0 * n_bands).astype(np.int64), 0, n_bands - 1)
    w = np.asarray(valid, dtype=np.float64)
    count = np.bincount(idx, weights=w, minlength=n_bands)
    total = np.bincount(idx, weights=w * np.asarray(values, dtype=np.float64),
                        minlength=n_bands)
    np.divide(total, count, out=total, where=count > 0)

    filled = count > 0
    if not filled.any():
        return total, np.zeros_like(lat)
    centres = -90.0 + (np.arange(n_bands) + 0.5) * (180.0 / n_bands)
    return total, np.interp(lat, centres[filled], total[filled])


# --------------------------------------------------------------------------------------
# Moisture transport
# --------------------------------------------------------------------------------------


def _outgoing_weights(xyz, nbr, wind, eddy, out_w, edge=None):
    """Fraction of a cell's moisture leaving toward each neighbour, by wind alignment.

    `edge` is the length of the side shared with each neighbour, `grid.edge_len`, and makes
    each share the flow through that side: alignment times its length. Without it every
    side counts the same, which is right for a regular hexagon only. Along the 30 edges of
    the icosahedron the grid bends and a cell's sides differ by half, so by alignment alone
    the shares arriving at a cell there summed to 1.5% more or less than one under a
    uniform wind, against 0.01% on any other line, and rainfall carried a one-cell line
    along every one of them. With the lengths the error is 0.04%. See `_outflow`.
    """
    if edge is None:
        edge = np.ones(nbr.shape, dtype=np.float64)
    return _outflow(xyz, nbr, wind, eddy, np.ascontiguousarray(edge, dtype=np.float64), out_w)


def _sides(grid, p):
    """The `edge` of `_outgoing_weights` for these settings: None unless `edge_weighted`."""
    return grid.edge_len if p.edge_weighted else None


@njit(cache=True, parallel=True)
def _outflow(xyz, nbr, wind, eddy, edge, out_w):
    """`_outgoing_weights`, with every side's length given.

    `eddy` blends in an isotropic component standing for turbulent mixing, and it is not
    optional. The zonal wind passes through exactly zero at 0, 30, 60 and 90 degrees where
    the circulation cells meet, so on pure advection those cells have no outgoing weights
    at all: they accept moisture from every neighbour and never release any. They became
    traps that filled to saturation and dumped the excess every iteration, producing
    129,000 mm/yr spikes along four latitude lines. A small isotropic term guarantees every
    cell exports moisture.
    """
    n = xyz.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        speed = np.sqrt(wind[i, 0] ** 2 + wind[i, 1] ** 2 + wind[i, 2] ** 2)
        degree = 0
        for s in range(k):
            if nbr[i, s] >= 0:
                degree += 1
        total = 0.0
        for s in range(k):
            out_w[i, s] = 0.0
            j = nbr[i, s]
            if j < 0:
                continue
            if speed <= 0.0:
                continue
            # Tangent direction from i to j.
            dot = xyz[j, 0] * xyz[i, 0] + xyz[j, 1] * xyz[i, 1] + xyz[j, 2] * xyz[i, 2]
            dx = xyz[j, 0] - dot * xyz[i, 0]
            dy = xyz[j, 1] - dot * xyz[i, 1]
            dz = xyz[j, 2] - dot * xyz[i, 2]
            dn = np.sqrt(dx * dx + dy * dy + dz * dz)
            if dn <= 0.0:
                continue
            align = (wind[i, 0] * dx + wind[i, 1] * dy + wind[i, 2] * dz) / (dn * speed)
            if align > 0.0:
                out_w[i, s] = align * edge[i, s]
                total += align * edge[i, s]
        if total > 0.0:
            for s in range(k):
                out_w[i, s] /= total
        # Blend toward isotropic spreading. Equal shares, whatever the sides: every cell
        # then receives exactly as many shares as it has neighbours.
        share = eddy / degree if degree > 0 else 0.0
        for s in range(k):
            if nbr[i, s] < 0:
                continue
            out_w[i, s] = (1.0 - eddy) * out_w[i, s] + share
    return out_w


@njit(cache=True)
def _reverse_slots(nbr, rev):
    """rev[i, s] = the slot in neighbour nbr[i,s] that points back at i.

    Precomputed once so the advection sweep can be a parallel gather instead of a scatter;
    scattering would race under prange.
    """
    n, k = nbr.shape
    for i in range(n):
        for s in range(k):
            rev[i, s] = -1
            j = nbr[i, s]
            if j < 0:
                continue
            for t in range(k):
                if nbr[j, t] == i:
                    rev[i, s] = t
                    break
    return rev


def rainout_factor(grid, p: ClimateParams, decl_deg=0.0, meander=None):
    """Where the three-cell circulation has air rising (wet) versus subsiding (dry).

    cos(pi*|lat|/30) is +1 at 0 and 60 degrees -- the ITCZ and the polar front, where air
    ascends -- and -1 at 30 and 90, the horse latitudes and the poles, where it descends.
    Suppressing background rainout in the descending bands puts the subtropical deserts
    where they belong, while leaving orographic rainfall intact, so a range inside the
    desert belt still catches rain the way the Atlas does on the edge of the Sahara.
    """
    ascent = 0.5 + 0.5 * np.cos(
        np.pi * np.abs(_effective_lat(grid, p, decl_deg=decl_deg, meander=meander))
        / 30.0)
    return p.subsidence_floor + (1.0 - p.subsidence_floor) * ascent


@njit(cache=True, parallel=True)
def _advect_step(moisture, nbr, rev, out_w, lift_loss, retain, source, capacity,
                 recycle, new_m, precip):
    """One fixed-point sweep: gather from upwind, precipitate, add the ocean source.

    The saturation cap is doing more than adding realism -- it is what makes the iteration
    converge at all. Incoming weights sum to more than one wherever the wind converges, so
    without a ceiling the fixed point is not a contraction and moisture grows without bound
    in convergence zones: measured 1.3e7 mm/yr before this was added. Capping at the
    Clausius-Clapeyron capacity bounds the operator and supplies the mechanism that makes
    convergence zones like the ITCZ rain heavily rather than diverge.

    THE OUTPUT DISTRIBUTION IS TWICE AS WIDE AS EARTH'S AND NOTHING *HERE* FIXES IT. Land
    rainfall comes out with a log10 standard deviation of 0.83 against Earth's ~0.45, and
    the wettest 5% of land takes 47.5% of all land rain against roughly 15%. Recorded here
    because the obvious diagnosis is wrong and the obvious knobs do not work.

    SOMETHING OUTSIDE THIS FUNCTION DID FIX MOST OF IT, and the six-knob table below is
    what made that finding possible rather than what refuted it. `river_evaporation` -- a
    moisture source read off the routed discharge, strongest exactly where water already
    collects and bounded by saturation once it arrives -- takes log10 sd from 2.146 to
    0.681 at n=785 and the wettest 5% from 64.1% of the rain to 53.1%. The knobs below all
    failed because every one of them is a coefficient on transport that was already there;
    the spread needed a new source, not a reweighting of the old one. What follows is
    therefore still true as written -- none of these six move it -- and no longer the last
    word on the defect.

    It is NOT convergence. The wettest 5% of land has a median incoming advection weight of
    1.001 against 0.999 for the other 95% -- identical -- and only 11.9% of those cells are
    even saturated. A `convective_efficiency` factor scaling the overflow above was written
    and measured before being reverted: a tenfold change moved log10 sd 0.837 -> 0.823.
    Nothing above depends on it, so the surplus is not where the tail rain comes from.

    What the tail is instead is the two intended mechanisms multiplying. The wettest cells
    hold 5.3x the moisture of the rest AND sit where `rainout_factor` is ~1 rather than at
    `subsidence_floor`; wet-and-ascending against dry-and-subsiding is a product, not a sum.
    So the spread is the three-cell circulation being the only thing that shapes rainfall,
    and every knob on it trades one Earth comparison for another. Measured on one world
    (log10 sd, land median mm, share of rain in the wettest 5%):

        shipped                  0.833   321   47.5%
        background_rainout 2x    1.048   264   55.0%      drier median, fatter tail
        background_rainout 0.5x  1.072   321   42.1%
        eddy 0.07 -> 0.70        0.916   231   51.9%      narrower, but median falls
        land_recycling 0.85      1.047   357   42.6%      mild, and fights the shadow
        iterations 400 -> 1200   1.055   317   47.0%      converged AT THAT RADIUS only

    (The single-solve figures run wider than the shipped 0.833 because averaging the four
    seasons compresses the distribution.) This is the same limit already recorded at the
    top of this module: a surface-only model has no aloft. The anchor is chosen to make the
    best of it -- see `target_median_precip_mm` -- and the shape is left alone.

    THE DRY INTERIOR IS NOT A CAPACITY PROBLEM, which is worth knowing because capacity is
    the obvious suspect: interiors are the cold high ground, `capacity` has a floor of 0.05,
    and moisture is truncated to it every sweep. Measured on a converged n=512 solve, by
    distance from the coast:

                          0-1 km   2-4 km   4-8 km  8-16 km    16+ km
        temperature C       13.3     10.8     13.4     17.8      21.9
        capacity           0.904    0.776    0.907     1.18      1.51
        moisture           0.292    0.108   0.0343   4.4e-4    0.0357
        moisture/capacity  0.514    0.281   0.0714   4.1e-4    0.0236
        saturated cells        0        0        0        0         0

    Capacity RISES inland -- continental interiors run hotter, not colder, once they are
    away from the sea -- and not one land cell anywhere is at its ceiling. So the air inland
    has room for water it never receives. The dryness is transport, not thermodynamics, and
    a source that scales with capacity would be aiming at the wrong term.

    Nor does the decay rate come from the arithmetic here. With `land_recycling` the
    per-sweep multiplier over land is 1 - relax*rainout_factor*(1 - recycling), an e-folding
    of 18 world km at n=512 with air ascending and 181 with it subsiding. The measured
    e-folding is 1 to 2 km. Between 30x and 100x of the decay is therefore geometric -- the
    streamline from the sea to an interior cell is far longer than the straight line, and
    `out_w` spreads each parcel over several neighbours on the way -- rather than anything
    the rainout constants control. That is an argument for a moisture source standing IN the
    interior, and against tuning the ones that are already there.

    At Earth size that source is now the upper layer, `aloft_rain`: moisture that crosses
    the coast above the surface layer and its rainouts, so the path length that decays the
    surface layer does not decay it. It is off on the small planet.
    """
    n = moisture.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        incoming = 0.0
        for s in range(k):
            j = nbr[i, s]
            t = rev[i, s]
            if j < 0 or t < 0:
                continue
            incoming += moisture[j] * out_w[j, t]
        # Orographic rainout on the way in, then background rainout.
        kept = incoming * lift_loss[i] * retain[i]
        rained = incoming - kept
        total = kept

        # Evaporation fills the SATURATION DEFICIT; it does not pump moisture into air that
        # is already saturated. Adding it unconditionally and dumping the overflow as rain
        # made the ocean rain out its own evaporation on the spot -- over 10,000 mm/yr across
        # most of the sea -- leaving only a trickle to advect onto land.
        if source[i] > 0.0:
            room = capacity[i] - total
            if room > 0.0:
                total += source[i] if source[i] < room else room

        # Evapotranspiration: some of what just fell goes back up and rains again inland.
        total += recycle[i] * rained
        if total > capacity[i]:
            rained += total - capacity[i]
            total = capacity[i]
        precip[i] = rained
        new_m[i] = total
    return new_m, precip


@njit(cache=True, parallel=True)
def drift_rain(precip, nbr, rev, out_w, fall, spread=0.0):
    """Carry rain downwind before it lands: `fall` of what is aloft lands each hop.

    The rest moves on through w = (1 - spread) * out_w + spread / degree. A row of w that
    sums to less than one (calm air, where only the eddy share leaves) lands its shortfall
    where it is, so no water is made or lost. A parcel takes (1 - fall) / fall hops on
    average, so fall = 1 / (1 + drift / spacing) carries it `drift` on average.
    """
    n, k = nbr.shape
    w = np.zeros((n, k), dtype=np.float64)
    stay = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        degree = 0
        for s in range(k):
            if nbr[i, s] >= 0:
                degree += 1
        row = 0.0
        for s in range(k):
            if nbr[i, s] >= 0:
                w[i, s] = (1.0 - spread) * out_w[i, s] + spread / degree
                row += w[i, s]
        stay[i] = 1.0 - row if row < 1.0 else 0.0

    landed = np.zeros(n, dtype=np.float64)
    aloft = precip.astype(np.float64)
    rest = np.empty(n, dtype=np.float64)
    limit = 1e-12 * np.sum(aloft)
    while np.sum(aloft) >= limit and limit > 0.0:
        for i in prange(n):
            landed[i] += fall * aloft[i]
            rest[i] = (1.0 - fall) * aloft[i]
            landed[i] += stay[i] * rest[i]
        for i in prange(n):
            incoming = 0.0
            for s in range(k):
                j = nbr[i, s]
                t = rev[i, s]
                if j < 0 or t < 0:
                    continue
                incoming += rest[j] * w[j, t]
            aloft[i] = incoming
    for i in prange(n):
        landed[i] += aloft[i]
    return landed


# --------------------------------------------------------------------------------------
# The upper moisture layer.
#
# The surface layer above has no aloft: what reaches an interior must ride the surface wind
# from the coast through every rainout on the way, so the coast takes the water and the
# interior gets the remainder of a remainder (`_advect_step` records the measurements). At
# Earth size that left the 4.9 million km^2 basin of the seed-42 world at 500 mm against
# 1,700 mm within 100 km of the sea, and its river at 440 km^3/yr where Earth's largest
# carry thousands. Real water vapour stays aloft about nine days and travels thousands of
# km before it falls. This layer is that: a share of the ocean's evaporation rises into it,
# it travels on the same wind, and it rains out over `aloft_rainout_km`, faster where air
# rises (`rainout_factor`). Nothing tops it up from below and there is no saturation cap:
# it is linear, and in steady state it rains out exactly what rose into it.
#
# It is solved on a coarser grid of its own, ALOFT_N, and interpolated back. A field that
# varies over thousands of km needs no 10 km cells, and on the fine grid its slow decay
# took over 3,000 sweeps (50 s) a season without converging at n=785. At n=64 a cell is
# about 110 km on Earth, the size of a weather model's.
ALOFT_N = 64
_ALOFT_MESHES = {}


def _grid_frequency(grid):
    """The Goldberg frequency n of a grid of 10 n^2 + 2 cells."""
    return int(round(np.sqrt((grid.cell_count - 2) / 10.0)))


def _aloft_mesh(grid):
    """(coarse grid, nearest coarse cell of each cell, (N, 3) coarse cells and weights to
    interpolate each cell from), or None when the grid is no finer than ALOFT_N.

    Kept per mesh: a Goldberg grid is fixed by its frequency, and the radius only scales it.
    """
    from scipy.spatial import cKDTree

    from terrain.grid import build_goldberg

    n = min(ALOFT_N, _grid_frequency(grid))
    if n >= _grid_frequency(grid):
        return None
    key = (grid.cell_count, n, float(grid.radius_km))
    if key not in _ALOFT_MESHES:
        coarse = build_goldberg(n, radius_km=float(grid.radius_km))
        dist, idx = cKDTree(coarse.xyz).query(grid.xyz, k=3, workers=-1)
        w = 1.0 / np.maximum(dist, 1e-9) ** 2
        w /= w.sum(axis=1, keepdims=True)
        near = np.ascontiguousarray(idx[:, 0], dtype=np.int64)
        if np.bincount(near, minlength=coarse.cell_count).min() == 0:
            raise AssertionError("upper layer: a coarse cell holds no cell of the grid")
        _ALOFT_MESHES[key] = coarse, near, idx.astype(np.int64), w
    return _ALOFT_MESHES[key]


@njit(cache=True, parallel=True)
def _aloft_rainout(moisture, nbr, rev, out_w, retain, rain):
    """Rain out of the converged upper layer: the share of what arrives that falls, plus
    what a cell cannot pass on (calm air, where only the eddy share leaves), so no water is
    lost."""
    n, k = nbr.shape
    for i in prange(n):
        incoming = 0.0
        row = 0.0
        for s in range(k):
            if nbr[i, s] >= 0:
                row += out_w[i, s]
            j = nbr[i, s]
            t = rev[i, s]
            if j < 0 or t < 0:
                continue
            incoming += moisture[j] * out_w[j, t]
        rain[i] = incoming * (1.0 - retain[i])
        if row < 1.0:
            rain[i] += moisture[i] * (1.0 - row)
    return rain


def aloft_rain(grid, source, wind, ascent, rainout_km, eddy, edge_weighted=False):
    """Rain out of the upper moisture layer, per cell, in the units of `source`.

    `source` is what rises into the layer each step, `wind` the wind it travels on,
    `ascent` the `rainout_factor` (1 where air rises), `rainout_km` the e-folding distance
    of its rainout where air rises, in world km at the reference radius. Solved on ALOFT_N
    (see above). Over the whole sphere the rain sums to the source, area-weighted.
    """
    source = np.asarray(source, dtype=np.float64)
    wind = np.asarray(wind, dtype=np.float64)
    ascent = np.asarray(ascent, dtype=np.float64)
    area = grid.area.astype(np.float64)
    mesh = _aloft_mesh(grid)
    if mesh is None:
        g, src, asc, w = grid, source, ascent, wind
    else:
        g, near, idx, wts = mesh
        cells = g.cell_count
        cover = np.bincount(near, weights=area, minlength=cells)
        src = np.bincount(near, weights=source * area, minlength=cells) / cover
        asc = np.bincount(near, weights=ascent * area, minlength=cells) / cover
        w = np.stack([np.bincount(near, weights=wind[:, c] * area, minlength=cells)
                      for c in range(3)], axis=1)
        x = g.xyz.astype(np.float64)
        w -= np.sum(w * x, axis=1, keepdims=True) * x   # back onto the sphere's tangent
    w = np.ascontiguousarray(w)
    nbr = np.ascontiguousarray(g.neighbours)
    xyz = np.ascontiguousarray(g.xyz, dtype=np.float64)
    spacing = mean_spacing_km(g)
    out_w = np.zeros(nbr.shape, dtype=np.float64)
    _outgoing_weights(xyz, nbr, w, eddy, out_w, g.edge_len if edge_weighted else None)
    rev = _reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))
    relax = per_step_relax(g, rainout_km, spacing)
    retain = np.ascontiguousarray(1.0 - relax * asc)
    nbr_in = np.empty(nbr.shape, dtype=np.int32)
    in_w = np.empty(nbr.shape, dtype=np.float64)
    _inflow_tables(nbr, rev, out_w, nbr_in, in_w)
    tiling = _moisture_tiling(xyz, w, nbr, spacing, g.radius_km)
    ones = np.ones(g.cell_count)
    # Enough sweeps for 60 e-foldings where the air sinks, the slowest rainout anywhere;
    # the solve stops well before that once nothing moves by more than 1e-12 of the source.
    slowest = rainout_km / max(float(asc.min()), 1e-3)
    m, _ = _solve_moisture(nbr_in, in_w, ones, retain, np.ascontiguousarray(src),
                           np.full(g.cell_count, np.inf), np.zeros(g.cell_count), tiling,
                           max_sweeps=sweeps_for_span(g, 60.0 * slowest, spacing),
                           tol=1e-12 * max(float(src.max()), 1e-300) / relax)
    rain = _aloft_rainout(m, nbr, rev, out_w, retain, np.zeros(g.cell_count))
    if mesh is not None:
        rain = np.sum(wts * rain[idx], axis=1)
    # Close the budget exactly: cells differ in area by about 1%, and the transport moves
    # amounts per cell, so the sums agree per cell rather than per km^2.
    total = float((rain * area).sum())
    if total > 0.0:
        rain *= float((source * area).sum()) / total
    return rain


# --------------------------------------------------------------------------------------
# Solving the moisture fixed point in far fewer sweeps.
#
# `_advect_step` is a Jacobi sweep: every cell reads its neighbours' moisture from the
# previous sweep, so moisture moves one cell per sweep and the loop needs `sweeps_for_span`
# of them -- 2,000 at n=785, 42% of a production run. What the loop converges TO does not
# depend on that. The sweep is monotone (more moisture upwind never means less downwind),
# so iterating from zero climbs to the least fixed point whatever order cells are updated
# in. On the finished n=785 world the 2,000 Jacobi sweeps reach it -- the largest
# per-sweep change is 1e-14 by sweep 2,000 and 8,000 sweeps change nothing -- but on the
# FIRST coupling pass they do not. That pass runs on bare Stage 1 terrain with no river
# source, and converges more slowly: at n=256, seed 2, the Jacobi loop stopped at its
# 653-sweep cap with cells still up to 12% off the converged rain (0.03-0.21% of cells
# more than 1% off, by season). The solver below ends within 1.4% there, at the same cap.
# So switching to it moved the coupled worlds, through those early passes: per-basin
# theta 0.416 -> 0.315 at n=256 seed 2, 0.282 -> 0.288 at n=785 seed 1.
#
# So this reaches the same fixed point a faster way:
#   * Gauss-Seidel in tiles. Cells are updated in place, in downwind order inside compact
#     lat/lon tiles, so a parcel crosses a whole tile in one sweep instead of one cell.
#   * Four colours. Tiles of one colour never touch, so a colour's tiles run in parallel
#     with no races, and the result is the same whatever the thread count.
#   * Converged tiles are skipped. A tile is updated only while it, or a tile next to it,
#     still moved more than the tolerance; before stopping, one sweep over every tile has
#     to pass the tolerance too, so skipping cannot end the loop early.
# `advection_span_km` stays as the cap on sweeps. Precipitation is then taken from one
# ordinary `_advect_step` sweep from the converged moisture, exactly as the loop used to.
#
# Measured at n=785 on the finished world, all four seasons, against 2,000 Jacobi sweeps:
# about 60 sweeps' worth of work instead of 2,000, and the returned float32 precipitation
# within 1 ulp in every cell. A production run's precipitation went from 953 s to 81 s.

MOISTURE_TOL = 1e-13       # converged when no cell's moisture moves more than this in a sweep
MOISTURE_TILE_CELLS = 32   # tile side, in cells
_MAX_TILE_NBRS = 32        # a tile with more neighbouring tiles is simply never skipped


@njit(cache=True, parallel=True)
def _inflow_tables(nbr, rev, out_w, nbr_in, in_w):
    """in_w[i, s] = out_w[nbr[i, s], rev[i, s]]: the weight cell i receives on slot s.

    Reading it per cell is a sequential stream, where `_advect_step` jumps into each
    neighbour's row. Missing slots point at the cell itself with weight 0.
    """
    n, k = nbr.shape
    for i in prange(n):
        for s in range(k):
            j = nbr[i, s]
            t = rev[i, s]
            if j < 0 or t < 0:
                nbr_in[i, s] = i
                in_w[i, s] = 0.0
            else:
                nbr_in[i, s] = j
                in_w[i, s] = out_w[j, t]


@njit(cache=True)
def _group_by_tile(blk, bptr, cells):
    """Counting sort of cell indices by tile."""
    fill = bptr[:-1].copy()
    for i in range(blk.shape[0]):
        b = blk[i]
        cells[fill[b]] = i
        fill[b] += 1


@njit(cache=True, parallel=True)
def _downwind_order(cells, bptr, xyz, wind, key, order):
    """Within each tile, order cells upwind first along the tile's mean wind."""
    nb = bptr.shape[0] - 1
    for b in prange(nb):
        lo = bptr[b]
        hi = bptr[b + 1]
        wx = 0.0
        wy = 0.0
        wz = 0.0
        for q in range(lo, hi):
            i = cells[q]
            wx += wind[i, 0]
            wy += wind[i, 1]
            wz += wind[i, 2]
        for q in range(lo, hi):
            i = cells[q]
            key[q] = xyz[i, 0] * wx + xyz[i, 1] * wy + xyz[i, 2] * wz
        idx = np.argsort(key[lo:hi], kind="mergesort")
        for r in range(hi - lo):
            order[lo + r] = cells[lo + idx[r]]


@njit(cache=True, parallel=True)
def _tile_neighbours(order, bptr, blk, colour, nbr, tadj, overflow, clash):
    """Neighbouring tiles of each tile, and a check that the colouring holds."""
    nb = bptr.shape[0] - 1
    k = nbr.shape[1]
    width = tadj.shape[1]
    for b in prange(nb):
        cnt = 0
        for q in range(bptr[b], bptr[b + 1]):
            i = order[q]
            for s in range(k):
                j = nbr[i, s]
                if j < 0:
                    continue
                t = blk[j]
                if t == b:
                    continue
                if colour[t] == colour[b]:
                    clash[b] = True
                seen = False
                for p in range(cnt):
                    if tadj[b, p] == t:
                        seen = True
                        break
                if seen:
                    continue
                if cnt < width:
                    tadj[b, cnt] = t
                    cnt += 1
                else:
                    overflow[b] = True


def _moisture_tiling(xyz, wind, nbr, spacing_km, radius_km, tile_cells=MOISTURE_TILE_CELLS):
    """Four-coloured lat/lon tiles about `tile_cells` across, cells in downwind order.

    Colour is (band parity, tile parity). Tiles in one band alternate because every band
    has an even number of tiles; bands alternate because a tile is many cells tall, so a
    cell's neighbours are never two bands away. The polar caps are one tile each, since
    tiles meeting at a pole would otherwise touch across it at the same parity.
    """
    n = xyz.shape[0]
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    dlat = float(np.degrees(tile_cells * spacing_km / radius_km))
    nband = max(1, int(np.ceil(180.0 / dlat)))
    band = np.minimum(((lat + 90.0) / dlat).astype(np.int64), nband - 1)
    centre = -90.0 + (np.arange(nband) + 0.5) * dlat
    ntile = np.round(360.0 * np.cos(np.radians(centre)) / dlat / 2.0).astype(np.int64) * 2
    ntile = np.maximum(ntile, 2)
    ntile[0] = ntile[-1] = 1
    off = np.concatenate([[0], np.cumsum(ntile)])
    tile = np.minimum(((lon + 180.0) / 360.0 * ntile[band]).astype(np.int64),
                      ntile[band] - 1)
    blk = np.ascontiguousarray(off[band] + tile, dtype=np.int32)
    nb = int(off[-1])
    tband = np.repeat(np.arange(nband), ntile)
    colour = ((tband % 2) * 2 + (np.arange(nb) - off[tband]) % 2).astype(np.int8)

    bptr = np.concatenate([[0], np.cumsum(np.bincount(blk, minlength=nb))]).astype(np.int64)
    cells = np.empty(n, dtype=np.int32)
    _group_by_tile(blk, bptr, cells)
    order = np.empty(n, dtype=np.int32)
    _downwind_order(cells, bptr, xyz, wind, np.empty(n), order)

    tadj = np.full((nb, _MAX_TILE_NBRS), -1, dtype=np.int32)
    overflow = np.zeros(nb, dtype=np.bool_)
    clash = np.zeros(nb, dtype=np.bool_)
    _tile_neighbours(order, bptr, blk, colour, nbr, tadj, overflow, clash)
    if clash.any():
        raise AssertionError(f"moisture tiling: {int(clash.sum())} tiles touch a tile of "
                             "their own colour, so a colour's tiles would race")
    by_colour = np.argsort(colour, kind="stable").astype(np.int32)
    cptr = np.concatenate([[0], np.cumsum(np.bincount(colour, minlength=4))])
    return order, bptr, by_colour, cptr, tadj, overflow


@njit(cache=True, parallel=True)
def _colour_sweep(m, tiles, active, order, bptr, nbr_in, in_w, lift_loss, retain, source,
                  capacity, recycle, forward, dmax_b):
    """One Gauss-Seidel pass over the active tiles of one colour, in place.

    The update is `_advect_step`'s, minus the rain it does not need to record.
    """
    k = nbr_in.shape[1]
    for q0 in prange(tiles.shape[0]):
        b = tiles[q0]
        if not active[b]:
            dmax_b[b] = 0.0
            continue
        lo = bptr[b]
        hi = bptr[b + 1]
        dm = 0.0
        for q in range(hi - lo):
            i = order[lo + q] if forward else order[hi - 1 - q]
            incoming = 0.0
            for s in range(k):
                incoming += m[nbr_in[i, s]] * in_w[i, s]
            kept = incoming * lift_loss[i] * retain[i]
            rained = incoming - kept
            total = kept
            if source[i] > 0.0:
                room = capacity[i] - total
                if room > 0.0:
                    total += source[i] if source[i] < room else room
            total += recycle[i] * rained
            if total > capacity[i]:
                total = capacity[i]
            d = abs(total - m[i])
            if d > dm:
                dm = d
            m[i] = total
        dmax_b[b] = dm


@njit(cache=True, parallel=True)
def _next_active(dmax_b, tadj, overflow, tol, active):
    """A tile stays active while it or any tile next to it moved more than `tol`."""
    nb = dmax_b.shape[0]
    for b in prange(nb):
        a = overflow[b] or dmax_b[b] > tol
        if not a:
            for p in range(tadj.shape[1]):
                t = tadj[b, p]
                if t < 0:
                    break
                if dmax_b[t] > tol:
                    a = True
                    break
        active[b] = a


def _solve_moisture(nbr_in, in_w, lift_loss, retain, source, capacity, recycle, tiling,
                    max_sweeps, tol=MOISTURE_TOL):
    """Converged moisture, from zero, by tiled Gauss-Seidel. Returns (moisture, sweeps)."""
    order, bptr, by_colour, cptr, tadj, overflow = tiling
    nb = bptr.shape[0] - 1
    m = np.zeros(nbr_in.shape[0], dtype=np.float64)
    dmax_b = np.zeros(nb, dtype=np.float64)
    active = np.ones(nb, dtype=np.bool_)
    colours = [by_colour[cptr[c]:cptr[c + 1]] for c in range(4)]
    sweeps = 0
    while sweeps < max_sweeps:
        forward = sweeps % 2 == 0
        for tiles in colours:
            _colour_sweep(m, tiles, active, order, bptr, nbr_in, in_w, lift_loss, retain,
                          source, capacity, recycle, forward, dmax_b)
        sweeps += 1
        if dmax_b.max() <= tol:
            if active.all():
                break          # a sweep over every tile moved nothing: converged
            active[:] = True   # confirm on every tile before stopping
            continue
        _next_active(dmax_b, tadj, overflow, tol, active)
    return m, sweeps


def open_water_fraction(discharge_km2, p: ClimateParams, spacing_km):
    """Share of a cell's surface that is river: channel width over cell width.

    `discharge_km2` is the routed drainage area; `river_runoff_mm` makes it a discharge.
    """
    from terrain import flow

    volume = np.maximum(np.asarray(discharge_km2, dtype=np.float64), 0.0)
    width_m = flow.channel_width_m(volume * p.river_runoff_mm * 1e-6)
    return np.clip(width_m / (spacing_km * 1000.0), 0.0, 1.0)


def precipitation(grid, elevation_m, land_mask, temperature_c, wind, p: ClimateParams,
                  spacing_km=None, decl_deg=0.0, anchor=True, discharge=None, rev=None,
                  meander=None, lake_vapour=None):
    """Steady-state moisture transport with orographic and background rainout.

    `anchor=False` returns the pattern in the solver's own arbitrary units instead of
    millimetres. `compute_seasons` needs that -- see `_annual_anchor_scale` for why a season
    must not normalise itself.

    `discharge` is the routed accumulation over land, in km^2 of contributing area, and it
    is what lets an interior be watered by rain that fell somewhere else. None -- the first
    pass of `coupled.run`, and every caller that has no topography solved yet -- gives the
    ocean-only model exactly. See `river_evaporation`.

    `lake_vapour` is the most a cell's lake may give off, in the solver's own units and zero
    off the lakes. See `compute_seasons` for where it comes from.
    """
    n = grid.cell_count
    nbr = np.ascontiguousarray(grid.neighbours)
    xyz = np.ascontiguousarray(grid.xyz)
    if spacing_km is None:
        spacing_km = mean_spacing_km(grid)

    out_w = np.zeros(nbr.shape, dtype=np.float64)
    _outgoing_weights(xyz, nbr, wind, p.eddy, out_w, _sides(grid, p))
    if rev is None:
        rev = _reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))

    # Warm air holds more water: the tropics are wet and the poles are dry deserts even
    # though both sit next to ocean.
    capacity = np.clip(
        np.exp(p.saturation_gain * (temperature_c.astype(np.float64) - 15.0)), 0.05, 4.0)
    source = np.where(~land_mask, p.evaporation * capacity, 0.0)
    # The land source rides on the same deficit-filling mechanism the ocean uses in
    # `_advect_step`, which is what keeps it bounded: it can fill air up to saturation and
    # never past it, so no amount of river can make a cell diverge.
    if discharge is not None and p.river_evaporation > 0.0:
        river = (p.river_evaporation * capacity
                 * open_water_fraction(discharge, p, spacing_km))
        source = np.where(land_mask, river, source)
    if lake_vapour is not None:
        source = np.where(land_mask & (lake_vapour > 0.0),
                          np.minimum(p.evaporation * capacity, lake_vapour), source)

    # Orographic loss: how much of an incoming parcel survives the forced ascent into
    # this cell. Averaged over the upwind neighbours, weighted by how much comes from each.
    ascent = _weighted_ascent(xyz, nbr, rev, out_w, elevation_m.astype(np.float64))
    lift_loss = np.exp(-p.orographic_coeff * np.maximum(ascent, 0.0))
    rainout = per_step_relax(grid, p.background_rainout_km, spacing_km)
    rising = rainout_factor(grid, p, decl_deg=decl_deg, meander=meander)
    retain = np.ascontiguousarray(1.0 - rainout * rising)

    recycle = np.ascontiguousarray(np.where(land_mask, p.land_recycling, 0.0))

    # Converge the moisture by tiled Gauss-Seidel (see `_solve_moisture`), then take one
    # ordinary sweep from it, so `precip` is computed exactly as the Jacobi loop computed it.
    nbr_in = np.empty(nbr.shape, dtype=np.int32)
    in_w = np.empty(nbr.shape, dtype=np.float64)
    _inflow_tables(nbr, rev, out_w, nbr_in, in_w)
    tiling = _moisture_tiling(
        xyz, np.ascontiguousarray(wind, dtype=np.float64), nbr,
        spacing_km, grid.radius_km)
    moisture, _ = _solve_moisture(
        nbr_in, in_w, lift_loss, retain, source, capacity, recycle, tiling,
        max_sweeps=sweeps_for_span(grid, p.advection_span_km, spacing_km))
    new_m = np.empty(n, dtype=np.float64)
    precip = np.zeros(n, dtype=np.float64)
    _advect_step(moisture, nbr, rev, out_w, lift_loss, retain, source, capacity, recycle,
                 new_m, precip)
    moisture = new_m

    # The upper layer, Earth size only: a share of the ocean's evaporation that travels
    # far before it falls. The surface layer keeps its own source whole; it fills a deficit
    # and the ocean's air stands near saturation, so taking the share off it would change
    # little. `moisture` stays the surface layer's.
    if p.aloft_share > 0.0 and p.aloft_rainout_km > 0.0:
        rose = np.where(land_mask, 0.0, p.aloft_share * p.evaporation * capacity)
        precip = precip + aloft_rain(grid, rose, wind, rising, p.aloft_rainout_km, p.eddy,
                                     p.edge_weighted)

    # All the rain drifts, not only what a climb wrung out: the rest varies smoothly, so
    # drift hardly moves it. `rain_drift_km` is real km, so it is not scaled to the radius.
    if p.rain_drift_km > 0.0:
        fall = 1.0 / (1.0 + p.rain_drift_km / spacing_km)
        precip = drift_rain(precip, nbr, rev, out_w, fall, p.rain_drift_spread)

    # Scale to a realistic annual total. Absolute units are not derivable from this model;
    # what it produces is a spatial pattern, and the pattern is what Stage 4 needs. The
    # anchor is the area-weighted land MEDIAN, not the mean, because the mean here is a
    # statistic of the wet tail rather than of the world -- see `target_median_precip_mm`.
    # `target_mean_precip_mm` overrides that at Earth size.
    if anchor:
        if p.target_mean_precip_mm > 0.0:
            ref = (float(np.average(precip[land_mask], weights=grid.area[land_mask]))
                   if np.any(land_mask) else 0.0)
            target = p.target_mean_precip_mm
        else:
            ref = _area_median(precip, grid.area, land_mask)
            target = p.target_median_precip_mm
        if ref > 0:
            precip *= target / ref
    return precip.astype(np.float32), moisture.astype(np.float32)


# The anchor is a division, and this is the test for whether the divisor still means
# anything: the land median has to be at least this fraction of the land mean. See
# `_annual_anchor_scale`, and read the whole of it before touching the number.
MIN_ANCHOR_RATIO = 0.03


def _annual_anchor_scale(precip, area, land_mask, target_mm, target_mean_mm=0.0):
    """One factor for the whole year, checked before it is used.

    `target_mean_mm` above 0 anchors the land mean there instead of the median at
    `target_mm`, after the same ratio check.

    TWO CHANGES LIVE HERE, and the second is the reason the first is safe.

    **Each season used to normalise its own median to `target_median_precip_mm`, and no
    longer does.** That was wrong on its face -- a dry season SHOULD read a lower median than
    a wet one, and pinning them equal is what the seasonal amplitude means. It was also
    dangerous, because the normalisation is a division by a median that can underflow.
    Measured on the SHIPPED world at n=785 (seed 1, Stage 1 crust), median/mean per season:

        season 0   0.00101      scale 6.7e7      peak 2.5e8 mm/yr
        season 1   0.0380       scale 1.7e6      peak 7.0e6
        season 2   0.00126      scale 4.5e7      peak 1.7e8
        season 3   0.0275       scale 2.2e6      peak 9.8e6

    Two of the four solstice/equinox solves anchor on numerical floor. Because each was then
    scaled to the same median, their MEANS came out at 5.9e5, 1.6e4, 4.7e5 and 2.2e4 -- so
    the annual mean of the four was ~96% seasons 0 and 2, the two degenerate ones, amplified
    thirtyfold against the two sound ones. The year the pipeline runs on was mostly floor
    noise wearing a healthy annual median of exactly 600.0 mm.

    Anchoring once, on the annual field, removes the amplification: the seasons keep their
    relative amplitude and a dry season stays dry. The same n=785 world's four season
    medians afterwards, in mm:

        before (each self-normalised)    600.0    600.0    600.0    600.0
        after  (one annual factor)         6.0    228.1      8.8    178.1

    which is the model saying plainly that on a world this size the continents get almost no
    rain in two seasons of four. That was always true; normalising it away is what hid it.

    **And the surviving division is checked.** `ref / mean` under `MIN_ANCHOR_RATIO` means
    the median land cell holds the numerical floor of the moisture advection rather than a
    place on the rainfall distribution, and the reciprocal is reading noise. Measured on the
    annual field, which is the only anchor left:

        shipped 0.29/0.40   0.2666 (n=64)  0.2365 (n=128)  0.2050 (n=256)  0.1150 (n=785)
        0.40/0.50           --             0.2095          --              --
        0.45/0.55           --             0.00899         --              --
        0.50/0.65           --             0.00515         0.00044         --

    0.03 sits 3.8x under the worst healthy world and 3.3x over the best broken one. That
    margin is NOT generous and it is the honest one -- an earlier attempt claimed a hundred-
    fold separation by leaving n=785 out of the table.

    (The n=785 cell read 0.0946 until `advection_span_km` replaced a sweep count that
    stopped at 0.62 R on a world that size. Only that cell moves: at n=256 and below the old
    400 sweeps already covered the world, so those three were converged all along.)

    THE THRESHOLD IS A TRIPWIRE AND IT CERTIFIES NOTHING. A previous attempt at this guard
    was calibrated on n=64/128/256 and fired on the shipped world at n=785, because the
    healthy ratio falls with world size and a straight-line fit through three sizes missed
    the real value by fifty times.

    That fall used to be explained here as the continents widening in km while the moisture
    model's reach does not. THAT EXPLANATION IS WRONG and was wrong when written: every
    transport length in this module is denominated in world km at the reference radius and
    multiplied by `radius_km / R_WORLD_KM`, so the reach scales with the sphere exactly as
    the continents do -- see `per_step_relax`, and `advection_span_km` for the one loop that
    genuinely did not scale until it was fixed. What actually falls with size is the number
    of e-foldings between a coast and the deepest interior, because a streamline through a
    wider continent wanders further than the straight-line distance grows; the decay length
    keeps up with the radius and the PATH does not. The figures above are unaffected -- only
    the reason for them was. Passing this check does NOT mean the interiors are physical. At
    n=785 the shipped world has 14.4% of land under 1 mm/yr. Median precipitation by
    distance from the coast, mm/yr, before and after the sweep was allowed to finish:

        distance from coast   0-1km   1-2km   2-4km   4-8km   8-16km    16+km
        unconverged           3,872   1,227     908     404     1.26   1.7e-6
        converged             3,145   1,008     762     415      106      139

    MOST OF WHAT LOOKED LIKE A DEAD INTERIOR WAS THE SOLVER. The moisture sweep used to
    stop at 0.62 R on a world this size, so the two interior bands were not dry, they were
    unfinished, and the 1.7e-6 was underflow rather than a rainfall. See
    `advection_span_km`. The share under 1 mm/yr fell 22.8% -> 14.4% with nothing in the
    model changed.

    THAT GAP HAS SINCE BEEN CLOSED, and the table above is the ocean-only model. It stands
    because it is what this guard was calibrated against and because `river_evaporation`
    can be switched off, not because it is current. Both figures are single seasonal solves
    on Stage 1 crust; on the full coupled pipeline at n=785, land under 1 mm/yr runs 13.30%
    without river evaporation and 0.02% with it, and the deep bands go 126.9 -> 423.6 mm
    (8-16 km) and 110.6 -> 887.1 (16+ km).

    The reason a river is the term that works, where nothing in `_advect_step` was: a
    surface-only model has no aloft, so an interior can only be watered by what blew in
    from the sea and by `land_recycling` -- and recycling returns a fraction of what just
    fell, so its per-sweep gain is under one and zero is a fixed point however it is tuned.
    A river carries water routed by the TOPOGRAPHY rather than the wind. That is a source
    the interior did not have to earn, and it is the only one in the model. If this guard
    ever fires on a world that looks reasonable, that is the finding, and the number below
    is not what should move.
    """
    if not np.any(land_mask):
        return 1.0
    ref = _area_median(precip, area, land_mask)
    mean = float(np.average(precip[land_mask], weights=area[land_mask]))
    if mean <= 0.0 or ref <= 0.0:
        return 1.0
    ratio = ref / mean
    if ratio < MIN_ANCHOR_RATIO:
        raise ValueError(
            f"precipitation anchor is degenerate: the land median is {ratio:.2g} of the "
            f"land mean, under the {MIN_ANCHOR_RATIO} limit, so the median cell holds the "
            "numerical floor of the moisture advection rather than a place on the rainfall "
            "distribution. The continents are too wide for a surface-only moisture model to "
            "carry water across. Lower continental_fraction or target_land_fraction, or "
            "break the continents up with a higher crust_frequency.")
    if target_mean_mm > 0.0:
        return target_mean_mm / mean
    return target_mm / ref


def _area_median(values, area, mask):
    """Area-weighted median over `mask`. Cell areas vary, so a plain median is wrong."""
    v = np.asarray(values, dtype=np.float64)
    a = np.asarray(area, dtype=np.float64)
    if mask is not None and np.any(mask):
        v, a = v[mask], a[mask]
    if v.size == 0:
        return 0.0
    order = np.argsort(v)
    cum = np.cumsum(a[order])
    if cum[-1] <= 0:
        return 0.0
    return float(np.interp(0.5 * cum[-1], cum, v[order]))


@njit(cache=True, parallel=True)
def _weighted_ascent(xyz, nbr, rev, out_w, z):
    """Mean elevation gain an incoming air parcel must climb to reach each cell."""
    n = z.shape[0]
    k = nbr.shape[1]
    out = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        total = 0.0
        acc = 0.0
        for s in range(k):
            j = nbr[i, s]
            t = rev[i, s]
            if j < 0 or t < 0:
                continue
            w = out_w[j, t]
            if w <= 0.0:
                continue
            rise = z[i] - z[j]
            if rise > 0.0:
                acc += w * rise
            total += w
        out[i] = acc / total if total > 0.0 else 0.0
    return out


# --------------------------------------------------------------------------------------


class ClimateSetup:
    """What the climate derives from the grid, the coastline and the parameters alone.

    Topography changes every coupling pass; the coastline does not. Everything here used to
    be rebuilt by every seasonal solve: a KD-tree over the coast, the reverse-slot table, the
    meander noise, and the sea-surface and maritime anomalies, which are hundreds of sweeps
    each. A default run does 20 such solves on two coastlines. Build one of these per
    coastline and hand it to `compute_seasons`.

    The anomalies are kept per declination. Winds and equilibrium temperatures are not: they
    are cheap arithmetic once the meander is known, and three float64 per cell per season to
    hold on to.
    """

    def __init__(self, grid, land_mask, params: ClimateParams = None):
        from terrain import plates

        self.grid = grid
        self.land_mask = np.asarray(land_mask, dtype=bool).copy()
        self.params = params or ClimateParams()
        self.spacing_km = mean_spacing_km(grid)
        nbr = np.ascontiguousarray(grid.neighbours)
        self.rev = _reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32))
        self.meander = _meander(grid, self.params)

        dist = np.empty(grid.cell_count, dtype=np.float32)
        # Cap as a FRACTION OF THE RADIUS. 6000 km on Earth is 0.942 R; as a hardcoded km it
        # would exceed the antipodal distance on the small sphere, so nothing would ever be
        # "deep interior" and continentality would lose its ceiling.
        cap = np.float32(0.942 * grid.radius_km)
        plates.boundary_distance(~self.land_mask, grid.xyz, grid.radius_km, dist,
                                 np.empty(grid.cell_count, dtype=np.int32), cap)
        dist[dist > 1e29] = cap
        self.coast_distance_km = dist
        self.land_share = (land_share(grid, self.land_mask, self.params.land_share_km)
                           if self.params.seasonal_land_share != 0.0 else None)
        self._mean_insol = None
        self._anomalies = {}
        self._water = None

    def check(self, grid, land_mask, params):
        if grid is not self.grid or not np.array_equal(land_mask, self.land_mask):
            raise ValueError("this ClimateSetup was built for another coastline")
        if params != self.params:
            raise ValueError("this ClimateSetup was built with other parameters")

    def water_distance_km(self, lake_mask):
        """Distance to the sea or to an inland sea, whichever is nearer.

        A lake of `inland_sea_km2` or more moderates the air around it as the sea does. The
        last answer is kept, since the four seasons of a year ask for the same one.
        """
        from terrain import plates, stage1

        if lake_mask is None:
            return self.coast_distance_km
        lake = np.ascontiguousarray(lake_mask, dtype=bool)
        if self._water is None or not np.array_equal(self._water[0], lake):
            g, n = self.grid, self.grid.cell_count
            labels = np.empty(n, dtype=np.int32)
            count = stage1.label_components(lake, np.ascontiguousarray(g.neighbours), labels,
                                            np.empty(n, dtype=np.int32))
            dist = self.coast_distance_km
            if count:
                km2 = np.bincount(labels[lake], weights=g.area[lake], minlength=count)
                least = self.params.inland_sea_km2 * (g.radius_km / R_WORLD_KM) ** 2
                large = lake & (km2 >= least)[np.maximum(labels, 0)]
                to_lake = np.empty(n, dtype=np.float32)
                plates.boundary_distance(large, g.xyz, g.radius_km, to_lake,
                                         np.empty(n, dtype=np.int32), np.inf)
                dist = np.minimum(dist, to_lake)
            self._water = lake.copy(), dist
        return self._water[1]

    @property
    def mean_insol(self):
        if self._mean_insol is None:
            self._mean_insol = _mean_annual_insolation(self.grid.lat, self.params)
        return self._mean_insol

    def anomalies(self, decl_deg):
        """(sea surface anomaly, the same carried ashore on the wind) for one season."""
        key = float(decl_deg)
        if key not in self._anomalies:
            g, p = self.grid, self.params
            eq = equilibrium_temperature(g, p, decl_deg,
                                         self.mean_insol if decl_deg != 0.0 else None)
            sst = sst_anomaly(g, self.land_mask, eq, p, self.spacing_km, rev=self.rev,
                              meander=self.meander)
            wind = wind_field(g, p, decl_deg=decl_deg, meander=self.meander)
            self._anomalies[key] = sst, maritime_anomaly(
                g, self.land_mask, sst, wind, p, self.spacing_km, rev=self.rev)
        return self._anomalies[key]


def compute_climate(grid, elevation_m, land_mask, params: ClimateParams = None,
                    decl_deg=0.0, anchor=True, discharge=None,
                    setup: ClimateSetup = None, lake_mask=None,
                    lake_vapour=None) -> Climate:
    """One solve at one declination. Large lakes in `lake_mask` temper the air around them;
    `lake_vapour` is what `precipitation` lets them give off."""
    p = params or ClimateParams()
    if setup is None:
        setup = ClimateSetup(grid, land_mask, p)
    else:
        setup.check(grid, land_mask, p)

    # Continentality is a world-scale length -- how far inland the sea stops moderating --
    # so it is a fraction of the radius, not an absolute distance. See
    # PlateParams.for_radius for the same argument at length.
    p = dataclasses.replace(p, continentality_scale_km=(
        p.continentality_scale_km * float(grid.radius_km) / R_WORLD_KM))

    # Order matters and has changed twice. Wind before temperature, because the sea surface
    # anomaly has to be blown ashore before it can be added. Then temperature before the
    # MONSOON wind, because that one blows toward warm land -- so the plain three-cell wind
    # carries the ocean heat, and the thermally corrected wind carries the rain.
    anom, maritime = setup.anomalies(decl_deg)
    t, seasonality = temperature(grid, elevation_m, setup.water_distance_km(lake_mask), p,
                                 maritime_anom=maritime, decl_deg=decl_deg,
                                 mean_insol=setup.mean_insol if decl_deg != 0.0 else None,
                                 land_mask=land_mask, land_share=setup.land_share)
    wind = monsoon_wind(grid, land_mask, sea_level_temperature(t, elevation_m, p), p,
                        decl_deg=decl_deg, meander=setup.meander)
    precip, moisture = precipitation(grid, elevation_m, land_mask, t, wind, p,
                                     setup.spacing_km, decl_deg=decl_deg, anchor=anchor,
                                     discharge=discharge, rev=setup.rev,
                                     meander=setup.meander, lake_vapour=lake_vapour)

    return Climate(temperature_c=t, seasonality_c=seasonality,
                   wind=wind.astype(np.float32), precipitation_mm=precip,
                   moisture=moisture, coast_distance_km=setup.coast_distance_km,
                   sst_anomaly_c=anom)


def _lake_vapour(grid, land_mask, lake_mask, seasons, p: ClimateParams):
    """(N,) potential evaporation of the lakes in the solver's units, from a year's solves
    that had none of it."""
    from terrain import hydrology

    precip = np.mean([s.precipitation_mm for s in seasons], axis=0)
    mm_per_unit = _annual_anchor_scale(precip, grid.area, land_mask, p.target_median_precip_mm,
                                       p.target_mean_precip_mm)
    pet = hydrology.potential_evapotranspiration(
        np.mean([s.temperature_c for s in seasons], axis=0), hydrology.HydrologyParams())
    return np.where(lake_mask, p.river_evaporation * pet / mm_per_unit, 0.0)


def compute_seasons(grid, elevation_m, land_mask, params: ClimateParams = None,
                    discharge=None, setup: ClimateSetup = None, lake_mask=None) -> Climate:
    """Four solves through the year, returned as one Climate with seasonal stacks.

    `temperature_c` and `precipitation_mm` stay the ANNUAL mean and total, so `coupled.run`,
    `discharge_weight`, `biomes.classify`, hydrology and the export all see exactly what
    they saw before. Erosion has to be driven by a year's water; seasonality is an output.

    Four samples rather than two because four evenly spaced points determine a two-harmonic
    year exactly -- mean, annual and semiannual -- which is what makes the twelve monthly
    values Koppen needs an interpolation rather than an assumption. Measured: the mean of
    the four reproduces the tuned annual temperature profile to 0.03 C.

    LAKES are solved for twice. An ocean cell here gives off as much as the air will take,
    thousands of mm a year, which is how the model moves rain at all. A lake given the same
    rained 1.2 to 7.7 times its own possible evaporation back on itself, and so no dry basin
    ever stayed closed. The first solve, without lake vapour, says how many millimetres one
    unit of moisture is worth; the second lets each lake give off its potential evaporation
    and no more.
    """
    p = params or ClimateParams()
    decls = [declination_deg(f * p.days_per_year, p) for f in SEASON_PHASE]
    if setup is None:
        setup = ClimateSetup(grid, land_mask, p)
    # anchor=False: the seasons come back in the solver's own units and keep their relative
    # amplitude. One factor is fitted below, on the year. See `_annual_anchor_scale`.
    # One discharge field for all four, not one per season. The river is the year's water:
    # it is routed from the annual precipitation the previous pass produced, and a season
    # does not get its own drainage network.
    def solve(vapour):
        return [compute_climate(grid, elevation_m, land_mask, p, decl_deg=d, anchor=False,
                                discharge=discharge, setup=setup, lake_mask=lake_mask,
                                lake_vapour=vapour) for d in decls]
    seasons = solve(None)
    if lake_mask is not None and np.any(lake_mask) and p.river_evaporation > 0.0:
        seasons = solve(_lake_vapour(grid, land_mask, lake_mask, seasons, p))

    t = np.mean([s.temperature_c for s in seasons], axis=0).astype(np.float32)
    precip = np.mean([s.precipitation_mm for s in seasons], axis=0)
    stack_p = np.stack([s.precipitation_mm for s in seasons]).astype(np.float64)

    # THE anchor, and now the only one: the four solves above are unnormalised, so this
    # single factor is what puts the year in millimetres. Carrying it into the season stack
    # unchanged is what preserves the seasonal SHAPE, which is what Koppen reads -- and now
    # the seasonal AMPLITUDE too, which self-normalising seasons destroyed.
    scale = _annual_anchor_scale(precip, grid.area, land_mask, p.target_median_precip_mm,
                                 p.target_mean_precip_mm)
    precip = precip * scale
    stack_p = stack_p * scale
    precip = precip.astype(np.float32)
    stack_p = stack_p.astype(np.float32)
    stack_t = np.stack([s.temperature_c for s in seasons])
    # The seasonal swing is now measured rather than modelled from coast distance alone.
    seasonality = ((stack_t.max(axis=0) - stack_t.min(axis=0)) * 0.5).astype(np.float32)

    # EVERY aggregate field is a mean over the seasons, wind and moisture included. Taking
    # them from the first season instead was wrong in a way that is easy to miss and hard to
    # see: the returned object then carried one season's wind beside a year's rainfall, and
    # anything asking which side of a ridge is upwind -- the rain shadow metric, for one --
    # was answering with a wind that only blew for a quarter of the year.
    wind = np.mean([s.wind for s in seasons], axis=0).astype(np.float32)
    moisture = np.mean([s.moisture for s in seasons], axis=0).astype(np.float32)
    anom = np.mean([s.sst_anomaly_c for s in seasons], axis=0).astype(np.float32)

    return dataclasses.replace(
        seasons[0], temperature_c=t, precipitation_mm=precip, seasonality_c=seasonality,
        wind=wind, moisture=moisture, sst_anomaly_c=anom,
        temperature_season=stack_t, precipitation_season=stack_p,
        declination_deg=np.array(decls, dtype=np.float32))
