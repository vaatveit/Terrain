# Earth radius: what happens if the sphere is full size

**Status: an experiment, not a change.** No generator code or parameter was altered. Four
n=785 worlds were run on 2026-12-13 from the code at commit `b443bb6`, all with seed 42.

**Question:** the world fixes its cell size at 100 m, which gives a radius of 64.9 km at
n=785. What if the radius is Earth's instead? What has to be retuned, and what happens to
relief and rivers?

**Short answer:**

- Cells become **9.81 km** apart, and about 20 parameters need new values.
- Retuned, the world has **more** relief, not less: peaks near 10 km against 2.3 km. It is
  also much flatter to stand on, because that height is spread over cells 98 times wider.
- Rivers break without retuning and recover with it, but none is wider than a single cell.
- **Recommendation: don't move the main world to Earth radius at n=785.** It suits a
  whole-planet map of climate zones, continents and major basins, and would be better as a
  separate preset. See [Recommendation](#recommendation).

[terrain-algorithms.md](terrain-algorithms.md) ("Cell size: why the sphere shrank to 64.9 km")
records why the repo left Earth radius in commit `b51bf30`. This document measures the way
back with today's code, and the result supports that decision.

---

## Cell size

Mean neighbour spacing is `radius × 1.209055 / n` (`grid.MEAN_SPACING_N`).

| | today | Earth radius |
|---|---|---|
| radius | 64.927 km | 6,371 km |
| cells at n=785 | 6,162,252 | 6,162,252 |
| mean spacing | 100 m | 9.81 km |
| mean cell area | 0.0086 km² | 82.8 km² |

Lengths grow by 98.125 and areas by 9,629. Real channels start at 0.01–1 km² of drainage, so
at 82.8 km² every cell is already past that point and no hillslope is resolved.

Keeping finer cells at Earth radius means adding more of them. Run times here are estimates
that assume cost grows in step with cell count, from about 30 minutes at n=785.

| cell size | n | cells | against n=785 | estimated run |
|---|---|---|---|---|
| 9.81 km | 785 | 6.16 million | 1× | 30 minutes |
| 1 km | ~7,700 | ~593 million | 96× | ~2 days, and far more memory |
| 100 m | ~77,000 | ~59 billion | 9,600× | not practical |

The message of commit `b51bf30` gives the last row as ~5.9e13 cells, which is 1,000 times too
high: 510.1×10⁶ km² ÷ 0.0086 km² is 5.9×10¹⁰. `terrain-algorithms.md` repeated that figure
until it was corrected alongside this document.

## Parameters that need retuning

World-scale parameters (`orogen_decay_km`, `arc_*`, `rift_shoulder_km`,
`continentality_scale_km` and the rest) already follow the radius and need nothing. These
twenty do not. Unless marked, the Earth value is the one the repo used before `b51bf30`.

| parameter | file | today | Earth radius |
|---|---|---|---|
| `t_continental_km` | stage1 | 12 | 35 |
| `t_oceanic_km` | stage1 | 2.4 | 7 |
| `relief_km` | stage1 | 1 | 3 |
| `min_island_area_km2` | stage1 | 0.104 | 1,000 |
| `convergent_thickening_km` | plates | 5 | 15 |
| `divergent_thinning_km` | plates | 2.7 | 8 |
| `u_max_m_per_myr` | plates | 100 | 1,200 |
| `craton_floor_m_per_myr` | plates | 2 | 20 |
| `K` (stream power) | stage2 | 1.2e-6 | 3.7e-6 |
| `D` | stage2 | 0.02 | 0.05 |
| `max_subsidence_m` | stage2 | 500 | 1,500 (a) |
| `river_full_area_km2` | climate | 40,000 | 3.85e8 (b) |
| `K` (abrasion) | glacial | 3e-3 | 2e-2 |
| `min_flux_km3_per_yr` | glacial | 1.04e-6 | 1e-2 |
| `slope_baseline_km` | glacial | 1.22 | 120 |
| `max_incision_per_step_m` | glacial | 8 | 25 |
| `endorheic_margin_m` | hydrology | 2 | 5 |
| `channel_threshold_km3_per_yr` | hydrology | 5.2e-5 | 0.5 |
| `min_lake_area_km2` | hydrology | 0.0415 | 400 |
| `max_amplitude_m` | amplify | 3 | 260 (c) |

- (a) A guess. The parameter did not exist before `b51bf30`.
- (b) Derived here as 40,000 × 98.125², to keep it the same share of the sphere.
- (c) Not tested. The experiment did not run amplification.

These were tested together, not one at a time, so the table says the set works, not that
each value is right.

Two traps:

- **Set the radius, not the cell size.** Use `build_goldberg(radius_km=R_EARTH_KM)`. Raising
  `TARGET_CELL_KM` also grows `R_WORLD_KM`, the reference that world-scale parameters are
  scaled against, so their rescaling cancels out.
- **`K` depends on `n` again.** With the radius fixed, a higher `n` means finer cells. The
  old notes in `stage2.py` record 5.8 km peaks at n=128 and 17.6 km at n=785 for the same `K`.

## The experiment

Four worlds, all n=785, seed 42, three climate–erosion passes of 200 steps, then glaciation,
reflood, a final climate solve and hydrology:

| world | radius | parameters |
|---|---|---|
| **Today** | 64.9 km | shipped defaults |
| **Untouched** | 6,371 km | shipped defaults |
| **Today's crust** | 6,371 km | retuned, except the five crust values |
| **Fully retuned** | 6,371 km | all retuned, with the rainfall check waived for one pass |

The five crust values are `t_continental_km`, `t_oceanic_km`, `relief_km`,
`convergent_thickening_km` and `divergent_thinning_km`.

**The rainfall check.** The first fully retuned run failed. `climate.MIN_ANCHOR_RATIO` needs
the median land cell to get at least 3% of mean land rainfall, and the first climate solve
gave 1.5%. The cause is the thicker crust, not the river setting:

| stage, at Earth radius | today's crust | retuned crust |
|---|---|---|
| first climate solve, before erosion | 13% | **1.5%, fails** |
| after 60 erosion steps, `river_full_area_km2` = 40,000 | 49% | 43% |
| after 60 erosion steps, `river_full_area_km2` = 3.85e8 | 30% | 25% |

Retuned crust starts with land averaging 572 m instead of 195 m. The likely reason is that
this high start wrings the rain out near the coasts until erosion lowers it; that was not
tested separately. The run reported here waived the check for the first solve only, and every
later solve passed it. A real switch would need a proper fix.

## Relief

| | Today | Untouched | Today's crust | Fully retuned |
|---|---|---|---|---|
| highest peak | 2,264 m | 2,183 m | 9,926 m | 10,306 m |
| mean land height | 37 m | 30 m | 191 m | 198 m |
| median land height | 19 m | 17 m | 48 m | 48 m |
| land height, standard deviation | 144 m | 128 m | 652 m | 671 m |
| land below 100 m | 93% | 94% | 77% | 77% |
| median slope | 0.73° | 0.02° | 0.06° | 0.06° |
| peak ÷ radius | 3.5% | 0.034% | 0.16% | 0.16% |
| mean ocean depth | 1,068 m | 1,076 m | 1,077 m | 3,123 m |

- **Changing only the radius barely changes heights.** It spreads the same relief over a
  sphere 98 times wider, so slopes nearly vanish.
- **Retuned mountains are somewhat too tall**, against 8.8 km for Everest.
- **Retuned lowlands are far too low.** Mean land height is 198 m against roughly 800 m on
  Earth. Raising `K` would probably lower peaks and lowlands together, so `K` alone cannot
  fix both; `K` and `u_max_m_per_myr` need fresh tuning.
- **The spread of land heights gets close to Earth's**, 671 m against about 800 m. This is
  the best argument for a full-size sphere: the README blames the small world's lack of
  vertical range for its weak temperature variation. Whether climate actually improves was
  not measured.
- **The five crust values mostly set ocean depth.** They hardly move the land, but oceans
  stay near 1 km deep without them.

## Rivers and lakes

| | Today | Untouched | Today's crust | Fully retuned |
|---|---|---|---|---|
| land cells with a river | 17% | **97%** | 18% | 17% |
| median river width | 1.0 m | 14 m | 123 m | 123 m |
| widest river | 128 m | 9.4 km | 8.0 km | 8.0 km |
| widest river, in cells | 1.28 | 0.96 | 0.82 | 0.81 |
| largest discharge, km³/yr | 2.0 | 10,924 | 7,938 | 7,844 |
| largest basin | 887 km² | 14.4M km² | 8.2M km² | 8.2M km² |
| lakes | 56 | 41 | 20 | 19 |
| lake share of land | 2.2% | 2.2% | 0.4% | 0.4% |

- **Untouched, the river map is useless.** The channel threshold is so low for 82.8 km² cells
  that nearly every land cell counts as a river.
- **Retuned, the share returns to normal.** The largest river carries about 7,800 km³ a year,
  somewhat more than the Amazon's roughly 6,600.
- **No river fills a cell.** Rivers would be lines on a map, not areas of water.

## Detail lost

Real terrain is the nine-tile SRTM sample in the README.

| | Today | Untouched | Today's crust | Fully retuned | real terrain |
|---|---|---|---|---|---|
| land cells that are local maxima | 0.18% | 3.69% | 4.04% | 4.04% | 0.287% |
| median drainage area, cells | 6 | 1 | 1 | 1 | 3 |
| θ per basin | 0.291 | 0.486 | 0.491 | 0.470 | 0.290 |

Retuning fixes none of these, because the cause is the cell size. They match what the repo
recorded at 9.77 km cells before `b51bf30` (4.40% local maxima, median drainage 1.0 cells).

## Recommendation

**Stay at 100 m cells for any world meant to be explored up close.** Earth radius at n=785
gives up valleys, hillsides and rivers as places, needs about 20 parameters retuned and a fix
to the rainfall check, and still has lowlands far below Earth's.

**Use Earth radius only for whole-planet maps**, where 10 km cells are enough. Make it a
separate preset so the current world is untouched. Before relying on it:

1. Fix the first-pass rainfall check, rather than waiving it.
2. Retune `K` and `u_max_m_per_myr` for lower peaks and higher lowlands.
3. Check `max_subsidence_m` and `max_amplitude_m`, which are a guess and untested.
4. Run more seeds.

**If the world only feels too small, try a middle size.** At n=785, 1 km cells give a radius
of about 650 km, ten times today's. A cell would be 0.86 km², near the top of the 0.01–1 km²
channel-head range, so expect most hillslope detail to go there too. This is untested.

## Limits of this evidence

- **One seed**, with the default `earth` preset. How much these numbers vary between seeds at
  Earth radius is unknown.
- **Not fully settled.** The retuned worlds still moved by about 32 m on average in the last
  pass, so heights are approximate.
- **Small grids mislead here.** At n=96, changing only the radius appeared to raise peaks from
  354 m to 1,196 m. At n=785 they fell slightly. Judge at n=785.
- **Earth and Amazon figures** are round reference values, not measured for this document.
- **To repeat it,** run [spikes/earth_radius.py](spikes/earth_radius.py): about half an hour per
  world, or `--rain-check` for the rainfall table. It is a tidied copy of the script that made
  these numbers, and gives identical results to the original at n=96.
