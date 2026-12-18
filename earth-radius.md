# Earth radius: what happens if the sphere is full size

**Status: Earth size is now the default.** This document began as an experiment that changed
no setting. On 2026-12-15 the owner decided to move Terrain to Earth size, under the design in
[docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md](docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md).
The sections from [Rain at Earth size](#rain-at-earth-size) on record how the Earth-size
settings in `terrain/scale.py` were chosen and checked. The [Recommendation](#recommendation)
is current.

**The early sections are kept as measured.** Four n=785 worlds were run on 2026-12-13 from the
code at commit `b443bb6`, all with seed 42. The generator has changed since: uplift, climate,
ice, lakes and sediment, and `river_full_area_km2` no longer exists. The scripts still run, but
will not reproduce those numbers; for that, use commit `1056f0c`. The exception is
[Rerun on the present generator](#rerun-on-the-present-generator), made on 2026-12-15.

**Question:** the world then fixed its cell size at 100 m, which gives a radius of 64.9 km at
n=785. What if the radius is Earth's instead? What has to be retuned, and what happens to
relief and rivers?

**Short answer, from that first experiment:**

- Cells become **9.81 km** apart, and about 20 parameters need new values.
- Retuned, the world has **more** relief, not less: peaks near 10 km against 2.3 km. It is
  also much flatter to stand on, because that height is spread over cells 98 times wider.
- Rivers break without retuning and recover with it, but none is wider than a single cell.
- What lies **inside** a 10 km cell (valley floor, slope, high ground, climate zones) is best
  found by simulating the land again at 1 km. A pilot worked. Raising the slope exponent of
  erosion from 1 to 2 at both scales lifted mean land height at 10 km from 57 m to 412 m and gave
  plains real relief. Rain that jumps between neighbouring cells is the main problem left. See
  [Inside a 10 km cell](#inside-a-10-km-cell).
- The experiment advised against moving the main world to Earth radius. That advice is out of
  date: the rain, the land shares and the temperatures have since been rebuilt for Earth size,
  and it is the default. **The current recommendation is to use Earth size for the main world
  at n=785**, knowing what it still misses. See [Recommendation](#recommendation).

[terrain-algorithms.md](terrain-algorithms.md) ("Cell size: why the sphere shrank to 64.9 km")
records why the repo left Earth radius in commit `b51bf30`. This document measures the way
back. At first the result supported leaving; the work recorded from
[Rain at Earth size](#rain-at-earth-size) on is what changed that.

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
  fix both. At 1 km, a slope exponent of 2 did raise lowlands without raising peaks much; see
  [Why the plains were flat](#why-the-plains-were-flat). At 10 km, on the present generator, it
  raised mean land height from 57 m to 412 m; see
  [Rerun on the present generator](#rerun-on-the-present-generator).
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

## Inside a 10 km cell

**Question:** can each cell carry shares instead of one value, such as 40% valley floor, 35%
sloped, 25% high ground, or 70% savanna and 30% steppe?

**Answer:** yes, in two ways. The simulation never makes the valleys inside an 82.8 km² cell,
so the shares have to come from somewhere else:

- **Estimate them** from what the cell and its neighbours know. The climate method works in
  testing. The landform method works only at the cell size it was fitted for, so 10 km cells
  need a fit to real elevation data.
- **Simulate the land again at 1 km** and count. This is the better route, and
  [a pilot](#a-pilot-at-1-km) shows it is practical.

Nothing here is built into the generator. The next four sections are about estimating.

### How it was tested

Today's world has 100 m cells. Grouping them into blocks gives blocks whose true contents are
known. Each method saw only block averages and the six neighbouring blocks, and was scored on
how much of the block's area it put in the right class. Except in the table that applies one block
size to another, anything fitted was fitted on one half of the world and scored on the other.

The cutoffs were picked for this trial and are easy to change:

- **Sloped:** 2° or steeper.
- **Valley floor:** under 2°, and less than 5 m above the channel it drains to. This also
  counts flat coastal plain.
- **High ground:** everything else.

### Landforms

The method measures how much average height varies between a cell and its neighbours, then
looks up typical shares for that much variation. Lower is better:

| area put in the wrong landform | 1 km blocks | 3 km blocks |
|---|---|---|
| guess the world average everywhere | 50% | 43% |
| look up from neighbours' heights | 26% | 32% |
| look up from the true height spread inside | 23% | 21% |

**The table does not carry over to another cell size.** Area put in the wrong
landform when a table fitted on all the 1 km blocks is applied to larger ones:

| block size | 1 km table | guess the average |
|---|---|---|
| 2 km | 30% | 45% |
| 3 km | 38% | 42% |
| 4.9 km | **45%** | 39% |

By 4.9 km it is worse than guessing, so it cannot be stretched to 10 km. Nor can a 10 km table
be fitted on today's world, which has only about 170 blocks of that size that are mostly land,
on a sphere with far less relief.

A 10 km table should come from real elevation data. The nine SRTM tiles in the README would be
a start: each 63 km window holds about 48 cells. They were chosen as rough ground, so flatter
tiles are needed too. The cutoffs need setting again at the same time.

### Climate zones

The method takes the cell's average climate, spreads height and rainfall around it, and runs
the existing Köppen rules on each combination. Temperature falls 6.5 °C per km of height, as in
`climate.py`. Both spreads come from the neighbours: inside a block, height varied about 0.59
times as much as between neighbours at 1 km (0.76 at 3 km), and the logarithm of rainfall 0.68
times as much (0.90 at 3 km).

Scored on blocks that really hold two or more zones of at least 5% each:

| area put in the right zone | 1 km blocks | 3 km blocks |
|---|---|---|
| one zone per cell, as now | 65% | 59% |
| spread height only | 66% | 61% |
| spread rainfall only | 79% | 76% |
| **spread both** | **80%** | **78%** |

- **Rainfall matters far more than height on today's world.** The obvious method, height
  bands with a temperature correction, gains almost nothing alone.
- **It rarely invents a mix.** It reported one in 7% of the 1 km blocks that have none, and
  10% at 3 km.
- **Height does not predict rainfall inside a block** (correlation −0.04 at 1 km and 0.06
  at 3 km, over blocks with at least 20 m of height spread), so the two are spread independently.

### On the Earth-size world

Running the climate method on the fully retuned world gives a plausible-looking answer that
should not be trusted yet:

| land cells with two or more zones | 1 km factors | 3 km factors |
|---|---|---|
| spread height only | 2.5% | not run |
| spread both | 28% | 34% |

- **Rainfall is too rough from cell to cell.** Its typical spread between neighbours is 0.63
  in log units, or nearly a factor of two, against 0.04 on today's world. Even with one zone per
  cell, 38% of land cells touch a different zone, against 13% today. The likely cause is that
  each cell's height steps are much larger, so rain reacts to every one; that was not tested.
  The method copies this roughness into the cell, so 28–34% is probably too high.
- **Height is probably too smooth.** Only 4–5% of land has an estimated height spread of 200 m
  or more inside a cell. Lowlands are too low here and valleys are missing, so the true effect of
  height should be larger. Setting the spread inside a cell to three times the spread between
  neighbours, instead of 0.76 times, raises the mixed share from 34% to 39%.

### A pilot at 1 km

[spikes/region_1km.py](spikes/region_1km.py) cuts one landmass out of the fully retuned world,
erodes it again on 1 km hexagons, and counts what falls in each 10 km cell. A whole landmass,
so the sea is the only edge and no river is cut. Uplift, starting crust and climate are
interpolated from the 10 km world, with temperature moved to each small cell's own height.

Down to [Rerun on the present generator](#rerun-on-the-present-generator), the pilot started
from the first saved 10 km world, made before `7a02fb0`. It used landmass 76: 180,000 km²,
tropical, 75% of it below 100 m, with one range above 4 km.

**The method holds up.** Run at 10 km cells, the cut-out region matches the saved world's
heights with a correlation of 0.97.

**It is fast enough.** Landmass 76 has 207,000 cells at 1 km and eroded in about 80 seconds.
Landmass 6, with 692,000, took under five minutes. At that rate all of Earth's land, about
178 million cells, is about 20 hours of erosion, plus climate. Other work was running at the
time. The largest landmass is 76 million km², and whether it fits in memory was not tried.

#### Why the plains were flat

The first pilot used the 10 km world's erosion rule, and 62% of its cells were at least 95% one
landform, nearly all flat plain. The cause is the slope exponent `n`. At 1, a river's slope is
proportional to uplift. 75% of land rises at the 20 m/Myr minimum and mountains at up to 1,200,
so plains get 1/60 of the mountains' slope. At `n` = 2 they get about 1/8. A
[study of 59 regions](https://ui.adsabs.harvard.edu/abs/2016Geomo.268..184H) (Harel, Mudd and
Attal, 2016) found real exponents generally above 1.

Landmass 76 at 1 km, by position, with mountains kept at their 10 km height:

| | `n` = 1, `K` = 5.5e-6 | `n` = 2, `K` = 3.2e-8 |
|---|---|---|
| median height of plains cells | 12 m | 85 m |
| height spread inside a plains cell | 2.1 m | 14 m |
| plains: valley floor / high ground | 98% / 2% | 70% / 30% |
| all cells at least 95% one landform | 62% | 10% |
| mean of cells above 1,000 m (2,323 m at 10 km) | 2,312 m | 2,297 m |
| peak (4,251 m at 10 km) | 5,352 m | 5,006 m |

"Plains" are cells within 25% of the minimum uplift, and spread is a standard deviation.

- **The plains' "high ground" is gentle.** It is land at least 30 m above its river, typically
  sloping 0.9°. So the 30% depends on that cutoff, and "low divides" describes it better.
- **Uneven rain flattens plains too.** At 2 km cells and `n` = 2, evening out the rain raised
  the plains from 71 m to 245 m on landmass 76, and from 94 m to 234 m on landmass 6, while
  peaks fell by about a third. The wettest 1% of land on the 10 km world gets at least 88 m of
  rain a year, and landmass 76 is far wetter than most.
- **Sediment deposition is not the answer.** With a version that conserves sediment, `G` = 0.2
  and 0.5 (at `n` = 1) raised the mountains, but left the plains no higher and the landform
  shares almost unchanged. The first pilot's heights overflowed with `G` on because the code
  spread a whole basin's sediment over one cell and never subtracted what had settled. Commit
  `b092511` replaced that code; the pilot keeps `G` = 0.

**Erosion strength needs retuning for the cell size, and for `n`.** No one value suits every
landmass. Mean height at 1 km of the cells above 1,000 m in the 10 km world:

| `K`, `n` = 2 | landmass 76 | landmass 6 |
|---|---|---|
| 10 km world | 2,323 m | 1,245 m |
| 2.5e-8 | 2,606 m | 2,027 m |
| **3.2e-8** | **2,297 m** | 1,779 m |
| 4e-8 | 2,033 m | 1,587 m |

Landmass 6 rises more slowly, and `n` = 2 lifts all such ground, not only plains. At `n` = 1 and
5.5e-6 it gave 1,302 m.

#### What the 10 km cells hold

With `n` = 2 and `K` = 3.2e-8, on landmass 76:

| | valley floor | sloped | high ground |
|---|---|---|---|
| all land, by slope | 52% | 22% | 26% |
| all land, by position | 56% | 13% | 31% |
| cells above 1,000 m, by slope | 1% | 99% | 0% |
| cells above 1,000 m, by position | 14% | 60% | 27% |

- **By slope** uses the 2° cutoff above, with valley floor reaching 30 m above the channel
  instead of 5 m. It calls nearly all mountain land sloped, which says little.
- **By position** counts the lowest 15% of a cell's local relief as valley floor unless it is
  steeper than 10°, and the top 40% as high ground. The mix in mountains is more useful, but
  partly follows from those two numbers.
- **Climate:** 18% of cells hold two or more zones, rising to 49% where height inside the cell
  spreads by 200 m or more.

#### What was not good enough on the first world

- **Some shapes look artificial.** The range ends at a straight edge because uplift does, one
  side is a comb of parallel valleys, and the landform shares show stripes across the plains.
- **Plains may still be too low.** Nothing here was compared with real land.
- **Rain still comes from 10 km cells,** so some of the climate mixing follows their jumps.
- **Whether 1 km is fine enough is open.** Grouping today's 100 m world to 1 km averages first
  kept about 85% of landform area and 94% of climate area right per 10 km cell, but missed a
  third of the land over 2°. A 500 m run of landmass 76, at `n` = 1, differed from the 1 km run
  by about 10% in both, but it had not settled (66 m/Myr) and stood too high (571 m), so that is
  not a clean comparison.

### Rerun on the present generator

On 2026-12-15 the 10 km world was made again from main at `98bc7d6`, which includes the terrain
review (`ba81c5f`), with the same seed and settings. It took 23 minutes, and a second one at
`n` = 2 took 24. That one used `K` = 1.14e-8, which keeps ground rising at `u_max` at the slope
`K` = 3.7e-6 gives it at `n` = 1.

| 10 km world, all land | first world | present, `n` = 1 | present, `n` = 2 |
|---|---|---|---|
| mean height | 198 m | 57 m | 412 m |
| median height | 48 m | 43 m | 300 m |
| land below 100 m | 77% | 84% | 16% |
| top 1% of land above | 3,658 m | 1,014 m | 2,575 m |
| peak | 10,306 m | 8,244 m | 9,043 m |
| mean rain | 4,373 mm | 1,671 mm | 2,152 mm |
| wettest 1% of land gets at least | 80,134 mm | 21,034 mm | 20,194 mm |
| land neighbours whose rain differs 2× or more | 39% | 42% | 55% |
| mean change in the last pass | about 32 m | 22 m | 94 m |

- **Rain extremes are a quarter of what they were, but neighbours still differ as much.** That
  is now the largest problem for climate shares. At `n` = 2 it is worse, with more relief for
  the rain to react to.
- **Mountains are lower.** Land rising faster than 100 m/Myr fell from 15% to 9%, probably because
  uplift now follows how fast the plates close.
- **More land has sunk.** 6.3% of the land the crust started with stands more than 100 m
  below sea level, against 0.8%. These are the new troughs beside mountain belts
  (`plates.foreland_share`). The Earth-size settings switch deposition off, so nothing fills
  them and they sink toward the 1,500 m limit: the median one is at −1,284 m. Deposition might
  fill them, but that was not tried.
- **The `n` = 2 world had not settled.** It still moved 94 m on average in its last pass.
- **Landmasses were renumbered.** The pilot used landmass 85 (318,000 km², polar, low ranges)
  and landmass 83 (1.2 million km², cold and dry).

At 1 km, with each pilot run at the same exponent as its 10 km world, and `K` = 5.5e-6 at
`n` = 1 or 3.2e-8 at `n` = 2:

| | 85, `n` = 1 | 85, `n` = 2 | 83, `n` = 1 | 83, `n` = 2 |
|---|---|---|---|---|
| mean height, 10 km world | 118 m | 504 m | −1 m | 344 m |
| mean height at 1 km | 160 m | 550 m | 75 m | 441 m |
| correlation with the 10 km cells | 0.76 | 0.75 | 0.94 | 0.91 |
| median slope | 0.7° | 3.6° | 0.4° | 2.5° |
| plains: median height | 57 m | 405 m | 62 m | 340 m |
| plains: height spread inside a cell | 10 m | 71 m | 9.4 m | 63 m |
| cells at least 95% one landform | 24% | 0% | 43% | 5% |
| valley floor / sloped / high ground | 61 / 15 / 23% | 20 / 49 / 31% | 78 / 4 / 18% | 28 / 37 / 34% |

Landforms are by position.

- **The two scales have to share the exponent.** Run at `n` = 2 on the `n` = 1 world,
  landmass 85 stood 4.7 times as high as its 10 km world, and correlated with it only 0.51.
- **At `n` = 1 the plains are no longer flat on this world.** The share of cells that are
  nearly all one landform fell from 62% on the first world to 24% and 43%. Most of the old
  flatness came from rain: landmass 76 eroded as if it got 13.6 times the average, and 85 and
  83 erode at 0.4 and 0.5.
- **At `n` = 2 the land is hilly everywhere,** with almost no cell all one landform. Whether
  that is nearer Earth than `n` = 1 needs real elevation data to decide.
- **The shapes look natural.** Landmass 85 shows branching valleys, with neither a straight
  range edge nor a comb of parallel valleys. Whether that comes from the newer uplift or the
  exponent was not separated.
- **Climate shares need care here.** Landmass 85 is 91% ice cap by the Köppen rules, and ice is
  not run, so its 10% of mixed cells says little. On landmass 83, 43% of cells hold two or more
  zones.

### Rain at Earth size

On 2026-12-15 rain gained drift downwind (`rain_drift_km`) and a mean anchor
(`target_mean_precip_mm`), both off on the small planet. Measured with
[spikes/earth_rain.py](spikes/earth_rain.py) on the saved `n` = 2 world above, solving only the
climate on its heights. "Earth, drift 20" is the design's first value: lift loss 4e-4 per metre,
drift 20 km, land mean 800 mm. The spread and 10 km rows change one thing from it. The first-solve
ratio is on raw crust, before any erosion.

| | now | Earth, drift 20 | spread 0.25 | spread 0.5 | drift 10 km | **drift 30 km (chosen)** |
|---|--:|--:|--:|--:|--:|--:|
| neighbours whose rain differs 2× or more (≤ 5%) | 55.4% | 5.6% | 5.7% | 5.8% | 13.7% | **3.6%** |
| mean land rain, mm | 2,135 | 800 | 800 | 800 | 800 | **800** |
| wettest 1% of land gets at least, mm (≤ 7,000) | 19,732 | 7,262 | 7,131 | 6,960 | 7,831 | **6,924** |
| total river flow, km³/yr (30,000–60,000) | 243,838 | 54,453 | 54,046 | 53,622 | 56,055 | **53,618** |
| largest river, km³/yr | 17,642 | 2,584 | 2,665 | 2,755 | 2,809 | **2,447** |
| Köppen B (20–40%) | 28.1% | 37.1% | 36.8% | 36.4% | 38.8% | **36.2%** |
| land median / mean (≥ 0.03) | 0.281 | 0.511 | 0.519 | 0.525 | 0.487 | **0.525** |
| the same, first solve on raw crust (≥ 0.03) | 0.068 | 0.218 | 0.223 | 0.229 | 0.216 | **0.220** |

- **Drift 30 km passes every check** and is the Earth setting. Sideways spread barely moved the
  neighbours, so it stays 0.
- **The largest river is small:** 2,447 km³/yr against Earth's Amazon at about 6,600. Erosion did
  not react to the new rain here, so heights and rivers will move.
- **Dry climate is high but in range,** 36% against Earth's 30%.

### Cutoffs that belong to the small planet

On 2026-12-15 every fixed cutoff on slope, area, distance, uplift or river width in
`minerals.py`, `hydrology.py`, `flow.py`, `lithology.py`, `soil.py`, `biomes.py` and `metrics.py`
was checked against an Earth-size world: cells 98 times wider, uplift up to 12 times faster
(`u_max_m_per_myr` 100 to 1,200, craton floor 2 to 20). Values marked "Task 1" were already in
`scale.earth()`. Nothing was measured on a world; "what it does" is read from the code.

| cutoff | small value | what it does at Earth size | verdict |
|---|--:|---|---|
| `minerals` `coal_max_uplift` | 10 m/Myr | Below the craton floor of 20, so every rising cell fails and coal in rifts and on drowned plains survives only where ground sinks | **rescaled** to 100: 5 × the craton floor, as on the small planet |
| `minerals` `old_belt_max_uplift` | 30 m/Myr | 0.025 of a 1,200 ceiling instead of 0.3, so old belts' ore would vanish from all but the quietest ground | **rescaled** to 360: 0.3 × the ceiling |
| `minerals` `placer_reach_r`, `margin_lead_reach_r`, `back_arc_r`, `ophiolite_reach_r`, `old_belt_bend_r`, `craton_margin_r` | 100–300 km on Earth | Distances as a share of the radius | fine, because they scale with the radius |
| `minerals` `vein_offset_arcs`, `vein_width_arcs`, `placer_tin_reach` | 1.5, 0.5, 0.3 | Multiples of arc lengths and of `placer_reach_r` | fine, because what they multiply scales with the radius |
| `minerals` loss per cell on a river, `exp(-cell_km / reach)` | — | Cell size and reach both grow 98 times at n=785 | fine, because the ratio is unchanged |
| `minerals` placer slack, `here / above` slope | — | A ratio of two slopes, no fixed value | fine, because it has no unit |
| `minerals` river cells, `river_width_m > 0` | 0 m | Only asks whether a river is there | fine, because the channel threshold decides that (Task 1) |
| `minerals` depth window, `uplift / u_max` | — | Relative to the ceiling | fine, because it scales with the ceiling |
| `minerals` `drowned_share`, `flint_heights` | 0.2; 0.3, 0.9 | Shares of land area | fine, because they are shares |
| `hydrology` `channel_threshold_km3_per_yr` | 5.2e-5 | Would make every land cell a river | rescaled to 0.5 (Task 1) |
| `hydrology` `min_lake_area_km2` | 0.0415 | Lakes and salt flats of one 82.8 km² cell would all pass | rescaled to 400 (Task 1) |
| `hydrology` `endorheic_margin_m` | 2 m | A height, set with the rest | rescaled to 5 (Task 1) |
| `hydrology` `wetland_wetness` | 17 | Drainage per metre of width grows 98 times, ln 98 = 4.6 on the index before the flatter slopes add more, so far more ground passes | not changed here: set from the Earth world's own wetness quantiles in Task 5, Step 5 |
| `hydrology.wetness_index` slope floor | 1e-4 | 1 m per Earth cell: more plains reach the floor and tie on slope | fine, because the Task 5 quantile cutoff absorbs it; a literal in the function, so it would need a parameter to change |
| `hydrology` `salt_slope` | 0.01 | 98 m per Earth cell, so nearly all sediment-covered dry ground passes the slope test | fine, because the test only loosens and the water balance, 2 m of sediment and the 400 km² floor still decide; check the salt-flat share on the Task 5 world |
| `flow.route` `slope_baseline_km` | 0.5 km | Shorter than one 9.8 km cell, so the flow-path slope is the cell-to-cell slope; only the slope-area metrics read it | fine, because the averaging was for short, quantised cells, and the walk falls back to one cell as designed |
| `metrics` channel threshold in `generate_world` | 40 × median cell area | Follows the cells | fine, because it is in cells |
| `metrics` `hack_min_area_km2`, `min_channel_cells` | 10 × threshold; 400 cells | Follow the cells | fine, because they are in cells |
| `metrics.report` `channel_threshold_km2` default | 1 km² | Not used by `generate_world`, which passes its own | fine, because only the SRTM and stage scripts use the default |
| `metrics.zonality` `band_deg` | 2° | An angle | fine, because it scales with the radius |
| `lithology` `suture_km` | 0.5 km | Already multiplied by `radius_km / R_WORLD_KM` | fine, because it scales with the radius |
| `lithology` `carbonate_max_sinking` | 3 m/Myr | Sinking is shape × `u_max`, so at Earth size ground sinking at 0.0025 of the ceiling, not 0.03, loses its limestone | **rescaled** to 36: 0.03 × the ceiling, as on the small planet. `Scale` now carries `LithologyParams` |
| `soil` THIN slope | 0.25 | Almost no Earth cell is that steep, so thin upland soil disappears | moved to shares: the steep share (Task 11) |
| `biomes.RIPARIAN_WIDTH_M` | 2 m | The narrowest Earth river is about 29 m, so every river cell in dry country and its neighbours turns riparian | moved to shares: the floor share (Task 11) |

### Erosion tuned at Earth size

From 2026-12-15, full worlds at `n` = 785 on seed 42:
`scripts/generate_world.py --n 785 --seed 42 --preset continents --target-land-fraction 0.35
--continental-fraction 0.39 --crust-frequency 1.1`, judged with `scripts/check_earth.py --baseline
C:/Projects/Data/world_42_v3`. Each column changes the settings of `scale.earth()` as its header
says, from the column before unless noted. Minutes are the whole run, timed outside the script.
"Must hold" rows are marked *.

| | 1 baseline, G 0 | 2 deposition, G 0.5 | 3 K up | 4 craton floor up, rain spread |
|---|--:|--:|--:|--:|
| settings | K 1.14e-8, G 0, sinking 1,500 m | G 0.5 | K 6e-8 | craton floor 40 m/Myr (coal cutoff 200), rain spread 0.5 |
| minutes | 29.7 | 64.0 | 42.4 | 50.1 |
| passes, last pass's mean change, m | 4, 27.2 (settled) | 6, 48.2 (**not settled**) | 4, 36.6 (settled) | 5, 31.3 (settled) |
| highest peak, m (6,000–10,000) * | **11,691** | **21,690** | 8,457 | 8,811 |
| mean land height, m (400–1,000) | 583 | 908 | **372** | 440 |
| SD of land heights, m (500–1,000) | 677 | **1,389** | 507 | 540 |
| total river flow, km³/yr (30,000–60,000) * | **65,947** | **69,245** | **67,595** | **65,265** |
| largest river, km³/yr (1,000–10,000) * | **235** | **533** | **435** | **385** |
| land cells with a river (10–25%) * | **8.3%** | **9.2%** | **7.8%** | **8.1%** |
| neighbours whose rain differs 2× or more (≤ 5%) * | 3.3% | 3.0% | 3.0% | 2.7% |
| wettest 1% of land gets at least, mm (≤ 7,000) * | **7,963** | **7,848** | **8,676** | **8,097** |
| Köppen B (20–40%) | **42.3%** | 34.9% | **46.8%** | **41.9%** |
| starting land > 100 m below the sea (≤ 1%) | **5.8%** | 0.4% | 0.6% | 0.4% |
| land share against the small planet's (± 3 points) | −0.0 | +1.7 | +1.6 | +1.7 |
| rainfall check, median / mean (≥ 0.03) * | 0.472 | 0.491 | 0.452 | 0.490 |
| resources outside 0.5–2× of the small planet's | iron 3.08×, nitrate 3.58× | iron 3.23×, nitrate 8.47× | iron 2.21×, nitrate 2.92× | iron 2.33×, nitrate 3.09× |
| wetland, salt flat, share of land | 21.3%, 0.00% | 22.5%, 2.16% | 19.2%, 2.82% | 19.7%, 2.34% |

- **Deposition stays on.** At `G` = 0.5 the troughs fill (0.4% of starting land sank, against
  5.8% without it), heights stay finite, and the run took 64 minutes. It doubled the peaks, to
  21,690 m, so `K` rose 5.3 times, to 6e-8: peaks fell to 8,457 m and erosion settled in 4 passes.
- **Raising the craton floor from 20 to 40 m/Myr** brought mean land height back from 372 to
  440 m. The coal cutoff follows it, at 5 times the floor. Half the rain drift now spreads
  sideways (0.5), the design's allowed setting for rain.
- **Run 4's settings won,** and its world is `C:/Projects/Data/world_42_e`. Peaks, mean and spread
  of heights, sunk land, land share, rain jumps and the rainfall check pass.
- **The rivers and the wet tail miss, and erosion cannot reach them.** The largest river is 385
  km³/yr (1,000 at least), river cells cover 8.1% of land (10% at least), total flow is 65,265
  km³/yr (60,000 at most) and the wettest 1% of land gets 8,097 mm (7,000 at most). The wettest 5%
  of land is lowland (median height 50 m), a third of it on the coast, at a median of 12° from the
  equator, and it yields 61% of all runoff. The basins are large, up to 4 million km², but dry:
  the largest gets 520 mm of rain. On run 4's heights, changing only the rain: a land mean of
  1,000 mm, the top of the design's range, gives a largest river of 639 km³/yr but a total of
  90,666; capping every cell at 3,000 mm and rescaling to 800 gives 620 and 55,687. So no setting
  the design lets tuning change puts the largest river over 1,000. The fault is how little moisture
  reaches the interiors, which is the rain model.
- **The wetland cutoff** comes from run 4's own wetness: 22.3 puts wetland on 6.5% of land, where
  17 gave 19.7%. Salt flats cover 2.3% of land, against Earth's roughly 1%.
- Iron (2.3×) and nitrate (3.1×) cover more land than on the small planet in every run.

### Rain aloft

From 2026-12-16, seed 42, `n` = 785, same command line and check as above.

**Rain, not basins, held the rivers down.** The saved spike world
(`data/earth_retuned_n2_n785_s42.npz`), re-solved with today's Earth rain, gives a largest river of
2,881 km³/yr; run 4's heights give 441. Its largest basin is 11.5 million km² at 1,060 mm and 284 mm
of runoff; run 4's is 4.9 million km² at 502 mm and 92 mm of runoff. Basin size explains 2.4× of
the gap, runoff per km² 3.1×. Run 4's land 1,000 km or more from the sea got 430 mm, against
840–1,005 mm on the spike world, and its coastal 100 km took 78% of all runoff (66% there). At the
spike world's runoff per km², run 4's largest basin would carry about 1,380 km³/yr.

**The change: an upper moisture layer** (`climate.aloft_rain`, Earth size only). A share of the
ocean's evaporation (`aloft_share`) rises into it, travels on the same wind, and rains out over
`aloft_rainout_km`, faster where air rises (`rainout_factor`). It has no saturation cap and rains
out all that rose. It is solved on its own `n` = 64 grid (about 110 km cells) and interpolated
back; on the full grid it did not converge in 3,000 sweeps. It adds nothing measurable to the
run time. Settings: `aloft_share` 0.4, `aloft_rainout_km` 20 (about 2,000 km on Earth).

Re-solves on run 4's heights (climate and hydrology only, no erosion):

| setting | total flow | largest river | river cells | wettest 1% | Köppen B |
|---|--:|--:|--:|--:|--:|
| none (run 4's rain) | 65,251 | 441 | 8.3% | 8,025 | 42.2% |
| share 0.02, 30 km | 60,788 | 585 | 9.0% | 5,589 | 35.0% |
| share 0.08, 30 km | 60,845 | 969 | 9.2% | 4,289 | 36.0% |
| share 0.15, 30 km | 61,641 | 1,107 | 9.3% | 4,256 | 36.3% |
| share 0.08, 20 km | 58,628 | 809 | 9.3% | 4,124 | 32.0% |
| share 0.4, 20 km (chosen) | 59,859 | 1,037 | 9.6% | 3,981 | 32.0% |
| share 1.0, 15 km | 59,040 | 876 | 9.8% | 3,860 | 30.5% |

Rain jumps fell to 0.1–0.7% in every row. Spreading the upper rain more evenly (a floor under
`rainout_factor`, or more mixing aloft) raised river cells by at most 0.5 points but cut the largest
river by a quarter or more; it was not kept.

| | 4 (before) | 5 rain aloft |
|---|--:|--:|
| minutes | 50.1 | 42.1 |
| passes, last pass's mean change, m | 5, 31.3 | 3, 19.8 (settled) |
| highest peak, m (6,000–10,000) * | 8,811 | 10,432 (accepted) |
| mean land height, m (400–1,000) | 440 | 481 |
| SD of land heights, m (500–1,000) | 540 | 640 |
| total river flow, km³/yr (30,000–60,000) * | **65,265** | 58,497 |
| largest river, km³/yr (1,000–10,000) * | **385** | 1,198 |
| land cells with a river (10–25%) * | **8.1%** | 9.5% (accepted) |
| neighbours whose rain differs 2× or more (≤ 5%) * | 2.7% | 0.2% |
| wettest 1% of land gets at least, mm (≤ 7,000) * | **8,097** | 3,997 |
| Köppen B (20–40%) | **41.9%** | 30.7% |
| starting land > 100 m below the sea (≤ 1%) | 0.4% | 0.5% |
| land share against the small planet's (± 3 points) | +1.7 | +1.7 |
| rainfall check, median / mean (≥ 0.03) * | 0.490 | 0.610 |
| resources outside 0.5–2× | iron 2.33×, nitrate 3.09× | nitrate 0.00× (accepted) |
| wetland, salt flat, share of land | 19.7%, 2.34% | 12.2%, 1.89% (cutoff 22.3) |

- **Run 5 is the best world** and is now `C:/Projects/Data/world_42_e`.
- **The wetland cutoff moved to 24.65,** from run 5's own wetness (land off lakes and ice,
  area-weighted): 5% of land at 25.82, 6% at 25.01, 6.5% at 24.65, 7% at 24.32, 8% at 23.80.
  Run 4's 22.3 gave run 5 12.2%. The world on disk still carries 22.3; 24.65 applies to new worlds.
- **Three misses are accepted by the owner:** river cells at 9.5% (10% at least) and the highest
  peak at 10,432 m (10,000 at most) as near misses, and nitrate at 0.00× because pre-industrial
  nitrate came mostly from saltpeter. No land now gets under the 15 mm nitrate needs.
- The climate barely changes between passes now, so erosion settled after 3 passes, against 5,
  and the peaks stayed near pass 0's.
- River cells look bound by the drainage network more than by rain. Even perfectly uniform runoff
  at this total would reach about 13%. Every rain setting tried stayed between 9.5% and 10% at a
  total of 60,000 or less.

### Share rules fitted on real land

From 2026-12-16. `scripts/fit_shares.py` cuts 12 one-degree Copernicus GLO-30 tiles (averaged to
~90 m) into 9.81 km hexagons with `terrain/realland.py`, using HydroRIVERS v10 for river size and
flow. Eight tiles fit the rules and four check them. The fitted numbers, tile names and scores are
in `terrain/share_rules.json`; the maps are not in the repo. **The check failed (see below). The
rules were refitted in Task 10b; see "Share rules refitted on 32 tiles".**

Fit tiles: Kansas plains, southern Germany hills, Swiss Alps, Everest, Sahara (Tassili), Amazon near
Manaus, lower Mississippi, Sierra Nevada. Check tiles: Don steppe, central Andes, Brahmaputra
floodplain, Alice Springs desert hills. Each tile gave 71–115 whole hexagons, 1,104 in all.

| rule | provisional | fitted |
|---|--:|--:|
| `width_km` | 0.2 | 1.225 |
| `width_power` | 0.4 | 0.152 |
| `confine_m` | 100 | 10.0 |
| `reach_m` | 2 | 2 (kept: no floor spills at the fitted widths, so the maps cannot set it) |
| `spread_gain` | 0.8 | 1.075 |
| `profile_power` | 1.5 | 1.027 |
| `steep_m` | 150 | 219 |
| `steep_power` | 1.0 | 0.885 |

`river_length`, `reach_power`, `shore_km` and `rain_gain` stay as they were. The floor fit lands on
the same answer from 81 starting points. It says real floor follows flat land much more than
river flow: the width barely grows with flow and halves at 10 m of neighbour spread.

**Step 4, the four unseen tiles** (every hexagon counted alike; "mix" is the fit tiles' average of
7.6% floor, 57.4% gentle, 35.0% steep):

| tile | area wrong | mix wrong | inside spread off (median) | floor true | floor predicted |
|---|--:|--:|--:|--:|--:|
| Don steppe | 11.3% | 37.2% | 34% | 10.9% | 9.2% |
| central Andes | 19.9% | 47.2% | 36% | 0.4% | 0.5% |
| Brahmaputra floodplain | 26.1% | 48.0% | 48% | 43.3% | 25.4% |
| Alice Springs desert hills | 14.9% | 31.0% | 108% | 10.7% | 4.1% |
| **all four** | **18.6%** | **40.9%** | **45.5%** | | total **−41.4%** |

- Area in the wrong kind: 54.6% less than the mix (pass: a third less). **Passes.**
- Inside spread: 45.5% off for the typical hexagon (pass: 30%). **Fails.** Even the best
  `spread_gain` picked on the check tiles themselves gives 44.7%. Real inside spread over neighbour
  spread runs from 0.4 to 2.6 (10th to 90th percentile), and the one-number rule cannot follow it.
  On the fit tiles it is 31.1%.
- Total floor: 41.4% short (pass: within a quarter). **Fails.** Most of it is the Brahmaputra, whose
  floodplain is wider than the fitted widths allow and so never spills. On the fit tiles the total
  is 4.9% short.
- The provisional rules on the same tiles: 20.5% wrong, inside spread 51% off, floor 55% short.

**Step 5, does the model's land look like real land?** Neighbour spread in metres, with plains
and mountains by mean height (below 500 m, above 1,500 m), the same for both:

| | tiles median | tiles 90th pct | world_42_e median | world_42_e 90th pct | world / tiles |
|---|--:|--:|--:|--:|--:|
| plains | 7.8 | 28.1 | 29.4 | 72.6 | **3.79** |
| mountains | 404 | 687 | 238 | 445 | 0.59 |

The pass is within half (0.5–1.5). **Plains fail:** the model's lowlands are nearly four times as
rough between neighbours as real plains and floodplains. The mountains pass, though only just.
Split by the kind each tile was chosen as, plains tiles have a median of 9 m and mountain tiles 373 m.

**Nardi's `a`.** The real-land floor allows ground up to h = a·A^0.3 above its channel, with
`a` = 0.6295 (5 m at 1,000 km²), assumed in Task 9. These maps cannot fit `a` on their own, as
there is no independent floodplain map to fit it to. On plains the floor is close to proportional
to it. Halving and doubling `a` gives Kansas 2.7 / 6.5 / 11.3%, lower Mississippi 12.3 / 20.9 /
33.0%, Brahmaputra 22.3 / 43.3 / 66.9%. In the mountains it changes the floor by under a point. The
Mississippi tile's 20.9% looks low next to the alluvial valley, which covers roughly half that
tile. If anything, then, `a` errs small for large lowland rivers. It is unchanged.

### Share rules refitted on 32 tiles

From 2026-12-16 (Task 10b). This replaces the fit above, which missed its check. The owner
approved 40 more tiles, drawn by `scripts/draw_tiles.py` (seed 20261216) and listed in
`scripts/realland_tiles.json`. They cover west and east sides of continents, weather and lee
sides, coasts and the interior, plus 10 great-river tiles. 32 tiles fit the rules: the 12 old
ones and 20 new. 20 more were held back in their own folder and read only once, after the
fit was committed.

**The floor measure was fixed first.** A 90 m pixel is now floor if it lies within reach of
*any* channel downstream of it, not only the first one it meets. Before, ground on a great
river's plain was judged by whatever small side stream it drained to first. Nardi's `a` is
now the authors' own: 0.01 with area in m², which is 0.631 in km². The 2° floor slope is now
taken on heights put through a 3 × 3 median (270 m), because the map is a surface model, so
trees and buildings count as ground. This change adds floor only where there are trees or
towns (Amazon +6, Mississippi +7 points). It adds none in the deserts and under a point in
the mountains. Floor shares, before and after: Kansas 6.5 → 7.3%, Amazon 17.8 → 39.8%, lower
Mississippi 20.9 → 50.9%, Brahmaputra 43.3 → 77.8%, Swiss Alps 2.4 → 2.5%.

On the 15 random land fit tiles, area-weighted floor is 13.1%. Rivers of 1,000 km² or more
give 8.6% of it. As anchors, not targets: GFPLAIN250m puts 6–16% of each continent in
floodplain, and SHIFT 2024 gives 6.6% for rivers of 1,000 km² or more.

**Rules.** Each tile weighs the same however many hexagons it has. Forms were chosen by
leave-one-tile-out error, preferring fewer numbers:

- **Floor.** Floors are sized by drainage area, not flow: width =
  `width_km` · A^`width_power` / (1 + spread / `confine_m`). Left out tile by tile, this
  form puts 20.5% of the area in the wrong kind. Flow alone gives 22.7%, and its power falls
  to 0.05. With the larger of flow and a least flow × area, the fit puts the least flow at
  0.86 m³/s per km². That is above any real river's runoff, so it is area alone again, with
  one more number.
  - In the code this is `floor_by = "area"`: the drainage area in km² is read in place of
    the flow, so `valley_floor` needs `drainage_km2` and reads no discharge. (The fit first
    wrote it as `least_flow` = 1 m³/s per km², which came to the same thing; Task 11 made
    it explicit, and the predictions on all 32 fit tiles are bit-identical.)
  - The area power is 0.23. The measure's own reach grows as A^0.3. Published valley-width
    exponents on drainage area are roughly 0.3–0.5, and channel width goes as Q^0.5
    (Leopold and Maddock 1953). These are from memory and were not checked here.
  - `confine_m` is 1.25 m. Floor follows flatness above all.
  - `reach_m` is bounded below only: every value from 0.46 m up fits the same. Task 11 set
    it to 0.631, the measure's own coefficient (0.631 · A^0.3 m), in place of the untouched
    starting value 2, which let a 10⁶ km² river spill 126 m up. The fit tiles' predictions
    do not change.
- **Inside spread.** inside = `spread_floor_m` + `spread_gain` · neighbour spread, a gain
  plus a small constant for flat land: 32.6% typical error left out. One gain gives 34.6%,
  a power 34.2%, and power plus constant 32.8%. No form of what the model knows reaches 30%
  on the fit tiles. Inside spread over neighbour spread scatters by a factor of about 1.75
  (SD 0.56 in logs).

| rule | Task 10 | refitted |
|---|--:|--:|
| `width_km` (km at 1 km², level ground) | 1.225 (on flow) | 2.615 |
| `width_power` | 0.152 (on flow) | 0.228 (on area) |
| `confine_m` | 10.0 | 1.25 |
| `floor_by` | flow | area (was `least_flow` = 1, held) |
| `reach_m` | 2 | 0.631, the measure's (any ≥ 0.46 fits) |
| `spread_gain` | 1.075 | 0.899 |
| `spread_floor_m` | — | 1.29 m |
| `profile_power` | 1.027 | 1.182 |
| `steep_m` | 219 | 156 |
| `steep_power` | 0.885 | 1.010 |

Left out tile by tile, the 32 fit tiles give:
- 45.1% less area in the wrong kind than the average mix: 20.5% against 37.3%;
- 32.4% typical inside-spread error;
- total floor 3.1% short.

Only the Brahmaputra moves a number by more than 20% when it is left out: `width_km` goes
2.6 → 1.4 and `confine_m` 1.25 → 2.1.

**The check on the 20 held-back tiles** was run once, after the fit was frozen in commit
38a7524. Ranges are 5–95% over 2,000 draws of tiles (not hexagons):

| gate | result | range | pass if | |
|---|--:|--:|---|---|
| less area in the wrong kind than the mix | 40.4% (23.2% against 38.9%) | 33.5–46.6% | ≥ 33.3% | **pass** |
| typical inside-spread error | 33.8% | 28.3–41.7% | ≤ 30% | **fail** |
| total floor | −4.2% (14.3% true, 13.7% predicted) | −21.5 to +22.8% | within 25% | **pass** |

**The check fails on inside spread.** The owner accepted the miss on 2026-12-16, and the fit
was not refitted.
Breakdowns of less-wrong / inside error / floor error:
- by side: west 41% / 35% / +44%, east 37% / 29% / +16%, interior 42% / 40% / −22%;
- weather sides 32% / 32% / +1%, lee sides 51% / 29% / +68%;
- coastal 45% / 36% / +2%, inland 39% / 33% / −6%;
- random land 41% / 33% / +9%, great rivers 40% / 35% / −20%;
- by hexagon landform: plains 48% / 37% / −6%, hills 26% / 32% / +24%, mountains 39% / 31% / −15%.

Landforms are classed by true inside SD: plains under 22 m, hills 22–75 m, mountains above
75 m. That is about 90 m and 300 m of relief.

**Is the model's land like real land?** Neighbour spread in m, the 30 random land tiles
weighted by side (west 21%, interior 57%, east 20%), against world_42_e's dry land between
56° S and 60° N:

| percentile | 10th | 25th | 50th | 75th | 90th |
|---|--:|--:|--:|--:|--:|
| tiles | 5.7 | 9.4 | 20.8 | 61.7 | 144 |
| world_42_e | 14.5 | 22.0 | 37.5 | 70.6 | 118 |
| world / tiles | 2.55 | 2.35 | 1.80 | 1.14 | 0.82 |

The model's smoothest land is 2–2.5 times too rough, and its roughest is somewhat too smooth.

Task 10's Step 5, repeated on all 52 tiles, gives:
- plains (mean height under 500 m): median 14.2 m on the tiles against 27.9 m in the world,
  ratio 1.96, **fail**;
- mountains (over 1,500 m): 209 m against 239 m, ratio 1.15, pass.

As context, Frye et al. 2023 put Earth's land at 40% plains, 24% hills and low tablelands and
33% mountains. The tiles, by the classes above and weighted by side, give 54% / 26% / 20%. The
world, by the fitted inside-spread rule, gives 28% / 53% / 20%. No erosion setting was changed
and no world was run.

### Smoother plains

From 2026-12-16 (Task 5c), seed 42, `n` = 785, same command line and check as above. Neighbour
spread is the SD of height over a cell and its six neighbours; real land is the 30 random tiles
of the section above, weighted by side.

**Why the plains were rough.** On run 5 the drop from each cell to its receiver matched the
stream-power steady state, L·sqrt(U(1+G)/(K k Q^m)) on the rain-weighted discharge, at a median
of 0.93 (10–90%: 0.84–1.31). So the roughness is steady-state relief between rivers and divides,
not crust left over and not the rivers: spread hardly changes with drainage area (38 m on
headwater cells, 28 m on the largest rivers). 54% of dry land is at exactly the craton floor and
under 500 m, three quarters of the plains. With slope exponent 2, relief goes as sqrt(U/K), so the
floor raised from 20 to 40 in Task 5 made those plains 1.41 times rougher. Only land buried by
basin fill (5%) was as smooth as real plains. Hillslope diffusion has a 2,000 Myr time scale
across a 10 km cell, so it smooths nothing. Dry land is rougher than wet (88 m median under 250 mm,
16 m over 2,000 mm), as Q^(-0.45) says, but rain was left alone.

**What-ifs**, scaling heights by sqrt(U'/U) with seed 42's uplift rebuilt without a floor,
predicted both runs at the median within about 1% (1.1% on run 6, 0.5% on run 7).

| | 5 (before) | 6: floor 12 | 7: floor 15, K 6.6e-8 (kept) |
|---|--:|--:|--:|
| minutes | 42.1 | 43.7 | 44.0 |
| passes, last pass's mean change, m | 3, 19.8 | 3, 18.2 | 3, 17.9 |
| highest peak, m (6,000–10,000) * | 10,432 | **10,899** | 10,173 |
| mean land height, m (400–1,000) | 481 | **386** | **379** |
| SD of land heights, m (500–1,000) | 640 | 624 | 593 |
| total river flow, km³/yr * | 58,497 | 57,284 | 57,315 |
| largest river, km³/yr * | 1,198 | 1,160 | 1,183 |
| land cells with a river * | 9.5% | 9.4% | 9.4% |
| rain jumps, wettest 1% (mm), rainfall check * | 0.2%, 3,997, 0.610 | 0.2%, 3,991, 0.611 | 0.2%, 3,994, 0.611 |
| Köppen B | 30.7% | 31.7% | 31.8% |
| spread, all land, 10/25/50/75/90 (real 5.7/9.4/20.8/61.7/144) | 14.5/22.0/37.5/70.6/118 | 8.3/12.9/24.3/51.1/110 | 8.8/13.6/25.1/51.4/105 |
| spread, under 500 m (real 5.3/8.1/13.7/30.0/61.9) | 12.6/18.8/27.9/43.2/64.4 | 7.6/11.4/18.6/33.4/52.1 | 8.0/12.1/**19.5**/34.1/52.8 |
| spread, over 1,500 m (real 24.5/36.0/64.4/159/231) | 114/157/239/340/446 | 126/174/254/349/455 | 127/174/250/340/441 |
| valley floor, share of dry land (fitted rules; tiles about 13%) | 6.0% | 8.5% | 8.25% |
| wetland, salt flat | 12.2%, 1.89% | 7.8%, 1.82% | 7.7%, 1.62% |

- **Run 7 is the best world** and is now `C:/Projects/Data/world_42_e` (renamed
  `world_42_e_cold` by Task 5d, below); run 5 moved to
  `world_42_e_run5`, run 6 is `world_42_e_try1`.
- Plains are now 1.42 times real at the median (the aim was 1.5 or less). The craton floor is 15
  and `coal_max_uplift` 75 (the 5x tie); K is 6.6e-8.
- Run 6's peak rose 470 m in one hyperarid range in its last pass, though the 99.9th percentile
  did not move. K x1.1 brought run 7 under run 5's peak.
- Mean land height gives way, at 379 m (aim 400). Floor share rose from 6.0% to 8.25%, still
  well under the tiles' 13%. No change was aimed at the top of the distribution or the high
  ground, though K x1.1 lowers all relief, high ground too, by about 5% (1/sqrt(1.1)). Real land
  over 1,500 m is mostly smooth plateau, which steady-state erosion does not make.
- **The wetland cutoff moved to 25.33,** 6.5% of land on run 7 (5% at 26.52, 8% at 24.48).
- `scripts/check_earth.py` now reports the spread percentiles beside real land.

### Earth-like temperatures

From 2026-12-16 (Task 5d), seed 42, `n` = 785, same command line and check as above.

**The fault.** We ran the temperature formula on the real Earth's latitudes, heights and coasts, and compared it with CRU CL 2.0. That dataset holds 1961-90 monthly means on 566,262 land points and leaves out Antarctica. The formula left land too cold everywhere outside the tropics:
- 6.8 C too cold over the year
- 9.8 C too cold in the warmest month
- 3.3 C too cold in the coldest month
- 39% of land polar (warmest month under 10 C), against 7.8% in the data

The cos^1.5 profile is too cold between the tropics and the poles, land's summers are too weak, and the inland cooling (15 C) has no support in the data. Reduced to sea level, the annual mean at 45-60 N rises inland: 3.6 C at the coast, 5.1 C at 1,000-2,000 km.

**The fit.** It uses the full formula, the maritime term included. That term is linear in the profile, so it was built from basis fields on a 1.5-million-cell Earth grid with the real coastline. At Earth size it is small on land: a standard deviation of 0.23 C on both the real map and seed 42. So this model has almost no Norway-against-Labrador contrast; the real one is about 10 C.

**Limits held while fitting:** equator 27-28 C and pole -25 C or warmer, to keep the sea right. The fit put both on those limits.

**Earth size only.** The small planet keeps its settings and stays identical.

| setting | before | now |
|---|--:|--:|
| `t_equator_c`, `t_pole_c` | 27, -25 | 28, -25 |
| `profile_power` (new; cos(lat)^k, default 1.5) | 1.5 | 1.08 |
| `seasonal_gain` | 1.0 | 1.39 |
| `seasonal_continentality` | 0.8 | 0.64 |
| `continentality_scale_km` (Earth km) | 15.3 (1,501) | 7.03 (690) |
| `continental_cooling_c` | 15 | 0 |
| `target_mean_precip_mm` | 800 | 875 |
| `wetland_wetness` | 25.33 | 25.60 (6.5% of land) |

**Three settings stay as they are:**
- **The lapse rate stays 6.5 C/km.** High ground runs cold by about 2 C per km over 300 m; real land cools about 4-4.5 C per km.
- **`sea_seasonal_damping` stays 0.35.**
- **`ocean_heat_c` stays 1.**

**Why the rain moved.** Warmer land gives more water back to the air (Turc-Pike, PET grows with temperature). With the rain held at 800 mm, seed 42's largest river was predicted at 941 km³/yr, under its floor of 1,000. The design lets the mean rain sit anywhere from 800 to 1,000 mm. At 875 mm the prediction was 56,300 km³/yr total and 1,120 for the largest river; the run gave 56,878 and 1,057.

**Where it is tested.**
- **Held out by continent, the fit is only partly stable.** Fitted on the Americas alone, its warmest month on the rest of the world is -2.5 C (annual -2.1). Fitted on the rest, it is +0.95 C on the Americas (annual -0.05).
  - The -2.5 C is outside the 1.5 C aim. So the settings are not fully pinned down by one continent's data.
  - The pole and the power trade off along a flat valley. The Americas fit lands at pole -23, power 1.20 and seasonal gain 1.50; the rest-of-world fit lands at -25, 1.06 and 1.33.
  - The kept settings were fitted on all land. The aims on the real map are met with data from every continent, but a world whose land sits differently could be off by up to about 2.5 C.
- On the real map the new settings give:

| | annual | warmest month | coldest month | polar land |
|---|--:|--:|--:|--:|
| bias | -1.2 C | -1.0 C | -1.0 C | 10.6% (data: 7.8%) |

- Every 10-degree lowland band from 40 S to 70 N is within 3 C in the warmest month, except **30-40 S, at +3.2**.
  - Two more southern bands miss by more, but lie outside that range: 40-50 S at +5.1 and 50-60 S at +7.2.
  - The miss is in the yearly swing, not the mean. For lowland at 30-40 S the annual mean is +0.7 C. The swing is 18.7 C against 13.2 real: summers +3.2, winters -2.3.
  - The swing is too wide at every distance from the coast and on every continent. Within 25 km of the sea the real swing is 9.7 C against the model's 16.8; at 300-1,000 km it is 15.0 against 20.3. In South America, Australia, the Cape and New Zealand the model's swing runs 4.7 to 8.5 C too wide.
  - The model's swing grows inland too, but less: by 3.5 C from the coast to 300-1,000 km, against 5.3 C in the data. What it mostly lacks is the hemisphere. At 30-40 N, at the same distances from the coast, the real swing is 18.3 C and 24.1 C, and the model gets it nearly right (16.7 and 22.3). Real southern land at the same latitude swings about 8-9 C less at each of those distances (9.7 against 18.3, 15.0 against 24.1), because it is small and surrounded by ocean.
  - The formula sees only latitude and distance from the coast, so it gives both hemispheres the same swing. The northern land, which is most of the area, sets the fit. No setting of this form fixes it. At 40-60 S the gap is wider: 10.3 C real against 21.9.

Real land under 300 m (CRU CL 2.0), the old formula and the new one on the real map, and seed 42's lowland. Each cell is annual / warmest month / coldest month, C:

| band | real | old formula | new formula | seed 42 before | seed 42 now |
|---|---|---|---|---|---|
| 70-80 N | -14.0 / 7.2 / -32.1 | -18.5 / -6.4 / -27.7 | -11.9 / 5.7 / -25.4 | -20.1 / -7.6 / -29.4 | -13.4 / 5.0 / -27.3 |
| 60-70 N | -6.3 / 13.2 / -24.6 | -13.9 / -2.5 / -23.9 | -4.9 / 12.1 / -19.9 | -12.3 / -1.9 / -21.4 | -4.7 / 10.8 / -18.4 |
| 50-60 N | 2.3 / 17.3 / -13.8 | -7.2 / 3.8 / -17.6 | 3.2 / 19.6 / -12.4 | -3.9 / 5.1 / -12.6 | 3.4 / 16.8 / -9.5 |
| 40-50 N | 8.6 / 22.6 / -6.4 | 1.3 / 10.8 / -8.3 | 10.3 / 24.5 / -3.8 | 4.6 / 12.3 / -3.0 | 10.8 / 22.1 / -0.4 |
| 30-40 N | 17.1 / 27.9 / 5.6 | 11.7 / 18.4 / 4.8 | 17.2 / 27.1 / 6.9 | 11.3 / 17.6 / 4.8 | 16.2 / 25.5 / 6.6 |
| 20-30 N | 24.5 / 31.4 / 15.8 | 18.0 / 22.8 / 12.7 | 21.6 / 28.7 / 13.7 | 18.7 / 23.1 / 13.8 | 21.9 / 28.4 / 14.6 |
| 10-20 N | 27.7 / 31.5 / 23.5 | 22.8 / 25.6 / 19.2 | 24.9 / 29.1 / 19.6 | 23.1 / 25.8 / 19.6 | 25.1 / 29.2 / 20.0 |
| 0-10 N | 26.7 / 28.0 / 25.6 | 25.6 / 26.8 / 24.0 | 26.8 / 28.5 / 24.5 | 25.8 / 27.0 / 24.2 | 27.0 / 28.7 / 24.5 |
| 0-10 S | 26.3 / 27.1 / 25.4 | 25.7 / 26.9 / 24.1 | 27.0 / 28.7 / 24.5 | 26.0 / 27.2 / 24.5 | 27.2 / 28.8 / 24.8 |
| 10-20 S | 25.9 / 28.5 / 22.1 | 22.6 / 25.5 / 19.0 | 24.8 / 29.2 / 19.4 | 23.3 / 26.0 / 20.0 | 25.4 / 29.4 / 20.3 |
| 20-30 S | 22.4 / 28.2 / 15.5 | 17.5 / 22.6 / 11.9 | 21.5 / 29.2 / 13.1 | 18.8 / 23.2 / 13.8 | 21.9 / 28.4 / 14.6 |
| 30-40 S | 16.9 / 23.5 / 10.4 | 12.9 / 19.1 / 6.4 | 17.6 / 26.7 / 8.1 | 11.8 / 18.3 / 5.2 | 16.9 / 26.4 / 7.0 |
| 40-50 S | 11.2 / 16.7 / 5.6 | 5.7 / 13.0 / -1.5 | 11.4 / 21.8 / 0.9 | 3.0 / 11.7 / -5.6 | 10.7 / 23.7 / -2.2 |

**The sea is also closer to the real one.** Open-sea boxes of HadCRUT's `absolute.nc`, compared with the model's zonal profile. The yearly range is the warmest month minus the coldest, at `sea_seasonal_damping` 0.35:

| latitude | real annual | old annual | new annual | real range | old range | new range |
|--:|--:|--:|--:|--:|--:|--:|
| 55 S | 2.4 | -2.4 | 4.1 | 5.0 | 5.8 | 8.3 |
| 45 S | 9.6 | 5.9 | 11.4 | 4.7 | 5.0 | 7.2 |
| 35 S | 16.5 | 13.5 | 17.7 | 5.9 | 4.1 | 5.8 |
| 25 S | 21.4 | 19.8 | 22.6 | 5.3 | 3.0 | 4.3 |
| 5 N | 26.5 | 26.6 | 27.7 | 1.6 | 0.8 | 1.2 |
| 25 N | 22.7 | 19.8 | 22.6 | 5.6 | 3.0 | 4.3 |
| 35 N | 18.1 | 13.5 | 17.7 | 9.8 | 4.1 | 5.8 |
| 45 N | 10.7 | 5.9 | 11.4 | 9.9 | 5.0 | 7.2 |
| 55 N | 6.2 | -2.4 | 4.1 | 9.4 | 5.8 | 8.3 |
| 75 N | -11.9 | -18.1 | -12.7 | 23.9 | 7.2 | 10.3 |
| 85 N | -16.7 | -23.6 | -21.2 | 30.3 | 7.8 | 11.1 |

**Seed 42, run 1, kept as `world_42_e`.** The old world is now `world_42_e_cold`. Rows marked * must hold.

| | before (`_cold`) | now |
|---|--:|--:|
| minutes | 44.0 (all cores) | 47.1 (half the cores) |
| highest peak, m * | 10,173 | 10,158 |
| mean land, SD, m | 379, 593 | 380, 595 |
| total river flow, km³/yr * | 57,315 | 56,878 |
| largest river, km³/yr * | 1,183 | 1,057 |
| land cells with a river * | 9.4% | 9.3% |
| rain jumps, wettest 1% (mm), rainfall check * | 0.2%, 3,994, 0.611 | 0.2%, 4,077, 0.671 |
| floor of rivers ≥ 1,000 km², all floor against tiles * | 4.6%, 0.973 | 4.6%, 0.972 |
| land mean temperature | 10.4 C | 14.8 C |
| polar land (warmest month under 10 C; Earth 7.8%) | 27.2% | 8.5% |
| Köppen A / B / C / D / E | 26.1 / 31.8 / 11.7 / 4.0 / 26.3% | 26.6 / 35.9 / 12.1 / 17.7 / 7.7% |
| ice on land | 9.4% | 0.6% |
| cold ground (share of dry land) | 25.7% | 8.3% |
| wetland (at 25.33) | 6.5% | 6.9% (25.60 now gives 6.5%) |
| iron coverage against the small planet | 1.29x | 1.91x |

The remaining shares of dry land, before and now:

| dry land | before (`_cold`) | now |
|---|--:|--:|
| floor | 8.2% | 8.2% |
| gentle | 53.5% | 66.3% |
| steep | 12.6% | 17.2% |

**Why Köppen B grew from 31.8% to 35.9%.** The dry line is 20 x the annual mean temperature plus a seasonal term, so warmer land needs more rain not to count as dry. We crossed old and new temperatures with old and new rain on seed 42's cells:
- Warming alone takes B to 38.6%.
- The extra rain alone takes it to 30.3%.
- Both together give 36.0%.

The growth is in two places:
- **60-75 degrees:** dry polar land that was ice cap and tundra is now warm enough to be cold desert. B there goes from 0.7% to 12.5% of the band's land.
- **30-45 degrees:** Mediterranean edges become steppe. B goes from 38.7% to 53.5%.

**Iron rises to 1.91x, close to the 2x limit.** Bog iron wants thawed ground, and the thawed ground grew.

`scripts/check_earth.py` now reports the lowland temperature by band beside CRU, the polar share and the Köppen groups. The CRU figures are a small table in the script, so the check needs no climate files.

### Three Earth-size worlds

Seeds 42, 1 and 149, with the Earth-like temperatures, each made with the same command (`--n 785 --preset continents --target-land-fraction 0.35 --continental-fraction 0.39 --crust-frequency 1.1`) on 10 threads and checked against its `_v3` small-planet world. Seed 42 is `world_42_e` from Run 1 (commit 2e74163): it was not remade, and it carries `wetland_wetness` 25.33. Seeds 1 and 149 were made at da54ef5 with 25.60. The worlds from before the temperature fix are kept as `world_<seed>_e_cold`.

Rows marked * must hold. **Bold** is a miss. Seed 42's peak, river cells and large-river floor are near misses the owner has accepted.

| measure (target) | 42 | 1 | 149 |
|---|--:|--:|--:|
| highest peak, m (6,000-10,000) * | **10,158** (accepted) | 6,812 | 7,910 |
| mean land height, m (400-1,000), gives way 1 | **380** | **349** | **396** |
| SD of land heights, m (500-1,000), gives way 2 | 595 | **468** | 637 |
| total river flow, km³/yr (30-60k) * | 56,878 | 55,640 | 55,355 |
| largest river, km³/yr (1,000-10,000) * | 1,057 | **754** | **625** |
| land cells with a river (10-25%) * | **9.3%** (accepted) | **9.0%** | 10.1% |
| rain jumps 2x (≤ 5%) * | 0.2% | 0.3% | 0.2% |
| wettest 1%, mm (≤ 7,000) * | 4,077 | 3,943 | 3,473 |
| Köppen B (20-40%), gives way 3 | 35.9% | 32.0% | **18.7%** |
| starting land > 100 m under the sea (≤ 1%) | 0.7% | 0.4% | 0.9% |
| land share against the small planet (±3 pts) | +1.6 | +1.1 | +1.9 |
| floor of rivers ≥ 1,000 km² (5-8%) * | **4.6%** (accepted) | **3.5%** | **4.5%** |
| the same, by `floor_river` (reported) | 3.15% | 2.67% | 3.07% |
| all valley floor against the tiles (0.75-1.25x) * | 0.972 | 0.906 | 0.992 |
| rainfall check (≥ 0.03) * | 0.671 | 0.694 | 0.779 |
| run time, min (≤ 120) * | 47.1 | 42.1 | 39.6 |
| dry land: floor / gentle / steep / cold | 8.2 / 66.3 / 17.2 / 8.3% | 6.9 / 66.5 / 18.0 / 8.6% | 8.0 / 63.1 / 14.2 / 14.7% |
| mountain cells: number; with some floor; > 1/5 floor | 34,920; 100%; 0.0% | 18,208; 100%; 0.0% | 58,913; 100%; 0.0% |
| spread, all dry land, p10/25/50/75/90 (real 5.7/9.4/20.8/61.7/144.2) | 9.4/14.0/25.5/52.3/105.7 | 10.3/15.1/26.9/55.6/109.2 | 10.2/14.6/22.8/42.6/77.3 |
| spread under 500 m (real 5.3/8.1/13.7/30.0/61.9) | 8.6/12.5/19.8/34.6/53.4 | 9.6/13.6/21.2/37.3/57.5 | 9.6/13.7/20.2/32.7/51.5 |
| spread over 1,500 m (real 24.5/36.0/64.4/159.4/230.7) | 122.7/170.2/246.8/336.9/432.1 | 128.8/167.6/228.9/300.3/375.8 | 129.9/188.4/266.4/353.6/445.0 |
| plains / hills / mountains, dry land 56 S-60 N (Frye-style) | 47 / 39 / 14% | 44 / 40 / 15% | 51 / 40 / 9% |
| lowland warmest month, N 40-50 / 50-60 / 60-70 (real 22.6 / 17.3 / 13.2) | 22.1 / 16.8 / 10.8 | 22.7 / 17.0 / 11.2 | 23.0 / 17.8 / 11.5 |
| lowland warmest month, 30-40 S / 40-50 S (real 23.5 / 16.7) | 26.4 / 23.7 | 26.1 / 22.7 | 25.5 / 22.0 |
| polar land (Earth 7.8%) | 8.5% | 8.8% | **15.0%** |
| Köppen A / B / C / D / E | 26.6 / 35.9 / 12.1 / 17.7 / 7.7% | 28.4 / 32.0 / 16.2 / 15.1 / 8.3% | 29.1 / 18.7 / 16.1 / 22.6 / 13.6% |
| land mean temperature; ice on land | 14.8 C; 0.6% | 14.7 C; 0.3% | 11.2 C; 2.0% |
| minerals outside 0.5-2x | **nitrate 0.00x** (accepted); iron 1.91x | none (iron 1.27x, nitrate 1.83x) | none (iron 1.37x) |
| wetland, share of land | 6.9% at 25.33 (6.5% at 25.60) | 5.3% | 6.5% |
| salt flat, share of land | 1.7% | 1.5% | 1.0% |
| widest floodplain (floor ≥ 0.5) on the three largest rivers, cells | 81, 48, **2** | 6, **1**, 7 | 4, **2**, **2** |
| peak memory (job commit); world.npz | 9.16 GB; 475.5 MB | 9.83 GB; 477.6 MB | 9.83 GB; 473.0 MB |

**What misses, and why.**
- **Largest river, seeds 1 and 149 (754 and 625 km³/yr).** The rain is there; the basins are too small.
  - The largest river on seed 1 drains 0.68 M km² at 1,114 mm of runoff, about as wet as the Amazon's 1,000-1,100 mm (from memory). It would need 0.90 M km² to reach 1,000 km³/yr.
  - On seed 149 the largest river drains 0.93 M km² at 674 mm. It would need 1.48 M km².
  - The big basins lie in dry country: seed 1's three largest tropical basins (1.3-1.9 M km²) get 82-153 mm.
  - The largest basin on any world is 3.7 M km², against the Amazon's 6-7 (from memory).
  - The largest landmasses are 46-66 M km², bigger than Africa (about 30, from memory). On each world's largest landmass, the largest basin covers only 3-8% of it.
  - Seed 42 passes only because a 2.2 M km² basin in the southern westerlies gets 476 mm.
  - Land whose water mostly never reaches the sea (closed basins): 2.9%, 2.8% and 0.5% (seeds 42, 1, 149). So inland drainage is not taking water from the big rivers.

  The five largest basins on each world, as area in M km², mean runoff in mm, largest discharge in km³/yr, and mean latitude:

  | rank | 42 | 1 | 149 |
  |---|---|---|---|
  | 1 | 3.66, 21, 50, 19 N | 3.38, 138, 466, 61 N | 1.93, 36, 69, 72 N |
  | 2 | 3.31, 207, 676, 46 S | 2.59, 11, 12, 25 N (mostly closed) | 1.79, 57, 102, 75 S |
  | 3 | 2.23, 476, 1,057, 44 S | 1.92, 131, 243, 8 S | 1.71, 269, 461, 13 S |
  | 4 | 1.87, 101, 188, 40 N | 1.86, 14, 22, 36 S (closed) | 1.41, 94, 113, 41 N |
  | 5 | 1.73, 80, 138, 9 N | 1.61, 82, 122, 3 N | 1.33, 114, 150, 56 N |
- **Mean height (all three) and SD (seed 1).** These are the rows that give way. Seed 1 has half seed 42's mountain cells, which fits its low SD. It does not explain the mean: seed 149 has the most mountain cells of the three and its mean is low as well. The cause of the low mean is not known.
- **Köppen B and polar land, seed 149 (18.7% and 15.0%).** The main cause is where its land lies.
  - Only 19% of its dry land lies at 20-40 degrees, the dry subtropics, against 33% on seed 42 and 31% on seed 1.
  - Its land mean is 11.2 C, against 14.7-14.8 C.
  - 19% of its dry land lies poleward of 60 degrees, against 11% on the other two. By a rough estimate, not a measurement, that extra polar land explains only about 3 of the 13-17 points of B it lacks. Cold land is rarely dry by Köppen, because the dry line is 20 x the temperature.
- **Large-river floor (all three).** Wide floor appears mainly on the straight-sided flats of filled foreland troughs. Seed 149's three largest rivers reach widths of only 4, 2 and 2 cells. River 1 is 3 or more cells wide at a single cell, a confluence. Seeds 42 and 1 each have one large river at 1-2 cells.
- **River cells (seed 1, 9.0%).** This is close to the tuned seed's 9.3%. The cause is not known.
- **Rows watched as thin hold:** iron peaks at 1.91x on seed 42 (limit 2x), and ice on land is 0.3-2.0%.

**Straight edges and straight rivers** have three sources in the model. All were measured on these worlds, and none is changed here. They are fixed on the worlds of [the next section](#straight-edges-and-grid-rivers-fixed).
- **Flats.** The flats lie in sinking troughs, mostly the foreland trough of `plates.foreland` (`terrain/plates.py:783-785`).
  - Of the sinking flats (floor ≥ 0.5, uplift < 0), 95%, 75% and 96% (seeds 42, 1, 149) lie nearest a closing boundary.
  - Of all flats with floor ≥ 0.5, 84%, 59% and 89% have a foreland term above zero. Seed 1's remainder is largely rift grabens.
  - The trough itself has a hard rim: uplift jumps from below 0 to the 15 m/Myr craton floor (`terrain/plates.py:851`).
  - Inferred, not read from the run: the troughs sink a uniform 1,500 m (`terrain/stage2.py:219`, `703-708`). At their rates over the run's 900 Myr, 94% of sinking cells would reach that cap. The worlds do not save the sinking total. The sediment in sinking cells has a median of 1,065-1,264 m.
  - **The visible outline of a flat is not the trough's rim.**
    - Only 0.5-3.7% of outline edges face ground that does not sink, and only 1.2-2.0% cross a bisector.
    - Outline cells lie a median 9-10 cells (about 90 km) inside the rim.
    - On 48-67% of outline edges, the cell outside stands more than 5 m above the flat's own level. On most of the rest it is within 5 m and not quite flat enough (floor share about 0.4).
    - The sinking ground outside the flats is higher (median 40-71 m, against 6-12 m on the flats) and closer to the rim (median 3-4 cells).
  - So the outline is where the low, water-laid fill (`terrain/stage2.py:519-520`) meets the higher, sloping ground inside the same trough.
  - **Not proven:**
    - That this contour runs parallel to the trough's walls, and that this is why the flats look straight-sided. Along each outline the boundary distance spans 200-740 km (p10 to p90), as wide as the flat itself, so the test cannot tell.
    - What builds the higher sloping ground inside the trough.
- **Sector edges across continents.** Every cell takes its boundary's type and strength from its single nearest boundary cell (`terrain/plates.py:681-683`). On the bisector between two boundaries, uplift jumps between neighbouring cells, for example from 15 to 398-479 m/Myr on seed 1 at 9.6 W, 0.1 S (14 neighbour pairs, median step 423). Those lines are 2.3% of dry-land edges but carry 38-44% of all uplift steps over 200 m/Myr.
- **Rivers along the cell lattice.** Each cell drains to its one steepest neighbour (`terrain/flow.py:152-171`). That rule runs in every erosion step (`terrain/stage2.py:673`) and in the final hydrology (`terrain/hydrology.py:344`).
  - On a smooth tilted surface, the same code sends 96% of steps in the same direction as the step before. Paths are dead straight, and up to 30 degrees off the true downslope.
  - On the worlds, 61-66% of main-stem steps keep their bearing, with straight runs up to 49 cells long.

### Straight edges and grid rivers fixed

2026-12-17. Design: `docs/superpowers/specs/2026-12-17-landform-fixes-design.md`. The worlds are
`world_42_f`, `world_1_f` and `world_149_f`, made with the same command as the `_e` worlds above,
which are kept. The `_e` figures in the section above stand as a record.

**Causes.**

- **Straight basins and sliced mountain belts.** Each cell copied the type and strength of its
  one nearest boundary cell. Where that type changes, uplift jumped along a straight line.
  23-40% of the sinking basins' rims lay on such a line, against about 3% of all land edges. This
  settles what the section above left "not proven".
- **Grid rivers.** Water took the steepest of six ways, and the plains are too smooth to turn it.

**Changes.** All are Earth size only. The small planet's arrays are bit-identical to before at
n=16, 32 and 64.

- `plates.influence`: a cell averages all the boundaries near it. Uplift, crust thickness, the
  foreland and the rock map read the averages, and background uplift is added everywhere. At
  n=785, seed 42, steps over 200 m/Myr fell from 0.375% to 0.098% of land edges.
- `flow.crossing_ease`: a fixed random ease of crossing for each pair of neighbours, the same in
  every routing of a world. A spread of 2.0 was chosen on a 256,000-cell run.
- `full_subsidence_m_per_myr` = 20: slow ground sinks less in total. Without it every sinking cell
  dropped 1,500 m, and the first run put 2.1% of starting land more than 100 m under the sea.
- `K` 6.6e-8 to 1.1e-7, since free rivers and blended uplift raise the land. The first run, at
  9.0e-8, had a peak of 11,110 m.
- Seasons read the land within 2,000 km, and cooling with height is 4.06 C per km
  (`scripts/fit_temperature.py`). On real Earth the fit is within 2.6 C for the lowland warmest
  month in each 10-degree band from 50 S to 70 N, and within 1.7 C for the annual mean at every
  height.
- The wetland cutoff is 26.58. Rain stays at 875 mm: the largest river was already under target.
- `share_floor_watered`: the floor with enough water to farm.

**Results.** Rows marked * must hold. **Bold** is a miss. Each cell is old (`_e`) -> new (`_f`).

| measure (target) | 42 | 1 | 149 |
|---|--:|--:|--:|
| steps keeping direction (real 25-35%; aim ≤ 45%) | **67%** -> 40% | **68%** -> 40% | **68%** -> 40% |
| start of ten dead-straight steps (real 0.03-0.15%; aim ≤ 0.5%) | **5.81%** -> 0.21% | **6.13%** -> 0.22% | **5.81%** -> 0.21% |
| path over straight line (real 1.26-1.46; aim ≥ 1.22) | **1.14** -> 1.29 | **1.13** -> 1.30 | **1.13** -> 1.29 |
| highest peak, m (6,000-10,000) * | **10,158** -> **10,334** | 6,812 -> 6,978 | 7,910 -> **10,264** |
| mean land height, m (400-1,000) | **380** -> **378** | **349** -> **350** | **396** -> 400 |
| SD of land heights, m (500-1,000) | 595 -> 571 | **468** -> **445** | 637 -> 631 |
| total river flow, km³/yr (30-60k) * | 56,878 -> 57,146 | 55,640 -> 56,881 | 55,355 -> 56,070 |
| largest river, km³/yr (1,000-10,000) * | 1,057 -> **622** | **754** -> **906** | **625** -> **803** |
| land cells with a river (10-25%) * | **9.3%** -> 11.6% | **9.0%** -> 11.4% | 10.1% -> 12.8% |
| Köppen B (20-40%) | 35.9% -> 36.4% | 32.0% -> 33.8% | **18.7%** -> **18.3%** |
| starting land > 100 m under the sea (≤ 1%) | 0.7% -> 0.2% | 0.4% -> 0.4% | 0.9% -> 0.5% |
| floor of rivers ≥ 1,000 km² (5-8%) * | **4.6%** -> 5.2% | **3.5%** -> **4.0%** | **4.5%** -> 5.3% |
| all valley floor against the tiles (0.75-1.25x) * | 0.97 -> 0.89 | 0.91 -> 0.85 | 0.99 -> 0.94 |
| floor with water, share of dry land | - -> 6.3% | - -> 5.4% | - -> 7.3% |
| median neighbour spread, m (real 20.8) | 25.5 -> 30.5 | 26.9 -> 33.1 | 22.8 -> 27.8 |
| lowland warmest month, 40-50 S, C (real 16.7) | 23.7 -> 21.2 | 22.7 -> 20.7 | 22.0 -> 19.9 |
| lowland warmest month, 60-70 N, C (real 13.2) | 10.8 -> 9.2 | 11.2 -> 8.9 | 11.5 -> 9.8 |
| polar land (Earth 7.8%) | 8.5% -> 10.0% | 8.8% -> 10.5% | 15.0% -> 16.5% |

All rows are from `scripts/check_earth.py`.

### Straight lines in minerals, rock and rain fixed

2026-12-18. The `_f` worlds were reviewed for straight lines in every layer, on flat cube faces
(where a straight line on the globe is straight) and by two measured tests over every cell:
the step between neighbours on a wedge line (their nearest boundary cells lie far apart)
against the same cell's other neighbours, and the cells on the grid's 30 icosahedron edges
against six randomly turned copies of those lines. Scripts and pictures are in
`spikes/straight_lines/`. The new worlds are `world_42_g`, `world_1_g`, `world_149_g` and
`world_pi_g`, made with the same command as the `_f` worlds, which are kept.

**Causes.**

- **Minerals.** `minerals.belts` copied speed, slip, stress, subduction, upper side and plate
  advance from the one nearest boundary cell: the cause of the straight basins, which uplift
  had already lost. On a wedge line mercury stepped 27 times as far as beside it, copper 11-14,
  silver 6-8, lead 3, tin 2, gold 2, iron 1.2-1.5.
- **Rock.** The old plates' subduction and upper side were copied the same way, from the
  nearest cell of an old belt. Inside one old plate, rock changed class 2.5-4.9 times as often
  on those lines as beside them; flint and coal follow rock.
- **Rain.** Moisture left a cell by how its six directions line up with the wind, every side
  counting alike. Where the grid bends, along the edges of the icosahedron, a cell's sides
  differ by half, and what reached such a cell under a uniform wind was up to 1.5% too much or
  too little. Rain carried a one-cell line along all 30 edges, about 0.5% on average and 6%
  at most.

**Changes.** All are Earth size only.

- `plates.blend_boundary`: the average `plates.influence` takes, for any boundary values.
  `minerals.nearby` reads every belt input that way, from the places uplift reads from.
- `fossil.FossilEpoch.collision` and `.arc`: the old belts' two weights, averaged along the
  belt. Rock and minerals read them; the archive stores them as `fossil_collision` and
  `fossil_arc`. The sea-floor rock along sutures is averaged too.
- `ClimateParams.edge_weighted`: moisture, sea warmth and drifting rain leave through each
  side in proportion to its length.

**Results.** On every world: no layer carries a line on the icosahedron edges (rain 1.00-1.22
against 1.30-1.94 before); every mineral steps 0.83-1.05 times as far on a present wedge line
as beside it; rock inside one old plate 0.76-1.11. Rock still changes about 5 times as often
across an old plate boundary as beside it; that is the old belt itself, whose line wanders.
Rows marked * must hold. Each cell is old (`_f`) -> new (`_g`).

| measure (target) | 42 | 1 | 149 | pi |
|---|--:|--:|--:|--:|
| highest peak, m (6,000-10,000) * | 10,334 -> 10,068 | 6,978 -> 8,357 | 10,264 -> 9,324 | 9,266 -> 9,264 |
| mean land height, m (400-1,000) | 378 -> 380 | 350 -> 349 | 400 -> 402 | 383 -> 384 |
| total river flow, km³/yr (30-60k) * | 57,146 -> 57,051 | 56,881 -> 56,750 | 56,070 -> 56,393 | 61,499 -> 60,744 |
| largest river, km³/yr (1,000-10,000) * | 622 -> 880 | 906 -> 916 | 803 -> 702 | 1,409 -> 1,342 |
| land cells with a river (10-25%) * | 11.6% -> 11.6% | 11.4% -> 11.4% | 12.8% -> 12.8% | 12.3% -> 12.3% |
| Köppen B (20-40%) | 36.4% -> 36.4% | 33.8% -> 33.3% | 18.3% -> 17.9% | 26.5% -> 25.7% |
| floor of rivers ≥ 1,000 km² (5-8%) * | 5.2% -> 5.2% | 4.0% -> 4.1% | 5.3% -> 5.2% | 6.3% -> 6.3% |
| polar land (Earth 7.8%) | 10.0% -> 10.0% | 10.5% -> 10.5% | 16.5% -> 16.5% | 17.5% -> 17.5% |
| copper: land above 0.1, against `_v3` | 1.62 -> 0.97 | 2.42 -> 1.26 | 1.18 -> 0.71 | 1.26 -> 0.83 |
| silver: land above 0.1, against `_v3` | 1.56 -> 0.16 | 1.29 -> 0.45 | 2.29 -> 0.23 | 1.52 -> 0.32 |
| lead: land above 0.1, against `_v3` | 0.96 -> 0.73 | 0.96 -> 0.69 | 0.96 -> 0.89 | 0.93 -> 0.66 |
| mercury: land above 0.1, against `_v3` | 1.11 -> 0.68 | 1.21 -> 0.85 | 1.07 -> 0.67 | 1.07 -> 0.87 |
| gold: land above 0.1, against `_v3` | 0.37 -> 0.39 | 0.87 -> 0.97 | 1.24 -> 1.46 | 0.84 -> 0.96 |
| tin: land above 0.1, against `_v3` | 1.04 -> 1.08 | 0.55 -> 0.78 | 1.46 -> 1.39 | 1.05 -> 0.96 |
| iron: land above 0.1, against `_v3` | 1.84 -> 1.89 | 1.19 -> 1.22 | 1.48 -> 1.51 | 1.62 -> 1.64 |

Rain moves everywhere, not only on the seams, since cells' sides are uneven by about 15% across
the whole grid: on land, a tenth of cells lose more than 23% and a tenth gain more than 19%,
against the old weights on the same heights, and the pattern correlates at 0.991. The mineral
rows are the cost: averaging takes the sharp peaks off single cells, and silver, which lived in
them, keeps 0.16-0.45 of the `_v3` coverage.

**Mineral weights retuned for Earth size.** The weights and amounts in `MineralParams` were
tuned on small-planet worlds, and Earth borrowed them. On the `_g` worlds they left bog iron
carrying 57-69% of iron against a target of 40%, low-sulfidation veins 53-57% of silver against
46%, and supergene ore 39-44% of copper against 35%. `scripts/tune_mineral_weights.py --size
earth` now tunes on Earth worlds, and `scale.earth().minerals` has weights and amounts of its
own from the four `_g` worlds. `scripts/rescore_minerals.py` wrote them into those worlds'
resource fields without touching the terrain; scored under the old settings it gives the saved
fields back exactly.

Every type now carries its share within a few points, and each mineral's tonnes c. 1800
average its target over the four worlds (gold, silver, copper, lead and mercury within about
10% on each world; iron, tin and coal from about -17% to +26%). Land at 0.1 or more falls
further, since the shares move weight onto the types spread widest. Against the `_v3` worlds,
silver keeps 0.03-0.25 and copper 0.40-0.69, under `check_earth.py`'s floor of 0.5; iron
1.12-1.60, lead 0.69-0.92, mercury 0.67-0.88. The user chose the shares and tonnes over the
coverage on 2026-12-18: they are what a sim samples by and counts.

### What building it would take

By simulating at 1 km:

1. Make rain differ believably between neighbouring 10 km cells.
2. Choose the slope exponent against real elevation data, and settle the 10 km world at it.
3. Fill or limit the troughs beside mountain belts at Earth size.
4. Tune `K` at 1 km on more landmasses.
5. Run every landmass, and check that the largest fits in memory.

By estimating:

1. Smooth or fix rainfall at Earth radius, so neighbouring cells differ believably.
2. Fit the landform table, and the height spread, on real elevation data cut into 10 km cells.

Either way, compute the shares after the final climate solve, as a step that changes nothing
else, and export one array per class. Leave them out of erosion, rivers and glaciers at first.
Feeding them back, such as ice only on a cell's high ground, would change the worlds and is
separate work.

The shares say how much of a cell is valley floor, not where it is. Rain shadows, and sunny
against shaded slopes, are not modelled either.

## Recommendation

**Use Earth size, the default, for the main world at n=785.** The rain, the land shares and the
temperatures were rebuilt for it, and three seeds were checked against the design's targets
(see [Straight edges and grid rivers fixed](#straight-edges-and-grid-rivers-fixed)). Each cell is about 10 km across, so
valleys and hillsides are not places on the map; the land shares say how much of each cell
they cover instead.

What a world costs: 36 to 37 minutes on 10 threads, close to 10 GB of memory, and a
`world.npz` of about 490 MB.

Use `--size small` only to remake or compare the 100 m-cell worlds. Its files are unchanged.

**Known misses.** These hold on the three checked worlds:

- **The largest river is below target on all three seeds:** 622, 906 and 803 km³/yr, against at
  least 1,000. Total flow is right; the largest basins lie in dry country. The owner accepted
  this rather than change how continents and rain line up.
- **Floodplain on large rivers is thin on seed 1:** the floor of rivers draining 1,000 km² or
  more covers 5.2%, 4.0% and 5.3% of land, against 5–8%.
- **Rivers still follow the grid a little.** 40% of steps keep their direction, against 25–35%
  for real rivers laid on the same grid, and 0.21–0.22% of river cells start ten dead-straight
  steps, against 0.03–0.15%. Before `crossing_spread` these were 67% and about 6%.
- **Plains are a little rough:** the median spread of heights between neighbouring cells is
  28–33 m against 21 m on real land. Freeing the rivers raised it from 23–27 m.
- **Two peaks are a little high:** 10,334 and 10,264 m on seeds 42 and 149, against 10,000.
- **Southern summers are still too warm at 40–50 S:** 19.9–21.2 °C in the warmest month on
  lowland, against 16.7 °C in real data (22.0–23.7 before). 30–40 S is 23.7–25.2 against 23.5.
  The worlds have more land there than the real south, which explains part of it.
- **Northern summers are too cold:** at 60–70 N 8.9–9.8 °C in the warmest month on lowland,
  against 13.2 °C (10.8–11.5 before), because less land lies around them than on Earth. Polar
  land is 10.0–16.5%, against 7.8%.
- **Mean land height is a little low** on seeds 42 and 1: 378 and 350 m against 400–1,000 m. It
  is the first target allowed to give way. Seed 1's spread of land heights, 445 m against at
  least 500, is the second.
- **Seed 149 has too little dry land:** Köppen B is 18.3% of land, against 20–40%. Less of its
  land lies in the dry subtropics, and more near the poles.
- **Rich ore spots vary more than the totals.** Coverage above the 0.1 score is outside 0.5–2x
  of the small planet's for gold on seed 42 (0.37x), copper on seed 1 (2.42x) and silver on seed
  149 (2.29x). Mean scores moved little from the earlier Earth-size worlds: on average gold
  −1.5%, silver +8%.
- **Ore belts and ophiolite still read the single nearest plate boundary,** so their edges can
  be straight, and arc ores can sit a little off the volcanic rock.
- **The spread of heights inside a cell failed its check** on 20 real tiles held back from the
  fit: 33.8% typical error, against a 30% limit. The owner accepted it.
- **Valley floor does not read river flow.** Floors are sized by drainage area alone, so
  23–30% of floor area belongs to a river under 1 m³/s, 76–78% in true desert (Köppen BW).
  `field_share_floor_watered` is the part with water.

The first experiment's advice, to stay at 100 m cells and use Earth radius only for
whole-planet maps, was written before this work and no longer applies.

## Limits of this evidence

- **The Earth-size settings were checked on three seeds** (42, 1 and 149), all with one command
  line (`--preset continents` and the bigger-landmass flags). No other preset is measured here at
  Earth size. The points below are about the first experiment.
- **One seed**, with the default `earth` preset. How much these numbers vary between seeds at
  Earth radius is unknown.
- **Not fully settled.** The retuned worlds still moved by about 32 m on average in the last
  pass, so heights are approximate.
- **Small grids mislead here.** At n=96, changing only the radius appeared to raise peaks from
  354 m to 1,196 m. At n=785 they fell slightly. Judge at n=785.
- **The within-cell estimates were tested on one small world.** They show the methods can
  recover shares the generator itself produced, not that the shares match real land. The trial
  scripts are not in the repo.
- **The 1 km pilot is four landmasses from two versions of one seed's world,** and each set
  of percentages comes from one landmass. Climate was fixed rather than updated as the land
  eroded, and ice was not run.
- **No real elevation data was used** for either.
- **Three code versions are mixed.** The four worlds, the estimates and the first pilot's
  10 km world predate `7a02fb0`, which changed how lakes erode and the Köppen dry-summer test.
  The first pilot itself ran on code after it, except the 500 m run. The rerun used `98bc7d6`.
- **The trials behind "Why the plains were flat"** with even rain and with deposition were
  scratch scripts and are not in the repo.
- **Earth and Amazon figures** are round reference values, not measured for this document.
- **To repeat it,** run [spikes/earth_radius.py](spikes/earth_radius.py): about half an hour per
  world, or `--rain-check` for the rainfall table. It is a tidied copy of the script that made
  these numbers.
  [spikes/region_1km.py](spikes/region_1km.py) repeats the rerun's pilot, at `n` = 2 by default
  and with `--exponent 1 --K 5.5e-6` for the other columns. Its first run at each exponent takes
  about 25 minutes, to generate that 10 km world.
