# Earth-scale terrain with land shares inside each cell (design)

Status: approved by the owner, 2026-12-15. Built on branch `claude/cell-size-earth-radius-8e338b`, 2026-12-15 to
2026-12-17. The text is left as approved. A dated note under "Valley floor" records where the build reverses it; how
the built worlds measure against these targets is in earth-radius.md, "Three Earth-size worlds".

It replaces Part 1, and the land-share half of Part 2, of BotWorld5's
`2026-12-13-earth-terrain-land-shares-design.md`. That was approved before the owner decided that Terrain itself
should move to Earth scale, and the owner has said any design may be updated.

## Why

The sim (BotWorld5) is moving to Earth scale. Terrain still builds a planet of 65 km radius with 100 m cells, which the
sim reads as cells 9.8 km wide. The heights, rivers and climate belong to the small planet.

At Earth size a cell covers 82.8 km², too coarse to show a river valley. So each cell also has to say what is inside it.
The owner's uses for that, in order:

1. people concentrating in river valleys;
2. farm yield from a cell;
3. travel cost across a cell.

## The owner's decisions

- Terrain is generated at Earth scale.
- The cell count stays the same (n=785, 6,162,252 cells). Detail comes from statistics inside each cell.
- Terrain computes those statistics.
- Worlds should be as Earth-like as possible.
- No single run longer than 2 hours.

Everything else is a proposal.

## Goals

1. Heights, rivers, rain and climate that fit an Earth-sized planet.
2. Every land cell says how much of it is valley floor, gentle, steep, and too cold for trees.
3. Great rivers make broad, connected floodplains; small streams make narrow valleys.
4. Every cell gives its spread of heights and its mix of climate zones.
5. A world takes about an hour on this computer, and never more than two.

## Non-goals

- A map of where things lie inside a cell. Shares are amounts, not places.
- Crop, population or travel-speed rules. Those stay in the sim.
- Feeding the shares back into erosion, rain or ice.
- Any change to BotWorld5. What it would need is listed at the end.

## Anti-goals

It would be a failure if:

- small-planet worlds stopped reproducing exactly;
- shares were tuned until the sim's population targets came out, instead of being checked against real land;
- a safety check was switched off to get a world through.

## Approaches for the shares

| | What it is | Trade-off |
|---|---|---|
| **A. Formulas fitted to real land (recommended)** | Floor width from river flow, height spread from neighbouring cells, fitted on real elevation maps | Adds little run time. Valleys are statistical, not simulated |
| B. Simulate all land at 1 km, then count | Erode about 178 million cells and sum them into 10 km cells | Real valley networks. Hours per world, a new solver, and still too coarse for most floors |
| C. Use the 1 km runs to fit the formulas | B on a few landmasses, A everywhere | Teaches the formulas the model's land instead of real land |

### Would a Rust port make B practical?

It could bring B within the 2-hour limit, but the language is not the main obstacle.

- **The slow loops are already compiled,** by Numba. Rust alone would gain little.
- **They barely use more than one core.** On 738,000 cells, 60 erosion steps took 8.6 s on 1 thread, 8.0 s on 4 and
  10.3 s on 20. The flow ordering and the river solve are serial. Running separate landmasses or river basins side by
  side is the real gain, and could be done in either language.
- **Fewer steps help.** Shares at 200 steps were close to a 1,200-step run (average floor error 2.5 points of a cell's
  area, against 1.3 points at 600).
- **Starting from the eroded 10 km surface did not help.** It settled into different valleys.
- **Memory needs a different layout.** Today's code stores every cell's neighbours. The largest landmass in the first
  test world, about 88 million cells, would probably not fit in this computer's 31 GB. Regular hexagons need no stored
  neighbours, which would fix that.

| all land at 1 km, erosion only | hours per world |
|---|---|
| today's code, 600 steps | 7–15 |
| today's code, 200 steps | 2.5–5 |
| rewritten to use 10 cores, 200 steps | 0.5–2 (a guess, not measured) |

**The deciding point is accuracy, not speed.** A typical cell's own stream carries about 1 m³/s, and its floor is
probably a few hundred metres wide. A 1 km cell cannot show that. B would still need A's width rule, fitted to the same
real maps. B is better at the shape of valley networks and at height spread.

So: build A, with fields that do not depend on how they were computed. If A fails its checks on height spread or
floodplain shape, B can replace that part without changing the file or the sim.

## Part 1: Earth size as the main setting

- **`--size earth|small`** on `scripts/generate_world.py`, with `earth` the default. The name avoids `--preset earth`,
  which sets the shape of the continents.
- **`small` gives today's contents exactly,** including file format 2 and the recorded parameters. Both files list
  every setting, so new settings (rain drift, mean rain) are left out of a small world's record. Existing commands need
  `--size small` added.
- **One place for the values.** A new `terrain/scale.py` returns the full set of stage parameters for each size. Stage
  defaults stay at small-planet values, so existing tests keep their meaning.
- **Every stage has to receive its values.** Several calls use the defaults today: the lakes inside the erosion loop
  (`coupled.run` takes no hydrology settings), and the lake, river and ice calls in `generate_world.py`. The saved Earth
  worlds were therefore eroded with a 0.04 km² minimum lake instead of 400 km².
- **Starting values** are the 19 in `spikes/earth_radius.py`, except where this design changes them. `max_amplitude_m`
  is only for drawing and stays untested.
- **Earth size is tuned and judged at n=785 only.** Smaller grids have larger cells and mislead. They are for tests.

**Hidden small-planet numbers.** Some rules compare a cell's slope, area, uplift or river width with a fixed cutoff. All of these get checked, and each is rescaled, moved to the new shares, or recorded as fine:

- `soil.classify` (thin soil at slope 0.25): use the steep share instead;
- `hydrology.salt_flat` and `wetness_index`, and the wetland cutoff;
- `flow.route`'s 0.5 km slope baseline, and the drainage threshold in the metrics;
- `minerals`: slope, rivers and distances, and two uplift cutoffs. `coal_max_uplift` (10 m/Myr) is below the Earth-size
  minimum of 20, so some coal would vanish. `old_belt_max_uplift` (30) was set as 0.3 of a ceiling that rises from 100 to
  1,200;
- `biomes.RIPARIAN_WIDTH_M` (2 m): the narrowest Earth-size river is about 29 m wide, so every river cell in dry country
  and all its neighbours would turn riparian. Use the floor share instead;
- `climate.river_runoff_mm`, which should be the world's own mean runoff.

Minerals pass if each resource covers between half and twice the share of land it covers on the small planet with the
same seed and settings. Rescaling a cutoff to the new planet is a unit fix and belongs here. If a resource still falls
outside that range, report it with the cause and do not retune its weights here.

## Part 2: rain

Rain comes first because floor width depends on river flow. Three faults were measured on one saved world (seed 42,
slope exponent 2), changing only the rain step:

| | now | Earth lift value | + rain spread over two rings | + mean set to 800 mm |
|---|--:|--:|--:|--:|
| neighbours whose rain differs 2× or more | 55% | 42% | 2.9% | 2.9% |
| mean land rain, mm | 2,135 | 1,449 | 1,069 | 800 |
| wettest 1% of land gets at least, mm | 19,732 | 15,747 | 7,965 | 5,963 |
| total river flow, km³/yr (Earth: about 40,000) | 243,838 | 139,332 | 80,288 | 50,827 |
| largest river, km³/yr (Earth: about 6,600) | about 17,000 | 10,936 | 5,991 | 3,206 |

The changes, for Earth size only:

1. **Rain lost per metre of climb:** `orographic_coeff` from 0.004 to 0.0004. The old value was tuned where relief is
   about a tenth of Earth's. Water in real air thins out over roughly 2.5 km of height, which is 0.0004 per metre.
2. **Rain drifts downwind before it lands.** Today all the rain from a climb falls in the cell where the air rises. Real
   rain forms and falls over roughly 10–30 km, one to three cells. The water wrung out by a climb is carried on along
   the same wind weights and falls out over a set distance, starting at 20 km. The test above spread rain equally in
   all directions, after the solve, so the real version has to be measured again.
3. **The anchor becomes the mean,** 800 mm over land, instead of a median of 600 mm. The model's wettest 5% of land
   takes far more than Earth's share, so fixing the median inflates the total.

**If neighbours still jump,** the builder may add sideways spreading and move the drift distance between 10 and 30 km. If
that is not enough, stop for the owner before tuning erosion.

**Dry climates are the risk.** The old code chose a 600 mm median because it gave the right share of dry climate. A rough
check, smoothing the saved rain to an 800 mm mean, gave 37% of land dry, against 30% on Earth. So the mean may move
between 800 and 1,000 mm, as long as total river flow stays in range.

The rainfall check (`MIN_ANCHOR_RATIO`, 0.03) stays and is never waived. It used to fail on the first solve. On the
present generator that solve passes, at 0.068, and with the Earth lift value at 0.209.

These tests did not let erosion react to the new rain, so heights will move too.

## Part 3: erosion

- **Slope exponent 2, with `m` = 0.9.** At exponent 1 mean land height was 57 m; at 2 it was 412 m, and plains gained
  real relief. Starting `K` is 1.14e-8.
- **Deposition on.** With it off, troughs beside mountain belts sink to about −1,300 m and 6.3% of the land goes under.
  Start at `G` = 0.5, the small planet's value. It has not been tried at Earth size or with exponent 2, and `K` will
  probably have to rise with it. Test this on its own before tuning anything else.
- **If deposition does not fill the troughs,** lower the sinking limit (`max_subsidence_m`) instead.
- **Run until settled.** The exponent-2 world still moved 94 m on average in its last pass of 200 steps. Keep 200 steps a
  pass, run at least 3 and up to 6, and stop once a pass changes heights by under 40 m on average. If 6 passes would take
  a world past 2 hours, use fewer and report how far it still was from settling.

**What tuning may change:** `K`, `G`, `u_max_m_per_myr`, `craton_floor_m_per_myr`, belt width, the five crust values and
`max_subsidence_m`, plus the rain settings within the ranges in Part 2. Anything else needs a stated reason.

## Part 4: the shares

A new step, `terrain/shares.py`, runs after the final climate, rivers and lakes. It changes no existing field except
soil. It covers land cells that are not lake; all its fields are 0 elsewhere.

### Four kinds of land

They are worked out in this order and always add up to the whole cell:

| kind | what it is |
|---|---|
| **floor** | low, flat ground beside a river, stream or lake |
| **cold** | other ground whose warmest month averages below 10 °C, the usual tree-line rule |
| **gentle** | the rest, where it is flat enough to plough |
| **steep** | the rest |

- **"Cold" replaces the earlier design's "high ground".** That meant "too cold for crops", which is a sim rule. It also
  covers lowland tundra, which "high" would misname.
- Floor in a cold cell stays floor. The sim can tell from its height and the cell's temperature.
- The slope that divides gentle from steep is 8.5° (15%), measured over about 90 m.

### Valley floor

1. **Width** is a power of river flow, made narrower where the surroundings are steep. Flow is used, not drainage area,
   so a river keeps its floor across a desert. The smallest stream counted is a cell's own, about 83 km² of land.

   *Note, 2026-12-17: built the other way round. Floors are sized by drainage area alone and read no flow
   (`floor_by = "area"` in `terrain/share_rules.json`). Fitted on real tiles and left out tile by tile, flow alone put
   22.7% of the area in the wrong kind against 20.5% for area, and its power fell to about 0.05, nearly flat. Given the
   larger of flow and a least flow × area, the fit put the least flow at 0.86 m³/s per km², above any real river's
   runoff, so flow never bound and the form was area again. The floodplain measure is itself area-based, so this may be
   partly circular (Tasks 10 and 10b; earth-radius.md, "Share rules refitted on 32 tiles"). The cost: a desert river
   keeps its floor whether or not it carries water. On the three checked worlds 29–35% of floor area belongs to a river
   under 1 m³/s, 78–84% in true desert (Köppen BW). A reader that wants watered floor checks the flow at
   `field_floor_river`.*
2. **Share** is width × river length in the cell ÷ cell area. Every cell has some flow, so small streams are included.
3. **A floor too wide for its cell spills** into neighbouring land, nearest first, as far as the width reaches. It only
   covers ground close to the river's height, and never water. This is what makes broad plains.
4. **Lakeshores** get a strip of floor.
5. **Where two floors meet** in a cell, the one from the larger river counts first, and the total stops at the whole
   cell.

Each floor also records which river it belongs to. The sim can then tell a great river's floodplain, which can be
irrigated, from a brook's.

### Heights inside a cell

The cell's ground outside the floor is split into four bands of equal area, each with a mean height. The spread comes
from the height differences to neighbouring cells, using a fitted profile. The bands average back to the cell's own
height once the floor is included.

### Climate zones inside a cell

Up to three Köppen zones and their shares. The cell's climate is varied by height (6.5 °C per km) and by rain (the
spread between it and its neighbours), and the existing Köppen rules run on each combination. This method put 80% of
mixed ground in the right zone on 1 km test blocks and 78% on 3 km ones, against 65% and 59% for one zone per cell.

### Travel

Terrain supplies facts, and the sim turns them into time:

- **Along a valley:** a cell and the cell it drains to share a river, so the route between them can follow the floor.
  Floor width and floor height give its width and gradient.
- **Across the grain:** the height bands and steep share say how much climbing there is.

### Fitting the rules to real land

The rules are fitted to real maps, not chosen by eye. Two free sources are needed:

- **Elevation:** about 12 one-degree tiles of the
  [Copernicus 30 m map](https://registry.opendata.aws/copernicus-dem/), covering plains, hills, high mountains, deserts
  and large floodplains.
- **River flow:** [HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers), because a large river enters a tile
  from outside and the tile alone cannot say how much water it carries.

**Both downloads need the owner's permission at the time,** with the exact list and sizes.

Method:

1. Average the 30 m heights to about 90 m. Mark true floor as ground low above its nearest river, with the height
   allowance growing with flow as in published floodplain maps, and no steeper than 2°.
2. Cut the tiles into cell-sized hexagons and measure the true shares and height spread.
3. Fit using only what Terrain knows: cell-average heights, neighbours, and flow.
4. Fit on 8 tiles and check on the other 4, keeping plains and mountains in both groups.

The check passes if, on tiles it has not seen, the rules put less of the area in the wrong kind than assuming the
average mix everywhere does, by at least a third. Two more must pass on the same tiles: the spread of heights inside a
cell is right within 30% for the typical cell, and total floor is right within a quarter. "Cold" is left out of the score,
because the maps have no temperature. The script and fitted numbers are committed; the maps are not.

**A failed check stops the work for the owner.** Simulating at 1 km (B) is then one option, not an automatic next step.

**A fit only carries over if the model's land resembles real land at 10 km.** So the height differences between
neighbouring cells, in plains and in mountains, are compared between Terrain and the tiles. If the typical difference is
out by more than half, that also stops for the owner, because more erosion tuning may be the better answer.

## Part 5: what the file gains

Earth-size worlds are file format 3: everything in format 2, plus these.

| field | type | meaning |
|---|---|---|
| `share_floor`, `share_gentle`, `share_steep`, `share_cold` | u16 each | parts of 65,535, adding up to exactly 65,535 on land that is not lake |
| `floor_width_m` | f32 | full width of the floor along this cell's own river, before any spilling |
| `floor_height_m` | f32 | height of the floor |
| `floor_river` | i32 | the cell whose river made the largest part of this floor; −1 if none |
| `band_height_m` | f32 × 4 | mean height of each band, lowest first |
| `zone_code`, `zone_share` | i8 × 3, u8 × 3 | Köppen zones, largest first; shares add up to 255 |

The manifest records the size, the fitted numbers and the share totals. This adds roughly 280 MB before compression.

**Soil** stays one class per cell and describes the ground outside the floor. Floor counts as alluvium.

## Targets

On seeds 1, 42 and 149, at n=785, with the settings the current `_v3` worlds use: `--preset continents
--target-land-fraction 0.35 --continental-fraction 0.39 --crust-frequency 1.1`. Those worlds are the small-planet
baseline for land share and minerals. "Now" is the saved exponent-2 world, which is seed 42 with the `earth` preset, so
it is not a like-for-like start.

| measure | now | target | Earth, about |
|---|--:|--:|--:|
| highest peak, m | 9,043 | 6,000–10,000 | 8,849 |
| mean land height, m | 412 | 400–1,000 | 800 |
| spread of land heights (SD), m | 561 | 500–1,000 | 800 |
| total river flow, km³/yr | 246,877 | 30,000–60,000 | 40,000 |
| largest river, km³/yr | 17,029 | 1,000–10,000 | 6,600 |
| land cells with a river | 24.5% | 10–25% | — |
| neighbours whose rain differs 2× or more | 55% | at most 5% | not measured |
| wettest 1% of land gets at least, mm | 20,194 | at most 7,000 | not measured |
| dry climates (Köppen B), share of land | not measured | 20–40% | 30% |
| starting land more than 100 m below the sea | 6.3% | at most 1% | — |
| land share, against the small planet's | — | within 3 points | — |
| floor of rivers draining 1,000 km² or more, share of land | — | 5–8% | 6.6% |
| all valley floor, share of land | — | within a quarter of the fitted tiles, like for like | from the tiles |
| rainfall check | passes | passes | — |
| run time | 24 min to the rivers step | about 60 min, never over 120 | — |

The 6.6% is from [SHIFT (2024)](https://essd.copernicus.org/articles/16/3873/2024/), a global floodplain map built on rivers
draining at least 1,000 km². The earlier design quoted 5.5% from its preprint. "Like for like" means comparing cells with
similar relief and river flow, because the tiles are not an average sample of Earth.

Also, on all three worlds:

- most mountain cells have some floor, and few are more than a fifth floor;
- the largest rivers have connected floodplains several cells wide somewhere along their course.

**If targets conflict,** mean height gives way first, then the spread of heights, then the dry-climate share. Peaks,
rivers, rain and floor hold.

**The fitted floor rule is never bent to hit a target.** If floor is wrong, the river flow or the relief is wrong, and
those are what get tuned.

**Limits on tuning:** on seed 42, one baseline run and one deposition test, then at most 6 tuning runs. Then seeds 1 and
149 once each. If targets are still missed, record the best setting and stop for the owner.

## Order of work

Each step ends with something that can be checked:

1. `scale.py` and `--size`, with the small planet proven unchanged.
2. Rain: the three changes, checked on the saved world.
3. Erosion: deposition on its own, then tuning to the targets.
4. Real maps (after permission): fit and check the rules.
5. Shares, export and the check against targets on three seeds.
6. README, `earth-radius.md`, and a viewer layer for each share.

Steps 1–3 and step 4 do not depend on each other.

## Tests

- `--size small` gives files with identical contents, fields and recorded settings, to the commit before this work, at a
  small n.
- Shares add up to exactly 65,535 on every land cell that is not lake, and zone shares to 255.
- Each band is at least as high as the one before it, and bands and floor average back to the cell's height.
- More flow never gives a narrower floor, all else equal.
- Spilled floor never enters water and never climbs past its height limit.
- A river crossing a desert keeps its floor; the same cell without the river has only a trace.
- Drifting rain neither creates nor loses water.
- Drift over zero distance equals today's rain.
- The same seed gives the same file twice.

## What BotWorld5 would need

For that project to plan; nothing here changes it:

- read format 3 and drop its own share calculations;
- use real kilometres, 6,371 km radius and 82.8 km² a cell, instead of the 649 km planet and 96.3 km²;
- decide "too cold for crops" from the height bands;
- treat floor as irrigable when the flow at its `floor_river` is large enough;
- give travel a valley route between a cell and the one it drains to;
- settle `move_farm_bonus`, since valleys will not draw people who cannot see the better harvest. The owner has this
  planned.

## Left to the builder

- The form of the width, spread and spill rules, within the checks above.
- How rain drift is added to the solver.
- The number of rain levels used for climate zones.
- Which 12 tiles, subject to the owner's permission.

## Limits of the evidence

- The rain and timing figures come from one seed, and from scratch scripts that are not in the repo.
- The 1 km timings come from one landmass of 367,000 land cells, scaled up in proportion.
- Deposition, exponent 2 and the new rain have never been run together.
- Earth figures are round reference values.
