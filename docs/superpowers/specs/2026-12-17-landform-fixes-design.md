# Straight edges, grid rivers and eight smaller fixes: design

Approved by the owner on 2026-12-17. Earth size only: the small planet stays bit-identical.

## Goals

- No straight-sided basins and no mountain belts cut into slices.
- Rivers that wander on the 10 km grid as real rivers do on the same grid.
- The eight open decisions of the Earth-scale work settled (Part 4).

Not goals: redesigning plates, splitting flow between cells, changing the ore model, chasing
the largest-river target. The last is measured on the first full run and taken to the owner
before anything is tuned around it.

Limits: no run over 2 hours; never overwrite a world in `C:\Projects\Data`; BotWorld5 is
read-only; push and merge only when asked.

## Part 1. Uplift

**Cause (proven on seed 42).** Each cell copies the type and strength of its one nearest
boundary cell. Where that type changes (closing, opening, sliding), uplift jumps along a
straight line. Between 23% and 40% of the sinking basins' rims lie on such a jump, against
about 3% of all land edges, and the maps show these are the straight sides.

**Fix.** A cell reads every boundary near it, weighted by `exp(-(d_b - d_min) / range)` with
`range = 30 km + 0.3 d_min`. Closing (as collision, arc and load), opening and sliding are
averaged apart, each boundary counting the cell's plate as upper or lower for itself. The
distance profiles stay as they are. The place a cell reads from wanders by noise (150 km,
fading to 0 at the boundary itself). The background uplift is added everywhere rather than
applied as a minimum; with a minimum, sinking land triples. Crust thickness and the rock map
read the same averages.

**Test result, uplift only, seed 42:** steps over 200 m/Myr fall from 0.393% to 0.10% of
land edges; mean uplift 76.9 to 82.9 m/Myr; sinking land 5.2% to 3.3%.

Considered: only roughening the edges (jumps stay); a coarser plate model (bigger change).

## Part 2. Rivers

**Cause.** Water takes the steepest of six ways, and the plains are too smooth to turn it.

**Fix.** Each pair of neighbouring cells has a fixed random ease of crossing, lognormal and
the same both ways, standing for passes and gorges too small to map. A cell drains to the
lower neighbour with the greatest slope x ease. The ease is drawn once from the world's seed
and used by every routing of that world, so channels settle.

| on the model's grid | real rivers | worlds now | aim |
|---|---|---|---|
| steps keeping direction | 25-35% | 67% | 45% or less |
| start of a 10-cell dead-straight reach | 0.03-0.15% | 5.5% | 0.5% or less |
| path over straight line, 10 cells | 1.26-1.46 | 1.14 | 1.22 or more |

Considered: flow split over several cells (rewrites erosion, lakes and rivers); rock hardness
noise (tested: barely helps).

Erosion strength `K` is retuned, because rivers that wander stand higher.

## Part 3. Temperature

- Seasons also depend on the share of land within about 2,000 km (a Gaussian), so small
  southern lands surrounded by sea swing less.
- Cooling with height becomes 4.0 C per km, what the CRU data fits, also inside cells.
- Refit on CRU with the model's own code. Aims: lowland warmest month within 2.5 C in every
  10-degree band from 50 S to 70 N holding enough land; annual error within 2 C in every
  height band; the sea's yearly swing unchanged.

## Part 4. The eight decisions

| decision | change |
|---|---|
| R18 floor ignores flow | Keep the floor. Add `share_floor_watered`: the part of the floor with enough water. A floor needs half its potential evaporation (below that the UN index calls land semi-arid); what rain does not give must come from 10% of its river's flow. Lakeshore counts as watered. |
| R25 rain 875 mm | Back to 800 mm if the largest river still holds; else the owner decides |
| R22/R26 southern summers | Part 3 |
| R24 cooling with height | Part 3 |
| R28 default grid | `--n` defaults to 785 at Earth size, 256 at small size |
| R20 large-river floor | Keep the row measured as on real land; drop the `floor_river` one |
| R29 soil | Solved by the remade worlds |
| R30 leftovers | Small-planet guard compares every array exactly; height spread worked out once; the long README line wrapped |

## Part 5. Worlds

New worlds `world_42_f`, `world_1_f`, `world_149_f`. Seed 42 is tuned first, then the others
are made. The checks of `scripts/check_earth.py` run on all three, plus the river table above.
