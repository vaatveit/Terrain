# Terrain

A batch world generator on a sphere. Nine stages — tectonics, landscape evolution, climate,
glaciation, hydrology, biomes — producing a georeferenced elevation model and its climate.

**It makes planets of two sizes.** The default is **Earth size**: radius 6,371 km, with cells
about 9.8 km apart at n=785. Each land cell of an Earth-size world, lakes aside, also says
what share of it is valley floor, gentle slope, steep ground and cold ground, how wide its
valley floor is, how high its ground runs and which climates it holds (file format 3). The other size is the **small
planet**, `--size small`: cells 100 m apart, so the radius follows `n` (64.9 km at n=785). Every
stage default was first tuned on it, and its files have not changed (format 2).

The design rationale, the measurements behind every parameter, and an honest record of what
does and does not reproduce real terrain are in **[terrain-algorithms.md](terrain-algorithms.md)**.
This file is the operational reference: how to run it, what every knob does, and what comes out.

**[pipeline-review.html](pipeline-review.html)** is a third view and the one to open first if
you are new to the code: a stage-by-stage walk through what each operator does, with every
tuned constant listed at the point it acts and sorted into the cell-scale / world-scale /
vertical classes the rescale turns on. It ends with the findings from the review that produced
it — including two bugs it found, and two claims of its own that measurement later corrected.
Self-contained HTML; open it from a clone, no build step. (A hosted copy exists but is private
to the author's account, so the file in the repo is the canonical one.)

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install numpy numba scipy rasterio matplotlib pytest pyshp
```

Generate an Earth-size world. This is the command the three checked Earth-size worlds were
made with; it takes about 40 minutes and nearly 10 GB of memory (see
[Resolution and runtime](#resolution-and-runtime)):

```bash
.venv\Scripts\python.exe scripts\generate_world.py --n 785 --seed 42 --preset continents --target-land-fraction 0.35 --continental-fraction 0.39 --crust-frequency 1.1 --out data/world_42_f
```

Or a quick small-planet world:

```bash
.venv\Scripts\python.exe scripts\generate_world.py --n 256 --seed 1 --size small --out data/world01
```

The first line the script prints says which size it is making.

Render it from the exported rasters:

```bash
.venv\Scripts\python.exe scripts\render_world.py data/world01
```

Or compare two worlds side by side on 3D globes in the browser:

```bash
.venv\Scripts\python.exe scripts\view_worlds.py C:\Projects\Data\world_42_f C:\Projects\Data\world_42_v3
```

Both worlds are optional. The page's two pickers list every world in `data/` and in the
sibling `C:\Projects\Data` folder, grouped by folder (`--data-dir` adds more folders). The
globes draw the real Goldberg cells (the same approach as BotWorld2's globe viewer), with
these features:

- **Linked views.** Both globes share one camera until you untick *link views*.
- **Colour modes.** Elevation, Köppen, biome, temperature, precipitation, discharge, uplift,
  plates, landmasses (the ten largest, each in its own colour) and rock.
- **Land shares.** *Valley floor*, *gentle*, *steep* and *cold* colour each land cell by that
  share of it, from 0 to 100%. Only Earth-size worlds (format 3) have them. A small-planet
  world shows its land hatched grey in these modes, and the four buttons are greyed out while
  no loaded world has shares. River cells are drawn as rivers on top; untick *rivers* to see
  their shares.
- **Shared colour scale.** Each mode's range is the union of the two worlds', so a colour
  means the same value on both globes.
- **Stats strip.** Above each globe: land fraction, landmasses holding at least 5% of land,
  peak, plates, belt width and Hack's *h*. The higher value of a comparable pair is shown
  in green.
- **Hover.** Hovering either globe reads that cell off both worlds and rings it on both. The
  readout includes the four land shares and the floor width; a small-planet world reads
  "n/a (format 2)" there. When both worlds are on one grid, an *A − B* column shows the
  differences in elevation, temperature, uplift and the shares, and the precipitation ratio.
- **Difference mode.** Tick *A − B* to recolour globe B as A − B, still drawn on B's relief,
  with globe A left as the reference.
  - Elevation, temperature and uplift use a diverging scale: red where A is higher, blue
    where B is.
  - Precipitation and discharge use log₂(A / B).
  - The scale saturates at the 98th percentile of the difference, so a few extreme cells
    don't wash out the rest.
  - Köppen, biome, plates and rock mark the cells whose class differs.
  - The land shares use the diverging scale too, in percentage points of the cell.
  - Landmasses shows the coastline change: land in A only (orange), B only (blue) or both.
  - Difference mode needs both worlds on the same grid (same `n`), where a cell id is the
    same place. It is most useful for one seed run with different settings, such as
    `--preset continents` against `earth`.

The first view of a world exports it to `data/viewer_cache/`, which is git-ignored, and
nothing is ever written next to the world itself. This takes a few seconds at n=256 and
under a minute at n=785. An n=785 world's cache is about 0.4 GB (0.52 GB at Earth size, which
adds the shares), plus 0.26 GB of geometry shared by every world on that grid. A cache is
rebuilt when its `world.npz` changes.

Both sizes run side by side. Two n=785 worlds load in about 10 s on an RTX 4080. Hovering
compares cells only between worlds on the same grid; a world on another grid shows
"other grid".

`--port` sets the port (default 8765). If the port is taken (say, by a viewer that's already
running), the script stops and says so rather than sharing it. `--no-browser` skips opening
a tab. three.js loads from a CDN, so the page needs a network
connection.

Run the tests:

```bash
.venv\Scripts\python.exe -m pytest tests -q
```

### Resolution and runtime

`--n` is the geodesic grid frequency; the grid has `10n²+2` cells. Production is **n=785**,
which is what "4096 cells around the equator" works out to. `--size` picks the planet:

| `--size` | radius | cells apart at n=785 | area of a cell |
|---|---|---|---|
| `earth` (default) | 6,371 km, at every `n` | 9.81 km | about 82.8 km² |
| `small` | follows `n`: 64.9 km at n=785 | 100 m, at every `n` | 0.0086 km² |

At Earth size a lower `n` gives the same planet with coarser cells. On the small planet it
gives a smaller planet with the same cells. **Earth size is fitted and checked at n=785
only:** the land-share rules are fitted to 9.81 km cells, so at any other `n` (the default 256
gives 30 km cells) the run prints a warning, and nothing is known of how good the world is.

**On the small planet, cell size is fixed, not the radius.** Every grid it builds —
production or test fixture — has **100 m cells**, and the radius follows from `n`
(`radius_for_cell_km`). Lower `n` therefore gives a *smaller sample of the same world*, not
a coarser version of it, so every tuned length scale keeps its meaning at every resolution.

| n | cells | radius | surface | cell |
|---|---|---|---|---|
| 128 | 163,842 | 10.6 km | 1,409 km² | 100 m |
| 384 | 1,474,562 | 31.8 km | 12,676 km² | 100 m |
| 785 | 6,162,252 | 64.9 km | 52,973 km² | 100 m |

Three specs were asked of the small planet's production grid — 100 m cells, 4096 cells around the equator,
and `R = 65.19 km` — and the 12 pentagons mean they cannot all hold at once. Measured,
`n × mean angular spacing` converges to 1.209055, so holding the radius exact gives 100.40 m
cells and holding cell size exact gives 4080 equatorial cells. **Cell size wins**, because it
is what every length scale below is denominated against. The 0.4% is immaterial to results.

Why 100 m at all: at the old 9.77 km cells every land cell already carried more drainage
area (82.7 km²) than a real channel head needs (0.01–1 km²), so there was no hillslope
domain and `D` acted as a numerical smoother. See **[Cell size](#cell-size)** below.

The grid is cached to `data/grid_n<N>_r<R>m.npz` on first build (34 s and 650 MB at n=785)
and reused. The radius is in the filename because a grid cached before the rescale has the
same `n` and a 98× larger sphere, and would otherwise be loaded silently. Earth size reads
the same file and stretches it to Earth's radius; it saves no second file.

**Run time and memory at n=785.** Erosion is most of the time.

| size | run | time | peak memory | `world.npz` |
|---|---|---|---|---|
| Earth | seeds 42, 1 and 149, 10 threads | 36 to 37 minutes | 9.83 GB on earlier worlds | about 490 MB |
| small | six runs, every core | 24 to 34 minutes | up to 5.7 GB | about 380 to 410 MB |

An Earth-size run does at least `--passes` erosion passes, then goes on until a pass moves land
by under 40 m on average, up to 6 passes. A small-planet run does exactly `--passes`.

### Command-line options

| flag | default | meaning |
|---|---|---|
| `--n` | 785 | grid frequency; the default is 256 with `--size small` |
| `--size` | `earth` | planet size: `earth` (radius 6,371 km) or `small` (100 m cells). The first line printed says which |
| `--seed` | 1 | world seed; same seed gives the same world on any machine |
| `--steps` | 600 | erosion timesteps, split across the first `--passes` passes; any further pass at Earth size is as long |
| `--passes` | 3 | climate–erosion coupling passes; at Earth size the least, not the exact number |
| `--out` | `data/world_n<N>_s<S>_earth`, or `data/world_n<N>_s<S>` with `--size small` | output directory |
| `--no-glacial` | off | skip stage 5 |
| `--export-monthly` | off | also store the twelve monthly rows of temperature and rainfall, which `load_native` otherwise rebuilds; about 0.6 GB more at n=785 |
| `--preset` | `earth` | named world shape: `earth` (the dataclass defaults) or `continents` (below). Any world-shape flag passed explicitly overrides it |
| `--target-land-fraction` | 0.29 | share of the globe above sea level |
| `--continental-fraction` | 0.40 | share of surface that is continental crust |
| `--crust-frequency` | 0.7 | continent size; higher = more, smaller continents |
| `--crust-octaves` | 3 | continent outline detail; fewer = fewer offshore islands |
| `--plate-count` | 18 | tectonic plates; more = more mountain-building boundaries across land |
| `--plate-separation-deg` | 18.0 | minimum plate-seed spacing; scales as `18·√(18/count)` unless given |
| `--belt-width` | 1.0 | multiplier on collision-orogen decay and volcanic-arc width; wider ranges at the same peak uplift rate, though eroded peaks come out higher |

**`--preset continents` gives up some Earth-likeness for a more useful map:** several large
landmasses instead of one dominant one plus islands, and about twice the land in mountain
belts. It sets `--crust-frequency 1.0 --crust-octaves 2 --continental-fraction 0.33
--plate-count 30 --belt-width 3`. The three checked Earth-size worlds use it, with the
"bigger landmasses" flags below. Measured on the small planet, Stage 1 at n=256, seeds 1–3:

| | `earth` | `continents` |
|---|---|---|
| landmasses holding ≥5% of land | 3 / 2 / 3 | 4 / 5 / 4 |
| top-three share of land | 81–90% | 62–71% |
| landmasses kept | 50–56 | 49–76 |
| land uplifting > 20 m/Myr | 9–13% | 21–25% |

**The figures in the rest of this section are the small planet's, measured before uplift, rock
and deposition changed in December 2026, and have not been repeated.** Through the full pipeline (n=256,
seed 2) the preset gives 6 landmasses holding ≥5% of land
against the default's 2, three times the land above 300 m (6% against 2%), and peaks of
1,565 m against 760 m. **The cost is the rivers:** the largest basin shrinks from 88 to
25 km², so per-basin θ reports `nan` (no basin is big enough to fit). Hack h is 0.570
against the default's 0.567 and SRTM's 0.513. The drainage metrics on a preset world are
not comparable to the defaults'.

Seed 2 is on the high side for relief. Over seeds 1–5 the preset gave 4–6 landmasses
holding ≥5% of land on every seed, with the largest holding 29–34%. The relief varied
much more: peaks 680–1,662 m, land above 300 m 2–7%, and only seeds 2 and 5 had any
ground above 1,000 m. No seed produced a basin big enough for per-basin θ. The default
was only run on seed 2, so how much the preset raises relief on the other seeds is not
measured.

**For bigger landmasses**, add `--target-land-fraction 0.35 --continental-fraction 0.39
--crust-frequency 1.1`. On seed 2 that gave 34% land, peaks of 1,908 m and per-basin θ
0.291, because the longer rivers come back. But the central continents joined into one
holding half the land, so expect fewer, larger landmasses and try a few seeds.

Continent count is still drawn from noise, so it varies by seed. The reasoning behind each
value is at `PRESETS` in `scripts/generate_world.py`.

`render_world.py` takes `--width` (default 4096) and `--resample` (`nearest` \| `barycentric` \| `c1`) — the raster is a rendering concern and lives there now, not in the export.

---

## Output

`generate_world.py` writes two files: the mesh and its provenance.

### `world.npz` — the native archive

Field arrays over the mesh, plus the little needed to rebuild it. **The grid is not stored**
— it regenerates from `n` and the radius, which saves 650 MB a world. An n=785 archive is about
490 MB at Earth size and 380 to 410 MB on the small planet. The year is stored as the four
seasons the climate was solved for, 8 float32 rows; the twelve
months are rebuilt from them on load. Version 1 archives stored 24 monthly rows instead and
measured 646 MB with fewer fields. They still load.

```python
from terrain.export import load_native
grid, fields, meta = load_native("data/world01/world.npz")
# grid   : a rebuilt Grid (geometry, neighbours, areas)
# fields : dict of (N,) arrays, keys below
# meta   : {"format": 3, "n": 785, "seed": 1, "params": {...}}
```

| key | dtype | units | meaning |
|---|---|---|---|
| `field_elevation` | float32 | m | metres relative to sea level; negative is sea floor |
| `field_land_mask` | uint8 | — | 1 = land, 0 = ocean. Ocean is the largest **connected** body of water, so an inland basin is land even where its floor is below sea level |
| `field_temperature_c` | float32 | °C | mean annual surface temperature |
| `field_precipitation_mm` | float32 | mm/yr | mean annual precipitation |
| `field_temperature_season_c` | float32 | °C | **(4, N)**, one row per solved season; averages to `field_temperature_c` |
| `field_precipitation_season_mm` | float32 | mm/yr | **(4, N)**, the *rate* in each season; averages to `field_precipitation_mm` |
| `field_temperature_monthly_c` | float32 | °C | **(12, N)**, one row per month. **Rebuilt by `load_native`**, and stored only with `--export-monthly` |
| `field_precipitation_monthly_mm` | float32 | mm | **(12, N)**, rainfall *in* each month; sums to `field_precipitation_mm`. The same months Köppen classifies on. Rebuilt or stored as above |
| `field_biome` | uint8 | code | what grows or lies there, from the year's months; see the biome table below |
| `field_koppen` | int8 | code | Köppen–Geiger; −1 at sea. Alongside `field_biome`, not instead of it |
| `field_slope` | float32 | m/m | gradient toward the flow receiver; down to the water where that is the sea, not to its bed |
| `field_drainage_km2` | float32 | km² | upstream drainage area |
| `field_flow_receiver` | int32 | — | **cell id** the water flows into, always a neighbour. `rec[i] == i` terminates the tree (ocean or outlet). Chain it to walk downstream |
| `field_discharge_km3_per_yr` | float32 | km³/yr | water volume routed through the cell (Stage 6) |
| `field_river_width_m` | float32 | m | channel width, `40.5·√Q`; **0 means no river**. There is no separate river mask — the channel threshold puts a 0.29 m floor under every river cell, so `> 0` is exactly that test |
| `field_flow_peak_month` | uint8 | 0–11 | month of the greatest flow, as a row of the monthly climate fields. Snow waits for the thaw |
| `field_flow_peak_ratio` | float32 | — | flow in that month over the year's mean; 0 at sea. Lakes are not given credit for evening it out |
| `field_flow_low_ratio` | float32 | — | flow in the least month over the year's mean; near 0 the river runs dry |
| `field_wetness_index` | float32 | — | how readily ground stays wet: ln(drainage per metre of width / slope) × P/PET |
| `field_wetland` | uint8 | — | 1 where that index is above `wetland_wetness`, off lakes and ice |
| `field_salt_flat` | uint8 | — | 1 on a dry basin filled with sediment, where the air takes more water than arrives. A label: the discharge field still crosses it. See `hydrology.salt_flat` |
| `field_margin_class` | uint8 | code | `0` inland, `1` passive coast, `2` active coast. Re-derived **after** the reflood, on the coastline that ships — the Stage 1 margins describe a coast that no longer exists |
| `field_plate_id` | int16 | — | which plate the cell rides on |
| `field_boundary_type` | uint8 | code | `0` not a boundary, `1` convergent, `2` divergent, `3` transform. Set only on cells that touch another plate |
| `field_boundary_stress` | float32 | mm/yr | **normal** component of relative plate motion on a boundary cell, smoothed along strike; positive is closing. 0 off-boundary |
| `field_boundary_speed` | float32 | mm/yr | **total** relative plate speed on a boundary cell; 0 off-boundary. Exact, where `boundary_stress` is an estimate — do not difference the two to get slip; use the next field |
| `field_boundary_slip` | float32 | mm/yr | the part of that speed **along** the boundary; 0 off-boundary. `slip / speed` is obliquity: 0 head-on, 1 pure strike-slip |
| `field_subduction` | float32 | 0–1 | how far the nearest closing boundary is subducting rather than colliding, by how near ocean crust comes to it; 0 elsewhere |
| `field_overriding_plate` | uint8 | — | 1 where the cell's plate is the upper one at its nearest boundary. Arcs stand on this side only |
| `field_plate_advance` | float32 | mm/yr | how fast the cell's own plate moves toward its nearest boundary; negative where it draws back, which is where the crust behind an arc stretches. 0 beyond the uplift reach |
| `field_foreland` | float32 | — | how strongly the load of a mountain belt bends this ground down, 0 to 1.5: the foreland trough. Already inside `field_uplift` |
| `field_fossil_belt_dist_km` | float32 | km | distance to the nearest mountain belt of an older set of plates, worn flat; `1e30` beyond the uplift reach. See `terrain/fossil.py` |
| `field_fossil_subduction` | float32 | 0–1 | how far that old belt subducted rather than collided |
| `field_fossil_overriding` | uint8 | — | 1 where the cell was on that old belt's upper side |
| `field_fossil_rift_dist_km` | float32 | km | distance to the nearest rift of those older plates; `1e30` beyond the uplift reach |
| `field_fossil_collision` | float32 | 0..1 | Earth size only: the collision weight of the old belt (`plates.Convergence.weights`), averaged along the belt near the cell |
| `field_fossil_arc` | float32 | 0..1 | Earth size only: the arc weight of the old belt, averaged the same way |
| `field_craton` | uint8 | — | 1 on old quiet continent: the 30% of continental crust farthest from any closing or opening boundary, present or fossil |
| `field_rock` | uint8 | code | rock at the surface: `0` sea, `1` shield, `2` metamorphic, `3` granite, `4` volcanic, `5` carbonate, `6` clastic sediment, `7` basin fill, `8` ophiolite. Rivers cut each at its own rate. See `terrain/lithology.py` |
| `field_soil` | uint8 | code | `0` water or ice, `1` peat, `2` alluvium, `3` thin upland, `4` volcanic, `5` desert, `6` calcareous, `7` laterite, `8` podzol, `9` loam; the first rule that matches wins. See `terrain/soil.py` |
| `field_sediment_m` | float32 | m | sediment rivers laid down and have not yet carried off. Ground under 10 m or more of it is rock `7` |
| `field_paleolatitude_100myr_deg` | float32 | ° | latitude the cell's plate carried it through 100 Myr ago |
| `field_boundary_dist_km` | float32 | km | great-circle distance to the nearest boundary cell. Beyond the uplift reach (0.35 R) it is a sentinel of 10× the reach, not a distance |
| `field_nearest_boundary` | int32 | — | **cell id** of that nearest boundary cell; −1 beyond the reach. Index the three boundary fields with it to carry them inland |
| `field_crust_thickness` | float32 | km | Stage 1 crust, after tectonic thickening and thinning |
| `field_uplift` | float32 | m/Myr | the uplift erosion ran on; negative in rift grabens, 0 over the Stage 1 ocean |
| `field_is_continental` | uint8 | — | 1 = continental crust, 0 = oceanic. Not the land mask: continental crust is 40% of the surface and the excess drowns as shelf |
| `field_resource_<mineral>` | uint16 | 0–65535 | prospectivity, 65535 = 1.0, for each of copper, iron, gold, silver, tin, lead, mercury, flint, nitrate and coal. Iron rests partly on **invented** iron-formation provinces. See [Mineral prospectivity](#mineral-prospectivity) |
| `field_lake_mask` | uint8 | — | 1 where a lake stands |
| `field_lake_level_m` | float32 | m | water surface elevation; NaN off-lake |
| `field_lake_depth_m` | float32 | m | surface minus bed; 0 off-lake |
| `field_lake_id` | int32 | — | index into `manifest.json` → `lakes`; −1 off-lake |
| `field_endorheic` | uint8 | — | 1 where the lake is terminal (no outlet to the sea) |
| `field_glacier` | uint8 | — | 1 where ice stands on the shipped coastline and climate (`glacial.ice_cover`). The ice biome is this mask, except under lakes |
| `field_ice_flux_km3_per_yr` | float32 | km³/yr | ice passing through the cell; 0 at sea |
| `field_share_floor`, `field_share_gentle`, `field_share_steep`, `field_share_cold` | uint16 | 0–65535 | **Format 3 only.** Share of the cell that is each kind of ground, in parts of 65,535; divide by 65,535 for a fraction. The four add up to exactly 65,535 on dry land (land that is not lake) and are 0 elsewhere. See [Format 3](#format-3-what-an-earth-size-cell-says-about-itself) |
| `field_share_floor_watered` | uint16 | 0–65535 | **Format 3 only.** The part of `field_share_floor` with enough water to farm. It is inside the floor, not a fifth kind of ground |
| `field_floor_width_m` | float32 | m | **Format 3 only.** Full width of the valley floor along the cell's own river, before any of it spills into neighbouring cells |
| `field_floor_height_m` | float32 | m | **Format 3 only.** Height of the valley floor |
| `field_floor_river` | int32 | — | **Format 3 only.** **Cell id** whose river or lake made most of this cell's floor; −1 if none. The floor is sized by drainage area, not flow, so read `field_discharge_km3_per_yr` at this cell for how much water it carries |
| `field_band_height_m` | float32 | m | **Format 3 only.** **(4, N)**: the cell's ground outside the floor cut into four bands of equal area, and the mean height of each, lowest first |
| `field_zone_code` | int8 | code | **Format 3 only.** **(3, N)**: up to three Köppen zones inside the cell, largest first; −1 for an empty slot |
| `field_zone_share` | uint8 | 0–255 | **Format 3 only.** **(3, N)**: the share of each of those zones; they add up to 255 on dry land |
| `_format` | int64 | — | 3 for Earth size, 2 for the small planet; absent in version 1 archives, which stored months and no seasons |
| `_n` | int64 | — | grid frequency; rebuilds the geometry |
| `_radius_km` | float64 | km | planet radius: 6,371 at Earth size; on the small planet it follows `n` (64.927 at n=785) |
| `_seed` | int64 | — | world seed |
| `_params_json` | str | — | every parameter dataclass, as JSON |

All field arrays are length `10n²+2` and share cell indexing with `grid`; the
seasonal fields are `(4, 10n²+2)` and the rebuilt monthly ones `(12, 10n²+2)`, so `field[k]`
is season or month `k` everywhere. Pass `monthly=False` to `load_native` to skip the rebuild.
The band and zone fields are `(4, N)` and `(3, N)` the same way.

The months are rebuilt from Stage 3's four solves through the year by a two-harmonic fit
(`koppen.monthly_from_seasons`), which four evenly spaced samples determine exactly — they
are an interpolation, not twelve independent solves. `manifest.json` → `months` dates each
row: `year_fraction` is where it sits in the year, and `declination_deg` is the (lagged)
sun it was solved under, so a positive value is northern summer.

### Format 3: what an Earth-size cell says about itself

An Earth-size cell is about 10 km across. That is too coarse to show the river valleys most
people live in, so each dry land cell says how much of it is which kind of ground. The shares
are amounts, not places: they say how much of a cell is valley floor, not where in the cell it
lies. `terrain/shares.py` works them out after the final climate, rivers, lakes, wetland and
salt flats. At Earth size the shares then decide two other things, and nothing else:

- **Riparian biome:** dry country (desert, savanna or temperate grassland) whose valley floor
  covers half the cell or more. This replaces the small planet's rule of a river at least 2 m
  wide.
- **Thin upland soil:** its slope test becomes "half or more of the ground outside the floor
  is steep", cold ground included. This replaces the small planet's test of a slope of 0.25.
  It reads how steep the ground is before cold ground is taken out
  (`shares.steep_fraction`), not `field_share_steep`: above the tree line cold ground takes
  nearly the whole cell, so `field_share_steep` is about 0 on the steepest mountains.

The four kinds of ground, worked out in this order:

| kind | what it is |
|---|---|
| **floor** | low, flat ground beside a river, stream or lake, sized by the river's drainage area, not its flow |
| **cold** | other ground whose warmest month averages under 10 °C, the usual tree-line rule |
| **gentle** | the rest, where the ground is flatter than 8.5° (a 15% slope) and could be ploughed |
| **steep** | the rest |

- **Floor in a cold cell stays floor.** Tell how cold it is from the cell's temperature and
  `field_floor_height_m`.
- **The rules are fitted to real land.** The floor width, the spread of heights and the steep
  share come from rules fitted on 32 real elevation tiles and checked once on 20 more held
  back (`scripts/fit_shares.py`). That check failed on the spread of heights inside a cell:
  33.8% typical error, against a 30% limit. The owner accepted it, and the rules were not
  refitted. The other two parts of the check passed. The fitted numbers are in
  `terrain/share_rules.json`, and the measurements in [earth-radius.md](earth-radius.md),
  "Share rules refitted on 32 tiles".
- **Valley floor does not read river flow.** The design asked for floors sized by flow. The
  fit to real land chose drainage area alone (flow did worse), so a floor says how big the
  river's catchment is, not how much water it carries: a dry wadi gets the floor of a river
  with the same catchment. On the three checked worlds 23–30% of floor area belongs to a
  river under 1 m³/s, and in true desert (Köppen BW) 76–78%.
- **Watered floor** is the part of the floor with enough water to farm
  (`shares.watered_floor`). The year's water has to reach half of what the air could take up.
  What rain leaves short may come from the river that made the floor. At any point, all the
  water taken there and upstream is at most a tenth of the river's flow, and the upper reaches
  take first. Floor beside a lake counts as watered. So the floor of a dry wadi is left out,
  while a great river in a desert waters floor until its tenth is used up. On the three checked
  worlds 77–90% of floor is watered, but only 3–17% of it in true desert.
- **Soil** stays one class per cell and describes the ground outside the floor.
- On the three checked worlds, dry land was 6.8–8.2% floor, 60–63% gentle, 16–20% steep and
  10–16% cold.

`manifest.json` → `shares` records the rules the shares were made with, the tiles they were
fitted on, and the share of dry land in each kind, by area.

**Notes for readers of format 3.** BotWorld5, the simulation these worlds are for, would need
to:

- read format 3, and drop its own share calculations;
- use real kilometres, a radius of 6,371 km and 82.8 km² a cell, instead of the 649 km planet
  and 96.3 km² it uses now;
- decide "too cold for crops" from the height bands;
- farm `field_share_floor_watered` as watered land, and treat the rest of
  `field_share_floor` as flat ground with no more water than its rain;
- give travel a valley route between a cell and the one it drains to (`field_flow_receiver`);
- settle `move_farm_bonus`, since valleys will not draw people who cannot see the better
  harvest. The owner has this planned.

Nothing here changes BotWorld5; these are notes for planning.

### Which edge does the water cross?

`field_flow_receiver` is a cell id, not an edge. The edge is one step away, and nothing extra
needs to be stored to get it — `grid.neighbours` is azimuthally ordered, so the slot the
water leaves by is just where the receiver sits in that list, and the cells draining *in* are
the neighbours whose own receiver is this cell:

```python
exit_slot   = np.flatnonzero(grid.neighbours[i] == rec[i])          # empty at ocean/outlets
entry_slots = [s for s, j in enumerate(grid.neighbours[i])
               if j >= 0 and rec[j] == i]                           # >1 is a confluence
```

D6 steepest descent (at Earth size the greatest slope × ease of crossing, see
`flow.crossing_ease`) picks exactly one receiver, so there is always exactly one exit and up to
five entries. The crossing point on a shared edge is `normalize(xyz[i] + xyz[j])`: a spherical
Voronoi edge lies on the perpendicular bisector of the centre-to-centre arc, so that arc's
midpoint is on the edge by construction. Note the tree is built on the depression-**filled**
surface, so flow directions stay defined across lake interiors rather than stopping at the
shore.

### Mineral prospectivity

The ten `field_resource_*` fields say where a sim should look for copper, iron, gold, silver,
tin, lead, mercury, flint, nitrate and coal, as they were worked before industry.
Each is a **score, not a deposit**: it marks a belt or a district, and a single deposit is far
smaller than one cell. To place resources, sample cells in proportion to the field times cell
area, with the sim's own seed:

```python
w = fields["resource_gold"] / 65535.0 * grid.area
cells = rng.choice(grid.cell_count, size=20, replace=False, p=w / w.sum())
```

Each field is scaled on its own, so it says where, not how much. `manifest.json` →
`resources.<mineral>.amount` says how much: field times amount, summed over land with each cell
counted as its fraction of the land, is that mineral's output c. 1800 in tonnes a year on an
average world. It is the same factor for every world, so one world is rich in silver and another
poor in gold. Flint and nitrate have none.

Scores are absolute, not rescaled per world, so a field can be zero everywhere: a world with
no continental rift has no rift copper. Check `w.sum() > 0` before sampling.

**The iron field is partly invented.** Most of the world's iron sits in old cratons. The model
infers those: `terrain/fossil.py` lays a second, older set of plates over the same continents,
and the cratons are the 30% of continental crust that no boundary of either set came near.
Which parts of a craton hold iron formation, 15% of it, is drawn from noise by
`minerals.invent_cratons`, because nothing here says where the old seas stood. A rift keeps
most of its copper only near a craton margin, and where salts formed at the latitude it stood
at 100 million years ago. Gold owes nothing to the cratons.

[mineral-plan.md](mineral-plan.md) holds the deposit types behind each mineral, their shares and
sources, and what is still weak: nitrate wants warm deserts the climate rarely makes.

They are a post-process on the tectonic fields above, so a saved world can be re-scored
without regenerating it. That draws its plates again from the seed, to know where they once
stood, and stops with an error if the generator has since changed them. `terrain/minerals.py` explains how each belt is scored, and
[mineral-distribution.md](mineral-distribution.md) holds the research and what is still to
build. `manifest.json` → `params.minerals` records the weights that were used.

Those weights are tuned, not chosen: `scripts/tune_mineral_weights.py` measures how much
ground each deposit type covers on production small-planet worlds and sets each weight so the
type is sampled as often as intended. A weight is therefore not a share. Placer gold is
weighted 0.91 to be picked 55% of the time, because it covers so little ground. Re-run the
script on production small-planet worlds (`--size small`, n=785) only; the result does not
transfer from lower `n`, and the script refuses an Earth-size world.

```python
from terrain import minerals, plates
scores = minerals.score_world(grid, meta["seed"], fields,
                              plates.PlateParams(**meta["params"]["plates"]))
ore = minerals.resources(scores)
```

### `manifest.json`

Grid (with its radius and mean cell spacing), seed, land fraction, elevation range, every
parameter dataclass, the measured metrics, the lake table that `field_lake_id` indexes into,
and the dates of the twelve monthly rows. An Earth-size world adds `params.size` = `"earth"`
and the `shares` record above.

### No rasters

The export used to also write three equirectangular GeoTIFFs. It no longer does. Nothing
consumed them: `render_world.py` samples the mesh directly, and the metrics that judge the
world run on the mesh graph. The one claim that justified GeoTIFF — one metrics
implementation serving generated and real terrain — never actually paid out, because the
export was ~5 km per pixel against SRTM's 30 m and no window was both wide enough for three
decades of drainage area and small enough to avoid equirectangular distortion. Real DEMs
still arrive as GeoTIFF and `terrain/dem.py` still reads them; that never needed the export
to be one too.

To get a raster, sample the mesh — `amplify.equirect_points` plus `amplify.interpolate`,
which is what `render_world.py` does in five lines.

Biome codes: `0` ocean, `1` ice, `2` tundra, `3` boreal forest, `4` temperate grassland,
`5` woodland/shrubland, `6` temperate seasonal forest, `7` temperate rainforest,
`8` subtropical desert, `9` savanna, `10` tropical seasonal forest, `11` tropical rainforest,
`12` temperate desert, `13` cold desert, `14` lake, `15` wetland, `16` riparian,
`17` salt flat.

Köppen codes: `0` Af, `1` Am, `2` Aw, `3` BWh, `4` BWk, `5` BSh, `6` BSk, `7` Csa, `8` Cfa,
`9` Cfb, `10` Dfa, `11` Dfb, `12` Dfc, `13` ET, `14` EF, `15` Cwa, `16` Cwb, `17` Dwa,
`18` Dwb, `19` Dwc, and `−1` at sea. Codes 15 to 19 are the dry-winter classes; they were added
at the end so that older worlds keep their meaning.

**Both classifications ship, and they answer different questions.** The biome says what grows,
from how many months are dry (rain under half of that month's potential evaporation) and how
many are warm; `biomes.from_months` holds the table. Köppen says what the climate is, by its
published rules. They can disagree: ground that is Aw, the savanna climate, is mostly tropical
seasonal forest here, because savanna needs 5 to 9 dry months. Worlds saved before December 2026 used Whittaker's diagram, on annual
means, for the biome, and have neither codes 15 to 17 nor the dry-winter climates.

Six biome codes are surfaces rather than climates. The first that applies wins: ocean, lake,
ice, wetland, salt flat, riparian, and then the climate's class. Riparian is the green strip
in desert, savanna or temperate grassland. On the small planet it lies along a river at least
2 m wide and beside it. At Earth size it is where valley floor covers half the cell or more.

Codes `0` and `14` are how fresh water is told from salt. Elevation cannot do it: an inland
basin floor sits below sea level exactly as the abyssal plain does. A lake is land by
`field_land_mask`, being water enclosed by land, so code `14` is what marks it.

---

## Tunable parameters

Every stage takes a dataclass. Construct one with overrides and pass it in — anything not
named keeps its default.

**The defaults in this section are the small planet's.** Earth size starts from them and
changes 36 values. Lengths that are a share of the world (those marked **world-scale**, and
the climate's `_km` settings) also grow with the radius on their own. `terrain/scale.py` holds
both sets (`scale.small()` and `scale.earth()`), and says beside each Earth value where it came
from; most were measured in [earth-radius.md](earth-radius.md). The example below builds the
small planet. For Earth size, pass `radius_km=6371.0` to `build_goldberg` and take the
parameters from `scale.earth()`.

```python
from terrain import climate, coupled, stage1, stage2
from terrain.grid import build_goldberg

grid  = build_goldberg(256)
crust = stage1.generate_crust_tectonic(
    grid, params=stage1.CrustParams(target_land_fraction=0.40), seed=7)

result = coupled.run(
    grid, crust.elevation, crust.uplift, ~crust.land_mask,
    lem=stage2.LemParams(K=5e-6, m=0.5),
    clim=climate.ClimateParams(t_equator_c=32.0),
    passes=3, steps_per_pass=200)
```

`scripts/generate_world.py` exposes only the world-shape knobs listed under
[Command-line options](#command-line-options) and takes defaults for the rest, so **edit
the dataclass defaults or call the modules directly** to change anything not exposed as a
CLI flag.

### Stage 1 — crust · `stage1.CrustParams`

| parameter | default | effect |
|---|---|---|
| `target_land_fraction` | 0.29 | share of the globe above sea level; sea level is solved to hit it |
| `continental_fraction` | 0.40 | share of *surface* that is continental crust; the excess drowns as shelf |
| `crust_frequency` | 0.7 | **continent size.** Lower = fewer, larger continents. At 1.6 the world was 340 landmasses with the largest holding 15% of land |
| `crust_octaves` | 3 | detail in the continent outline |
| `warp_amp` / `warp_frequency` | 0.35 / 2.2 | domain warp; what makes coastlines fractal rather than blobby |
| `transition` | 0.12 | width of the continental-slope ramp |
| `relief_octaves/frequency/km` | 7 / 6.0 / 1.0 | pre-erosion thickness texture. The 1.0 km is **vertical** — cut ~3× from the Earth value with the rest of the isostasy |
| `t_continental_km` / `t_oceanic_km` | 12 / 2.4 | crustal thickness by type. Isostasy is **radius-blind** — Earth values would put 4,455 m of relief on a 64.9 km sphere |
| `rho_continental` / `rho_oceanic` / `rho_mantle` | 2.8 / 2.9 / 3.3 | isostasy densities |
| `min_island_area_km2` | 0.104 | below this an island is speckle. Cell-scale (~12 cells), so it does **not** rescale with the radius |

**The two fractions are not independent, and the reported land fraction is neither of
them.** Sea level is solved so that `target_land_fraction` of the surface is above the
datum — that part is exact. But `land_mask` is not `elevation > 0`: ocean is the *largest
connected* water body, and every other below-datum pool is an inland sea for Stage 6 to
fill. The gap `continental_fraction − target_land_fraction` is shelf that has to drown, and
the more continental crust there is, the more of that shelf is landlocked rather than joined
to the sea. Measured at n=128, seed 42:

| flags | above datum | inland seas | reported `land_fraction` |
|---|---|---|---|
| 0.29 / 0.40 (default) | 29.0% | 1.6% | **30.5%** |
| 0.50 / 0.65 | 49.9% | 15.0% | **64.9%** |

**There is also a ceiling, and it is the climate that sets it.** Past roughly 45–50% land
the continents are wider than a surface-only moisture model can carry water across, the
precipitation anchor divides by a median that has underflowed, and `compute_seasons` raises
rather than emitting a scaled-noise world — see `climate._annual_anchor_scale`. Measured at
n=128: 0.40/0.50 (43% land) runs; 0.45/0.55 (62% land) is refused. The limit is about the
width of the continents rather than the flags as such, so a higher `crust_frequency` buys
back room by breaking them up.

It does so unevenly, not past a threshold. At n=128, seed 42, 0.50/0.60, steps 1200, passes
6: `--crust-frequency` 0.7 and 0.8 are refused, 0.9, 1.0, 1.1, 1.4 and 1.6 run, and 1.2 is
refused again. What tracked the outcome was the land fraction Stage 1 reported: every run
above ~63% was refused and every run at or below 62% ran, so the frequency matters through
how much of the outline lands as inland sea. The worlds that ran end at 42–48% land after
the reflood. A pass at n=128 does not carry to n=785: at 0.7 the median/mean ratio there was
1.3e-5 against 0.0095 at n=128.

Passing that check is not a certificate, but the thing it used to warn about is now largely
fixed. The dead continental interior turned out to be two problems stacked, and neither was
the one the docs named:

1. **The moisture sweep was a reach in cells**, so it stopped at 0.62 R at n=785 and the
   interiors were unfinished rather than dry. See `advection_span_km`.
2. **Every moisture source depended on local rain.** `land_recycling` returns a fraction of
   what just fell, so its gain is under one and a far enough interior converges to zero
   however it is tuned. `river_evaporation` is the fix: open water inland evaporates, and a
   river carries water routed by the *topography* rather than by the wind, so it is a source
   the interior did not have to earn.

Measured on the full coupled pipeline at n=785, seed 1, river evaporation off against on:

| | <1 mm/yr | log₁₀ sd | wettest 5% holds | 4–8 km | 8–16 km | 16+ km |
|---|---|---|---|---|---|---|
| off | 13.30% | 2.146 | 64.1% | 453 | 127 | 111 |
| on | **0.02%** | **0.681** | 53.1% | 512 | 424 | 887 |

The second column is the larger result and was not the goal: the rainfall distribution being
twice Earth's width is a defect recorded in `_advect_step` as the one that six swept knobs
could not move, and this moves it to 0.681 against Earth's ~0.45. **The cost is the tropics**
— Köppen Af goes 11.1% → 18.1% of land against Earth's ~5%, since the water the interiors
gain lands mostly where it is already warm. The arid classes come back toward Earth in
exchange (BWk 18.3% → 13.4%).

### Stage 1 — plates · `plates.PlateParams`

| parameter | default | effect |
|---|---|---|
| `plate_count` | 18 | 12–30. Drives orogen layout, **not** continent shape — crust type comes from noise, independently |
| `min_separation_deg` | 18 | Poisson-disk spacing; without it plate sizes are lottery-distributed |
| `lloyd_iterations` | 3 | higher = more uniform plates, less natural variety |
| `max_speed_mm_per_yr` | 80 | plate speed; Earth runs 10–100 |
| `transform_ratio` | 2.5 | a boundary is transform when tangential motion exceeds this × normal. At 1.0 you get 44% transform against Earth's ~20% — 51% now that the type is read off the boundary's own normal (`plates.boundary_types`), and 23–24% at 2.5 either way |
| `boundary_warp` / `_frequency` | 0.10 / 2.5 | bends plate boundaries. **Set to 0 and mountain ranges render as dead-straight lines** |
| `stress_smoothing_passes` | 8 | averages boundary stress along strike before it is propagated inland. **At 0, each boundary cell hands its stress to its own wedge of interior cells and orogens render as hard stripes fanning out from the belt** |
| `u_max_m_per_myr` | 100 | peak orogenic uplift. Sets relief with `LemParams.K`, and hilltop curvature (`U/D`) with `LemParams.D` |
| `full_uplift_rate_mm_per_yr` | 50 | closing rate at which a boundary uplifts at `u_max`. An absolute rate, so `max_speed_mm_per_yr` now reaches the terrain |
| `subduction_full_km` / `subduction_none_km` | 2.0 / 6.0 | how near ocean crust must come for a closing boundary to subduct, fading to pure collision. Arcs stand on the upper plate only. **World-scale** |
| `foreland_share` | 0.18 | depth of the sinking trough beside a mountain belt, as a share of the belt's uplift. *Judgement* |
| `craton_floor_m_per_myr` | 2.0 | uplift on stable interiors |
| `orogen_decay_km` | 2.04 | how far uplift reaches from a collision boundary. **World-scale** — rescaled by `PlateParams.for_radius` |
| `blend_km` / `blend_share` / `wander_km` | 0 (off) / 0 / 0 | how a cell averages the plate boundaries near it, in true km, instead of copying the nearest one (`plates.influence`). Earth size uses 30 / 0.3 / 150 |
| `arc_offset_km` / `arc_width_km` | 1.53 / 1.02 | volcanic arc position inland of a trench. **World-scale** — 150 / 100 km ÷ 98.125 |
| `transform_decay_km` | 1.02 | restraining-bend reach at a transform boundary. **World-scale.** Was a bare `100.0` inside `derive_uplift` rather than a field, so `for_radius` never saw it: over a 12.2 km uplift reach `exp(−d/100)` runs 1.000 to 0.885, painting all 17.6% of transform land with a uniform slab instead of a ridge |
| `rift_shoulder_km` | 0.82 | rift flank width. **World-scale** — 80 km ÷ 98.125. The graben **subsides**, which is what creates tectonic lake basins |
| `convergent_thickening_km` / `divergent_thinning_km` | 5.0 / 2.7 | crustal root and rift thinning. **Vertical**, so not a radius rescale — cut with the relief budget, as `CrustParams` was |

### Stage 1b — rocks · `lithology.LithologyParams`

| parameter | default | effect |
|---|---|---|
| `shares` | per class | share of land each rock is aimed at. Clastic sediment is what is left over |
| `erodibility` | 0.6–2.5 | multiplies `LemParams.K` by rock: shield 0.6, granite 0.7, metamorphic and carbonate 0.8, ophiolite 0.9, volcanic 1.0, clastic 1.5, basin fill 2.5. Rescaled so its geometric mean over land is 1 |
| `suture_km` | 0.5 | width of the ophiolite strip along an old closed ocean |
| `carbonate_lat` / `carbonate_age_myr` | (35, 50) / 100 | limestone forms in full below the first latitude and not above the second, at the latitude the plate held that long ago |
| `carbonate_max_sinking` | 3.0 | ground sinking faster than this, m/Myr, is too muddy for limestone |
| `raggedness` / `raggedness_frequency` | 0.3 / 12 | noise that breaks up the edges between rocks |

### Stages 2 & 4 — erosion · `stage2.LemParams`

| parameter | default | effect |
|---|---|---|
| `m` / `n` | 0.45 / 1.0 | **stream-power exponents. Steady-state concavity θ = m/n exactly**, so these set the primary realism target (0.4–0.6). `n ≠ 1` costs a Newton iteration per node |
| `K` | 1.7e-6 | **erodibility — sets relief, not shape.** Set at n=785; see below |
| `D` | 0.02 | hillslope diffusion, m²/yr. **Now a first-class term** — it produces a real hillslope regime, and must be sub-cycled (`diffusion_substeps`) because the explicit stability limit fell from 239 Myr to 25 kyr |
| `G` | 0.5 | sediment deposition (Davy–Lague). 0 = pure detachment-limited, and `K` must then come down by about 2.25. The strongest of 0 / 0.5 / 1 that kept the peaks within 15%; it silts up over half the lakes |
| `deposition_iters` | 3 | sweeps that settle erosion against the sediment it sends downstream |
| `repose_deg` | 33.0 | angle of repose for `mass_wasting`, run after diffusion each step. A **separate operator from `D`**, not a nonlinear diffusivity, because Roering's critical-slope flux diverges at `Sc` and would worsen the sub-stepping. 0 disables it. A near-no-op on this world — see Known limitations |
| `wasting_relax` / `wasting_passes` | 0.25 / 3 | share of the excess removed per pass, and passes per timestep. Must stay under ~1/3: a cell has six edges that can all shed at once, and above that a pass overshoots and inverts the slope it was relaxing |
| `max_subsidence_m` | 1500 | **total** subsidence one cell may accumulate over the run, however many passes it has. Erosion balances uplift; sediment does not keep up with subsidence everywhere, and without it a constant rate over 300 Myr drove a graben to 5,063 m. Rift subsidence is finite in nature, so the bound is a total rather than a smaller rate. At Earth size it is the total for ground sinking at `full_subsidence_m_per_myr` or faster |
| `full_subsidence_m_per_myr` | 0 (off) | the rate at which ground may sink the whole total; slower ground sinks less in proportion. Earth size uses 20 |
| `crossing_spread` | 0 (off) | spread of the fixed random ease with which water crosses between neighbouring cells, so rivers do not follow the grid. Earth size uses 2.0 |
| `dt_myr` | 0.5 | timestep. The implicit solver is unconditionally stable, so this can be large |
| `fill_every` | 1 | priority-flood cadence. 1 is affordable |

**`K` was set at full size, and one value does not suit every seed.** Worlds made with
`--preset continents --target-land-fraction 0.35 --continental-fraction 0.39
--crust-frequency 1.1`, n=785:

| `K` | seed | peak | p99 of land | per-basin θ | Hack h |
|---|---|---|---|---|---|
| 9.0e-7 | 42 | 5,959 m | 1,208 m | 0.330 | 0.533 |
| **1.7e-6** | 42 | 2,425 m | 485 m | 0.339 | 0.561 |
| **1.7e-6** | 1 | 1,850 m | 362 m | 0.340 | 0.575 |
| **1.7e-6** | 149 | 3,637 m | 973 m | 0.345 | 0.543 |

The target was 1,800 to 2,600 m. The highest ground is always a dry range at full uplift, so
its height depends on where the rain falls as much as on `K`. Between the first two rows the
peak fell faster than 1/`K`, so move `K` in small steps, and judge it at n=785: the same value
gives 309 to 818 m peaks at n=96.

`K` also means something different when the climate is not coupled, because Stage 4 puts
discharge in place of drainage area. Use about twice the value for an uncoupled run.

### Stage 4 — coupling · `coupled.run`

| parameter | default | effect |
|---|---|---|
| `passes` | 3 | climate–erosion alternations. Two or three is enough; change between passes ran 356 → 107 → 55 m |
| `steps_per_pass` | 200 | erosion steps per pass |
| `discharge_floor` | 0.30 | minimum discharge as a fraction of typical. **Caps the relief multiplier at `floor^(-m/n)` = 1.72×**, and the cap binds — 17–21% of land sits exactly at the floor. The measured coupled/uncoupled *peak* ratio is 1.43–1.50, below the cap. Lower = more relief in deserts and more contrast |

### Stage 3 — climate · `climate.ClimateParams`

| parameter | default | effect |
|---|---|---|
| `t_equator_c` / `t_pole_c` | 27 / −25 | sea-level temperature range |
| `lapse_rate_c_per_km` | 6.5 | cooling with height, °C per km. Earth size uses 4.06, what real land temperatures fit at 10 km (`scripts/fit_temperature.py`): highlands are warmer than free air at their height |
| `climate_relief_gain` | **1.0 (off)** | vertical exaggeration on the elevation the lapse rate reads. Would correct the fact that the rescale redenominated every world-scale *length* and missed elevation, which is emergent rather than a parameter — but **at the 7.7 that would close the gap it breaks the moisture model at n=785 and the pipeline raises.** Kept, disabled, and documented below rather than deleted |
| `continental_cooling_c` | 15 | annual-mean cooling deep inside continents, weighted by latitude. The main non-zonal signal in temperature |
| `seasonal_land_share` / `land_share_km` | 0 (off) / 2000 | how much wider the seasons get with the share of land within this distance, in true km. Earth size uses 1.58 |
| `continentality_c` / `_scale_km` | 6 / 15.3 | seasonal amplitude inland, and its decay length (1500 km ÷ 98.125) |
| `wind_speed` / `meridional_fraction` | 1.0 / 0.3 | only the ratio matters; direction comes from the three-cell bands |
| `meander_deg` / `_frequency` | 7 / 1.8 | Rossby-like waviness. **At 0 the zero-wind latitudes render as ruler-straight rainfall stripes** |
| `orographic_coeff` | 0.004 | rainout per metre of forced ascent. Raising it strengthens rain shadows and dries interiors |
| `land_recycling` | 0.70 | evapotranspiration returned to the air. **In direct tension with `orographic_coeff`** — recycled moisture refills the lee |
| `background_rainout_km` | 8.33 | distance over which airborne moisture decays to 1/e (818 km on Earth) |
| `subsidence_floor` | 0.10 | rainout suppression where Hadley air descends |
| `eddy` | 0.07 | isotropic mixing. **Must be > 0** or the zero-wind latitudes become moisture traps |
| `saturation_gain` | 0.06 | how fast warm air holds more water |
| `evaporation` | 1.0 | ocean source strength |
| `river_evaporation` | 1.0 | open water inland evaporates too, at the ocean's strength per unit area. **The only moisture source that does not depend on the rain falling where it stands** — `land_recycling` returns a fraction of local rain, so its gain is under one and a far interior converges to zero however it is tuned. Set to 0.0 to restore the ocean-only model |
| `inland_sea_km2` | 50 | a lake this large moderates temperature as the sea does. *Judgement*; scales with the sphere. Every lake evaporates as open water whatever its size |
| `river_runoff_mm` | 600 | mean runoff that turns routed drainage area into a discharge, whose channel width (`flow.channel_width_m`) over the cell width is the open-water share |
| `advection_span_km` | 200 | how far the fixed-point sweep carries moisture, as a distance rather than a sweep count. **Replaces `iterations` = 400, which was a reach in cells** — 40 km, so 1.9 R at n=256 but 0.62 R at n=785, and the big worlds were left unfinished in exactly the interiors that were the complaint |
| `target_median_precip_mm` | 600 | final scaling, on Earth's land **median**; the model gives a pattern, not absolute depths, and its wet tail makes the mean a statistic of the tail rather than of the world |
| `ekman_deg` | 45 | deflection of the surface current from the wind; right in the north, left in the south |
| `current_scale_km` | 10 | distance a current carries its heat anomaly (981 km on Earth) |
| `maritime_scale_km` | 5 | how far inland maritime air keeps that anomaly (491 km on Earth) |
| `ocean_heat_c` | 1.0 | gain on the anomaly where it comes ashore. **0 disables ocean heat transport**; zeroing `wind_speed` does not |
| `strip_zonal_mean` | true | keep only the departure from the latitude mean, so poleward transport is not counted twice against `t_pole_c` |
| `axial_tilt_deg` | 23.44 | drives the declination, and so the seasons |
| `seasonal_lag_days` | 30 | seasons trail the sun, because the ocean stores the difference |
| `wind_seed` | the world seed | phase of the wind's meander. `generate_world.py` sets it; the dataclass default is 0 |
| `seasonal_gain` | 1.0 | swing per unit of insolation departure: 1.4 °C at the equator, 14.6 at 45°, 20.7 at the pole. **0 removes seasons** |
| `seasonal_continentality` / `sea_seasonal_damping` | 0.8 / 0.35 | land swings up to 1.8× the baseline, sea only 0.35×. **This differential heating is the monsoon's engine** — without it the June land–sea contrast is 0.58 °C with land *colder* than sea |
| `itcz_follow` / `itcz_taper_deg` | 0.4 / 45 | how far the circulation follows the sun, and where that dies away. Tapered so the mid-latitude westerlies do not reverse |
| `monsoon_c` | 0.2 | pull toward summer-heated land. **In direct tension with `orographic_coeff`** — see the table in `climate.py`; 0.6 buys a stronger monsoon for a third of the rain shadow |

**Every `_km` above is world km at the reference radius (64.927 km) and is rescaled by the
actual radius**, so it denotes a fixed fraction of the sphere. `background_rainout_km`,
`current_scale_km` and `maritime_scale_km` were fractions lost *per advection step* until
that turned out to be a length in cells rather than in kilometres: the same 0.012 rainout
reached 0.13 R at n=785 but 1.57 R at n=64, so a small test world had moisture crossing it
entirely before decaying. The values above reproduce the old per-step numbers exactly at
n=785, where they were tuned.

### Stage 5 — glacial · `glacial.GlacialParams`

| parameter | default | effect |
|---|---|---|
| `snow_threshold_c` | 1.0 °C | a month colder than this gets its rain as snow |
| `melt_mm_per_degc_day` | 5.0 | degree-day melt, between snow (≈3) and bare ice (≈8). *Judgement* |
| `K` / `m` / `n` | 0.010 / 0.30 / 1.0 | abrasion law on ice flux, spread across the width of the glacier (up to 2 km). `m` is below the fluvial value on purpose. Set at n=785, where 1.0e-2 cuts ground above 300 m at 0.12 mm/yr, inside the published 0.1–10; 4.5e-3 gave 0.055. Over all the ice it is 0.04, because most ice lies on plains near sea level |
| `slope_baseline_km` | 1.22 | **driving slope is regional, not local.** With a local slope, overdeepenings are impossible rather than merely rare. Cell-scale (12 cells of flow path) |
| `max_balance_m_per_yr` | 3.0 | ceiling on accumulation |
| `min_flux_km3_per_yr` | 1.04e-6 | below this it is snow, not a glacier. Cell-scale — 1e-2 ÷ 98.125², a volume so R² |
| `steps` / `dt_yr` | 60 / 5000 | 300 kyr of glaciation |
| `max_incision_per_step_m` | 8.0 | explicit-scheme guard, and **not a dead one**: 7,417 land cells hit it at n=128 and the deepest total incision comes out at exactly 8 × 60 = 480.00 m, so wherever it binds the local rate is set by the clamp rather than by `K·Q^m·S^n`. `K` and this are not independent knobs |

### Stages 5b/5c — reflood and re-solve · no parameters

**The coastline is not a constant of the pipeline.** Stage 1 solves the land mask; Stages 2
and 5 then move the surface underneath it by hundreds of metres. Ice is driven by its own
surface slope and gouges below its outlet — that is what carves a fjord — and the water has
to be let in afterwards or the map carries dry ground below sea level. `stage1.reflood`
re-applies Stage 1's two rules to the eroded surface: below the datum is water, and ocean is
the largest connected body of it. A trough joined to the sea floods; a hole that is not
stays land and becomes a lake candidate for Stage 6.

**How much it takes depends on world size.** At n=785 the reflood now takes 1 to 2 points: land
goes 35.8% → 33.8%, 36.2% → 35.0% and 36.0% → 33.7% on seeds 42, 1 and 149. Before December 2026:
29.4% → 22.7% at n=64, 29.6% → 25.6% at n=128, and at n=785 the shipped worlds export
0.295 ± 0.003 against a 0.29 target — i.e. by production the reflood removes *less* than
the inland basins add back. Drowning after erosion is a small-world effect: median land
elevation is about 10 m on a small relief budget, so ground lowered at all tends to go
under, and a larger world stands higher above its datum.

Stage 5c then re-solves the seasonal climate on that coastline, because everything
downstream reads absolute millimetres and degrees against the new mask. It does not feed
back into erosion — Stages 2 and 5 have already run — and Stage 5 deliberately keeps the
*pre*-reflood temperature, since that is the coastline the ice grew on. Cost is one extra
`compute_seasons` (four solves).

### Stage 6 — hydrology · `hydrology.HydrologyParams`

| parameter | default | effect |
|---|---|---|
| `pet_base_mm` / `pet_linear` / `pet_cubic` | 300 / 25 / 0.05 | Thornthwaite-style potential evapotranspiration from temperature. Runoff is `P − AET` on the **Turc–Pike** curve, `AET = P/sqrt(1 + (P/PET)²)`; the obvious `min(P, PET)` kinks at `P = PET` and gave 59% of land exactly zero runoff |
| `pet_max_mm` | 2500 | ceiling on it |
| `snow_threshold_c` / `melt_mm_per_degc_day` | 1.0 / 5.0 | snow storage and thaw, for the month of greatest flow. The same rule as Stage 5 |
| `wetland_wetness` | 17 | wetness index above which ground is wetland. Fixed, not solved per world, so a dry world keeps few. Gave 4.4, 4.6 and 8.7% of land on three n=785 worlds, against Earth's 5–8% |
| `salt_sediment_m` / `salt_slope` / `salt_aridity` | 2 / 0.01 / 0.5 | a salt flat needs at least this much sediment, less slope than this, and rain under this share of potential evaporation. *Judgement*, but for the last, the dry edge of the sub-humid zone |
| `endorheic_margin_m` | 2 | how far below spill a lake must settle to count as terminal |
| `min_lake_area_km2` | 0.0415 | below this a depression is not a lake (~5 cells) |
| `channel_threshold_km3_per_yr` | 5.2e-5 | discharge defining a river (~6 cells of drainage) |

### Stage 8 — mesh sampling · `amplify.AmplifyParams`

> **The detail half of Stage 8 is off, and the rescale to 100 m cells is why.** Detail only
> means something when the target is finer than the mesh. At Earth radius that held — a
> ~9.8 km mesh against ~4.9 km pixels. At 100 m cells the render raster is ~1.5 px per cell,
> `octaves_for_width` caps the noise at **one octave**, and that octave has a ~2.3 km
> wavelength — **23 cells across**. That is not sub-grid texture, it is a coarse ripple laid
> over ground the landscape evolution already resolved. Nothing calls `amplify` with
> `detail=True` any more. The machinery is kept because it is correct and because rendering
> at 4× the mesh resolution would want it back.
>
> What Stage 8 is still *for* is the sampling below: `render_world.py` reads the mesh
> archive and has to get it onto a raster to draw it.

| parameter | default | effect |
|---|---|---|
| `max_amplitude_m` | 3.0 | detail height on the roughest ground. Denominated against the drop across **one cell** at `slope_reference`, not against world relief |
| `slope_reference` | 0.06 | slope at which detail is full strength |
| `flat_floor` | 0.18 | detail retained on flat ground. **At 0 the sea bed and every plain go glass-smooth** |
| `valley_smoothing_sphere_fraction` | 1.18e-4 | drainage area over which alluvial floors smooth out, as a **fraction of the sphere** (6.2 km² at production). **Must be a large-river area** — too small and it flattens the whole channel network |
| `ocean_scale` | 0.35 | sub-sea detail, muted by sediment |
| `octaves` / `frequency` / `ridged` | 6 / 180 / 0.35 | fractal character; `ridged` blends toward crests over blobs. `octaves` is a **ceiling** — the number actually used is capped against the raster width |
| `min_px_per_feature` | 3.0 | pixels the finest octave must span. **Detail below the pixel is not detail, it is aliasing** — it folds back as long straight moiré fringes across the terrain |
| `resample` | `"nearest"` | `nearest` \| `barycentric` \| `c1` — see below. **The default blends nothing** |

The first six rows only bite when detail is switched back on. `resample` is live.

> **`--resample` — the default blends nothing.** Both smoothing modes are opt-in, so a
> default raster contains no number the simulation did not produce.

| `--resample` | what it does | cost |
|---|---|---|
| `nearest` *(default)* | each pixel takes the value of the cell it falls in — mesh data unaltered, one cell per pixel, traceable | renders the hexagons |
| `barycentric` | linear over the mesh triangles; exact at cell centres and for a linear field, never overshoots | only C0 — its gradient jumps at triangle edges, which hillshading draws as a herringbone on steep ground |
| `c1` | Shepard blend of per-cell *linear polynomials* for elevation; facet tail (p99.5 / median of the second difference) on a mountain window falls **8808 → 20.1** | one extra k-nearest query; only pays above ~2 px per mesh cell, so pair it with a larger `--width` on `render_world.py` |

> Neither blend is the old inverse-distance weighting, which had zero gradient at every data
> point and so dimpled at each cell centre — 0.345 m of manufactured curvature on a
> perfectly smooth analytic control, against 0.0007 m for barycentric. `c1` also adds no
> blur: it recovers the full mesh peak (10,365 m against barycentric's 10,252 m), where a
> smoothing kernel at σ=0.85 cell spacings cost 528 m. Elevation is the only field offered
> `c1` — it is the only one whose derivative anyone looks at. The land mask and biome codes
> are always nearest, categorical values being unaverageable.

> **Do not apply amplification to the simulation mesh.** It perturbs elevations, which
> changes flow receivers, which rewires the drainage network — measured as θ moving
> 0.512 → 0.603. It is an output-side operation; metrics belong on the pre-amplification field.

---

## Validating a world

`terrain.metrics.report` computes the diagnostics, and the same code runs on real DEM
tiles via `terrain.dem.load_window`. Reference values are measured over **nine** SRTM
1-arcsec tiles — Appalachians, Olympics, Pyrenees, Sahara, Andes, Tien Shan, Amazon,
Mindanao, Uintas — each a 63 km window:

These figures are the small planet's.

| metric | SRTM, 9 tiles | typical generated |
|---|---|---|
| slope–area concavity θ, per basin | 0.293 ± 0.131 (102 basins) | **0.341 ± 0.003** at n=785 |
| slope–area concavity θ, whole window | 0.311 ± 0.139 (range 0.130–0.516) | planet-wide: too seed-noisy to quote |
| Hack exponent h | 0.513 ± 0.057 | 0.560 ± 0.016 |
| Horton bifurcation Rb | 5.87 (range 4.67–6.95) | ~5.1, not re-measured |

The generated θ and Hack figures are seeds 42, 1 and 149 with the settings under
[Stages 2 & 4](#stages-2--4--erosion--stage2lemparams). `scripts/world_stats.py` prints them,
with the land, climate and water shares, for any saved worlds side by side.

The per-basin row is at a **40-cell (0.344 km²)** channel threshold, matching the generated
figure it sits beside; the whole-window row is at the **1.0 km²** `validate_metrics.py` uses
on SRTM. θ is threshold-sensitive, so quote the threshold with it — at 0.344 km² the
whole-window mean falls to 0.236, because on a 30 m DEM that threshold drags the hillslope
limb into the fit. **Compare per-basin against
per-basin and use more than one tile** — this table used to read "SRTM east 0.516" against
the generated 0.285 and call the difference the largest open gap in the project. It was
neither: about 0.12 of it was per-basin-vs-whole-window, and the rest was that east is the
highest-θ tile of the nine. **Measure θ per basin, not planet-wide** — uplift varies across a
world, and that variation lands in a global regression. **Judge worlds by the mesh metrics,
not by the exported raster**: at ~5 km/px against SRTM's 30 m, no raster window is both wide
enough for three decades of drainage area and small enough to avoid equirectangular
distortion.

## Cell size

**This section is about the small planet (`--size small`).** Earth-size cells are 9.81 km
apart; [earth-radius.md](earth-radius.md) covers what that changes, and the
[land shares](#format-3-what-an-earth-size-cell-says-about-itself) stand in for the detail a
10 km cell cannot show.

The grid is dimensionless. Radius only scales `arc_dist`, `edge_len` and `area`, so moving
from 9.77 km cells to 100 m changed no graph algorithm and no topology. What it changed is
**which processes sit above the grid scale**.

The number that decides that is not the angle of repose — it is the channel head. Real
channels initiate at drainage areas of 0.01–1 km². A cell at 9.77 km was **82.7 km²**, so
every land cell already carried more drainage than a channel head needs: there was no
hillslope domain anywhere in the world, and `D` was a numerical smoother rather than soil
creep. A cell at 100 m is **0.0086 km²**, below the threshold, so hillslopes exist.

**Measured, at n=384 over 400 steps.** With `D=0` slope falls monotonically with drainage
area from the very first bin — no hillslope regime, which is what the whole 9.77 km world
looked like. With `D=0.02` the slope–area curve has a hump: slope *rises* over 1→4 cells,
peaks at the channel head, then falls as `A^-θ`. That rising limb is the convex hillslope.

| D | channel head | θ (fluvial limb) | r² | sub-steps |
|---|---|---|---|---|
| 0.00 | none — monotonic | 0.457 | 0.991 | — |
| 0.01 | 0.021 km² | 0.402 | 0.927 | 10 |
| **0.02** | **0.034 km²** | **0.362** | 0.907 | 20 |
| 0.05 | 0.056 km² | 0.267 | 0.748 | 48 |

Every channel head there is inside the real 0.01–1 km² band, so that criterion does not
pick between them. `D=0.02` is the chosen trade.

**The drainage structure at production is good.** Measured on n=785 worlds made before rock,
deposition and the new uplift (θ is 0.341 now, and the other two rows have not been repeated):

| measurement | 9.77 km cells | 100 m cells | real terrain, 9 SRTM tiles |
|---|---|---|---|
| land cells that are local maxima | 4.40% | **0.502%** | 0.287% mean, range 0.090–0.508% |
| median drainage area | 1.0 cells | **5.98 cells** | 3 cells median, range 2–13 |
| θ per basin, 40 cells | — | **0.286 ± 0.006** | **0.290** median, 102 basins |

That last row read 0.467 (r² 0.90) until it was re-measured on three shipped n=785 worlds.
The old figure predates the climate work — precipitation feeds discharge weight, which feeds
erosion — and it also asserted that θ *rises* with the channel threshold, where it is in fact
flat from 6 cells to 120 and falls beyond. Hack *h* is 0.565 ± 0.007 against a nine-tile
0.513 ± 0.057.

**The real-terrain column is measured, and it did not used to be.** It read 0.14–0.26% and
3–4 px "(SRTM)" for the first two rows and a published 0.4–0.6 band for θ — and this section
concluded from that θ row that "the concavity is not good". Measured per basin at the same
threshold over nine tiles, real terrain gives 0.290 against this world's 0.286. The local
maxima row is quoted as a range rather than a target because the DEM has eight neighbours to
the mesh's six, which biases the generated figure up on its own.

**Quote the per-basin figure, not the planet-wide one.** Across three seeds at n=785,
planet-wide θ at 40 cells came out 0.292 / 0.206 / 0.273 — a coefficient of variation of
17.5%, rising to 35% at a 400-cell threshold — while per-basin θ held 0.291 / 0.279 / 0.288
at 2.2%. A global regression pools basins with different uplift, and how many of each a world
happens to grow is a property of the seed. An earlier version of this section read a
0.444 / 0.346 / 0.271 decline across n=256 / 512 / 785 as a trend; those are planet-wide
figures with one seed each, against a seed sd of 0.045, so the trend is not shown by them.

The first two were recorded in terrain-algorithms.md as *unfixed* — a surface genuinely
rough at the cell scale, with half of all land having no upstream contribution at all. Both
were symptoms of having no hillslope domain, and both resolved with the grid rather than
with any change to the drainage code.

**The channel threshold had to move with it.** `metrics.report` uses one threshold both to
define channels and to fit the slope–area regression, and the regression is only valid on
the fluvial limb. 6 cells of drainage was safely fluvial at 9.77 km cells (500 km²); at
100 m cells 6 cells *is* the channel head, so fitting from there mixes the two regimes and
θ reads 0.392. `generate_world.py` now uses 40 cells.

Three consequences worth knowing before changing anything:

- **Diffusion must be sub-cycled.** The explicit limit is `A_i / (2 D Σ(e_ij/L_ij))`, and
  `Σ(e_ij/L_ij)` is dimensionless, so the limit tracks *cell area* and falls as the square
  of cell size — 239 Myr at 9.77 km, 25 kyr at 100 m, against a 0.5 Myr fluvial timestep.
  `diffusion_substeps` computes the count from the grid; a raw call at a fluvial `dt`
  violates the discrete maximum principle.
- **`U` and `D` are now answerable to each other.** Steady-state hilltop curvature is
  exactly `U/D`. The old `U=1200 m/Myr` with `D=0.05` implies 120 m of convexity *per cell*
  at 100 m — spikes. That inconsistency was always in the parameters; it was invisible only
  while hillslopes were sub-grid.
- **Two classes of length scale, and they scale oppositely.** *Cell-scale* parameters
  (`min_island_area_km2`, `min_lake_area_km2`, `channel_threshold_km3_per_yr`,
  `slope_baseline_km`) are absolute and must **not** be rescaled — cell size no longer
  varies with `n`. *World-scale* parameters (`orogen_decay_km`, `arc_*`, `rift_shoulder_km`,
  `continentality_scale_km`, `valley_smoothing_sphere_fraction`) are fractions of the world
  and **are** rescaled, by `PlateParams.for_radius` and equivalents. Getting one into the
  wrong class is silent: it just makes a fixture at low `n` test the wrong thing.

What this unlocks, with the drop needed for a 33° talus slope as the yardstick: it was
**6,371 m per cell** at 9.77 km, against 8 km of relief in the entire world, so no cell pair
ever qualified. At 100 m it is **65 m**, which ordinary mountain terrain clears. Thermal
talus, cirques, dunes and meanders all move from impossible to viable — none is implemented,
but `tests/test_glacial.py` now pins the geometry so a future grid change cannot quietly
take it back.

---

## Known limitations

### Earth size

Measured on three n=785 worlds, seeds 42, 1 and 149, against the design's targets. The full
table is in [earth-radius.md](earth-radius.md), "Three Earth-size worlds".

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

### Small planet

Recorded with measurements in [terrain-algorithms.md](terrain-algorithms.md). "The three
worlds" are the small planet's seeds 42, 1 and 149 at n=785, December 2026, in that order. They were made just
before the sinking limit became a total for the whole run, which moved peaks by under 1% and
lakes by up to 0.2 points of land at n=256, and has not been run at n=785. Their savanna and
salt-flat figures are the present rules applied to them.

- **Too few lakes:** 0.61, 0.63 and 0.30% of land, against a target of 1 to 4%. Rivers now
  fill basins with sediment, which took over half the lakes at n=256. Stronger ice added
  almost none, and letting basins sink further made a few rift lakes kilometres deep. A `G`
  between 0 and 0.5 was not tried; a lake traps all its sediment at any value above 0.
- **No closed-basin lakes.** None of the 415 lakes on the three worlds is endorheic. They
  covered 0.03% of land or less before, and sediment now fills a dry basin up to its spill.
  `field_salt_flat` marks where they would have been: 0.19, 0.17 and 0.05% of land.
- **Peaks vary twofold between seeds:** 2,425, 1,850 and 3,637 m. The outlier is one dry range
  near the pole; 0.03% of that world's land stands over 3,000 m.
- **Little savanna:** 4.0, 3.4 and 1.7% of land, against roughly 15% on Earth. It needs 5 to 9
  dry months, and most of the seasonal tropics here have 3 or 4, so they come out as tropical
  seasonal forest (6 to 9%). Köppen's savanna climate, Aw, covers 7 to 10%.
- **No groundwater.** Rivers run on the year's rain less evaporation, so a dry season is drier
  than it would be with springs, and there are no oases away from rivers.
- **Clastic sediment is half the land** against a published 38% or so, because volcanic rock and
  basin fill fall short of their shares.
- **The plates are one snapshot.** `terrain/fossil.py` adds one older, invented set of belts.
  Nothing moves through time, and sea level has no history.
- **No subtropical desert belt from circulation.** Needs a vertical dimension the
  surface-only climate model does not have.
- **Precipitation is over-dispersed** — log₁₀ sd **0.60, 0.66 and 0.66** against Earth's
  ~0.45, with the wettest 5% of land taking **49 to 52%** of all land rain against roughly
  15%. It is *not* convergence (the wettest cells have the same incoming advection weight as
  everywhere else); it is the ascent factor and the moisture field multiplying, which is the
  same missing vertical dimension as the item above. Six knobs were swept and none moved it.
  What did was a new source, `river_evaporation`: 2.146 to 0.681 when it was added. The
  anchor is set on Earth's land **median** rather than its mean to make the best of the rest.
- **Biomes remain visibly zonal**, and this is now understood rather than merely observed.
  Adding arid classes outside the tropics widened the desert belt's latitude wander from
  4.4° to 9.9°. Ocean-current heat transport and a seasonal cycle were then both built —
  the two things this entry used to name as the fix — and temperature zonality moved
  0.9926 → 0.9898, which is nothing. **The cause is that the world has no vertical
  dimension to spend.** Land elevation std was 104 m when this was measured (79 to 186 m on the
  three worlds) against Earth's ~800, so
  the lapse rate can contribute 0.68 °C where Earth gives ~5, against a latitude term with
  a std of 13.7 °C. It is not a mistuning and there is no knob: raising uplift is blocked
  by hilltop curvature, which is exactly `U/D` and already implies a 45° basal gradient,
  and reaching Earth's relief by growing the world would take 2.35 billion cells, 382× the
  production budget. (That block used to be argued from the measured slope percentiles
  instead — p99 62.5°, "already past the angle of repose". It should not be: 98.1% of the
  over-steep edges are a land cell against ocean held at base level, so the percentiles
  describe the coastline rather than any hillslope. See `plates.py`.) Relative to
  its own size this world is already **12.7× steeper** than Earth; what it lacks is
  absolute metres, which is precisely what the 100 m cell decision traded away.
- **No meanders, dunes, wave-cut notches or cirques.** All were sub-grid at 9.77 km cells;
  at 100 m all are now above the grid scale, and none is implemented. See
  [Cell size](#cell-size) for the measured thresholds. **Thermal talus is the exception —
  it is implemented and it does almost nothing**, which is the more useful result:
  `stage2.mass_wasting` relaxes any edge past `repose_deg`, and every repose angle from 45°
  to 30° gives the same world. 98.1% of the over-steep edges on this world are land against
  ocean at base level and 1.8% are lake rim, leaving 0.05% that are land-to-land; genuine
  hillslopes run p50 0.9° because `U/D` equilibrium does not put them near failure. It is
  kept on because glacial erosion does create real over-steep land (80 → 4,530 edges),
  almost all of which Stage 5b then floods.
- **Concavity is slightly high.** Per-basin θ is 0.339, 0.340 and 0.345, against **0.290**
  measured the same way over 102 basins in nine SRTM tiles, whose spread is ±0.131. It was
  0.286 ± 0.006 on earlier worlds. Hack *h* is 0.561, 0.575 and 0.543 against a nine-tile
  0.513 ± 0.057. Planet-wide θ is *not* a usable statistic here: it varies with the seed far
  more than per-basin θ does. State per-basin, and state the threshold.
- **The temperature field is short of relief, and the obvious fix does not work.** This
  world's elevation sd of about 100 m gives the lapse rate 0.68 °C of influence where Earth's ~800 m
  gives ~5. `climate_relief_gain` exists to exaggerate the elevation the lapse rate reads and
  **ships at 1.0, disabled**, because at the 7.7 that would close the gap the pipeline raises
  at n=785: land median precipitation collapses to 7.4×10⁻⁶ of the land mean.

  The arithmetic is short enough that it should have come first. Moisture capacity is
  `clip(exp(0.06·(T−15)), 0.05, 4.0)`, which floors at **T < −34.9 °C**. A gain of 7.7 makes
  the lapse term 50 °C per km, so land near 700 m floors and the n=785 peak at 2,289 m is
  cooled by 115 °C. Capacity multiplies the **river-evaporation** source — the only land
  moisture recycling in the model — so it collapses and the continents cannot carry water
  inland.
- **It was validated at n=128, which structurally could not detect that.** The n=128 peak is
  504 m, so the worst cooling was 25 °C and nothing floored; drowning was unmoved and the only
  symptom was the raw windward/leeward ratio slipping from above 1.5 to 1.48, which was read
  as a tolerable cost. **The damage scales with absolute relief, and relief grows steeply with
  world size** — the peak's local exponent runs R^0.57 to R^1.13. Anything that reads elevation
  in metres has to be tested at n=785 or not at all.
- **What survives.** The bookkeeping argument stands: the rescale redenominated every
  world-scale length and missed elevation because it is an emergent field rather than a
  parameter. Every consumer except precipitation took the gain without complaint — Köppen,
  biomes, the glacial ELA and the export were all fine, and drowning did not move at either
  resolution, so `glacial.K` never needed recalibrating. Decoupling the one path
  temperature → capacity → river evaporation would make a large gain viable, at the cost of
  two temperature fields. Nobody should simply raise the number.
- **How wet the interiors are depends on the seed.** Rain more than 8 km inland is 0.26, 0.45
  and 0.32 of the rain within 1 km of the coast. Earth is about 0.33. See
  `climate.river_evaporation`.
- **Erosion drowns some of the land.** On seed 42 land goes from 35.8% of the globe to 33.8%,
  and to 34.5% with the ice switched off, so ice is about a third of it. Median land elevation
  is about 20 m, so ground lowered at all tends to go under.
- **Köppen D is 3 to 5% of land against Earth's 24%.** Continental climates need winters this
  world does not produce — the same relief and continentality shortfall as above.
- **An Earth-sized ice sheet is larger than this world.** Continental glaciation is no
  longer something the model can express. Ice covers 9, 8 and 16% of land, as alpine and polar
  ice, against about 10% on Earth.
