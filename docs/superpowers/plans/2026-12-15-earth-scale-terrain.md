# Earth-scale Terrain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Terrain generates Earth-sized worlds by default, and every land cell says how much of it is valley floor, gentle, steep and cold ground.

**Architecture:** `terrain/scale.py` holds one full set of stage parameters per planet size, and `generate_world.py` passes them to every stage. Rain gains drift and a mean anchor, both off on the small planet. `terrain/shares.py` runs after the final climate and rivers, using numbers fitted on real maps by `scripts/fit_shares.py`.

**Tech Stack:** Python, NumPy, Numba, SciPy, rasterio, pytest. `pyshp` is added in Task 10, with the owner's permission.

**Spec:** `docs/superpowers/specs/2026-12-15-earth-scale-terrain-design.md`

## Global Constraints

- n=785, 6,162,252 cells, radius 6,371 km for Earth size. Tune and judge Earth size at n=785 only.
- `--size small` gives contents identical to commit `33e7bc6`: fields, file format 2 and recorded settings.
- No single run over 2 hours. Long runs go in the background, one at a time.
- `MIN_ANCHOR_RATIO` stays 0.03 and is never waived.
- The fitted floor rule is never changed to hit a target.
- Downloads and installs need the owner's permission at that time, with the exact list and sizes.
- BotWorld5 is not touched.
- The same seed gives the same file twice, so nothing may depend on the clock.
- Python is `C:\Projects\Terrain\.venv\Scripts\python.exe`, written `PY` below. Run from the worktree root.
- New worlds go to `C:\Projects\Data\world_<seed>_e`. Never overwrite a `_v` or `_v3` world.

## Review Focus

1. An old command run without `--size` now builds an Earth-size world. It must say so on its first line of output (Task 1).
2. An Earth-size world whose continents hold cells at or below sea level: floor and band heights must stay finite, and bands in order (Task 7).
3. A world with no lakes, or a land cell entirely ringed by lake: shares still add up (Task 6).
4. A one-cell island, with no land neighbours and no spread of heights (Task 7).
5. Reading a format 2 file with the new code: it loads, with no share fields invented (Task 11).

## Files

| file | responsibility |
|---|---|
| `terrain/scale.py` (new) | the parameter sets for `small` and `earth` |
| `terrain/shares.py` (new) | floor, kinds of land, height bands, climate zones |
| `terrain/realland.py` (new) | true shares of real elevation tiles cut into cell-sized hexagons |
| `scripts/check_earth.py` (new) | a world against the spec's target table |
| `scripts/fit_shares.py` (new) | fits `ShareRules` on real tiles and scores it |
| `terrain/climate.py`, `coupled.py`, `hydrology.py`, `soil.py`, `biomes.py`, `export.py` | small additions, each off by default |
| `scripts/generate_world.py` | `--size`, passing parameters, the shares step |

---

# Part A: Earth-sized worlds

### Task 1: Planet sizes

**Files:** Create `terrain/scale.py`, `tests/test_scale.py`. Modify `scripts/generate_world.py`, `terrain/coupled.py:170-250`, `tests/test_export.py:288-294`, `scripts/tune_mineral_weights.py:29`, `scripts/world_stats.py:102`.

**Interfaces, produces:**

```python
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
    max_passes: int           # 3 small, 6 earth
    settle_m: float           # 0.0 small, 40.0 earth

def small() -> Scale
def earth() -> Scale
def get(name: str) -> Scale
def recorded(params, scale: Scale) -> dict   # a parameter set as the manifest stores it
NEW_SETTINGS: dict[type, tuple[str, ...]]    # fields left out of a small world's record
```

`coupled.run(..., hydro: hydrology.HydrologyParams = None)`; `generate_world.load_or_build(n, radius_km=None)`.

- [ ] **Step 1: Save the baseline.** Before any code change, generate two worlds into the scratchpad with `--n 64 --seed 3 --steps 60` and `--n 64 --seed 3 --steps 60 --preset continents`. Keep both directories until Task 13.

- [ ] **Step 2: Write the failing tests**

```python
def test_small_is_the_stage_defaults():
    s = scale.small()
    assert s.radius_km is None and s.max_passes == 3 and s.settle_m == 0.0
    assert s.lem == stage2.LemParams() and s.climate == climate.ClimateParams()
    assert s.hydrology == hydrology.HydrologyParams() and s.minerals == minerals.MineralParams()

def test_earth_carries_the_spec_values():
    e = scale.earth()
    assert e.radius_km == 6371.0 and e.max_passes == 6 and e.settle_m == 40.0
    assert (e.crust.t_continental_km, e.crust.t_oceanic_km, e.crust.relief_km) == (35.0, 7.0, 3.0)
    assert e.crust.min_island_area_km2 == 1000.0
    assert (e.plates.convergent_thickening_km, e.plates.divergent_thinning_km) == (15.0, 8.0)
    assert (e.plates.u_max_m_per_myr, e.plates.craton_floor_m_per_myr) == (1200.0, 20.0)
    assert (e.lem.n, e.lem.m, e.lem.K, e.lem.D, e.lem.max_subsidence_m) == (2.0, 0.9, 1.14e-8, 0.05, 1500.0)
    assert (e.glacial.K, e.glacial.slope_baseline_km) == (2e-2, 120.0)
    assert (e.glacial.min_flux_km3_per_yr, e.glacial.max_incision_per_step_m) == (1e-2, 25.0)
    h = e.hydrology
    assert (h.endorheic_margin_m, h.channel_threshold_km3_per_yr, h.min_lake_area_km2) == (5.0, 0.5, 400.0)

def test_a_small_world_does_not_record_new_settings():
    # every name in NEW_SETTINGS is absent from recorded(p, small()) and present for earth()

def test_the_erosion_loop_uses_the_hydrology_it_is_given(monkeypatch):
    # record the params hydrology.analyse receives inside coupled.run; assert it is the object passed

def test_the_default_size_is_earth_and_is_announced(tmp_path):
    # subprocess: --n 16 --steps 2 --passes 1, no --size; first stdout line contains "Earth size"
    # manifest grid.radius_km == 6371.0 and params["size"] == "earth"
```

- [ ] **Step 3: Run** `PY -m pytest tests/test_scale.py -v`. Expected: FAIL, no module `terrain.scale`.

- [ ] **Step 4: Implement.** `earth().lem.G` starts at 0.0; Task 5 tests 0.5. `load_or_build` at Earth radius stretches the cached small grid as `spikes/earth_radius.py:load_grid` does, and saves no second file. `--size` has choices `earth` and `small`, default `earth`. Flags and presets override the size's crust and plate values. Every stage call in `generate_world.py` gets its parameters from the scale, including `coupled.run`, both `hydrology.analyse` calls, `glacial.erode`, `glacial.ice_cover`, `salt_flat`, `wetness_index`, `minerals.score_world` and `minerals.resources`. The manifest records what ran. Only Earth worlds record `"size"`. The two other scripts and `test_export.py:288` pass the small size.

- [ ] **Step 5: Prove small is unchanged.** Regenerate both Step 1 worlds with `--size small` added. Compare every array in `world.npz` with `np.array_equal` (`equal_nan=True` for floats), `_params_json` as parsed JSON, and `manifest.json` without its `files` paths. Expected: no differences.

- [ ] **Step 6: Run** `PY -m pytest tests -q`. Expected: all pass. **Commit:** `feat: planet sizes, with Earth size the default`.

### Task 2: Rain

**Files:** Modify `terrain/climate.py` (`ClimateParams`, `precipitation`, `_annual_anchor_scale`), `terrain/scale.py`. Create `spikes/earth_rain.py`. Test `tests/test_climate.py`.

**Interfaces, produces:** `ClimateParams.rain_drift_km: float = 0.0`, `rain_drift_spread: float = 0.0`, `target_mean_precip_mm: float = 0.0`, all three in `NEW_SETTINGS`; and

```python
def drift_rain(precip, nbr, rev, out_w, fall, spread=0.0) -> np.ndarray  # (N,) f64
```

- [ ] **Step 1: Write the failing tests**

```python
def test_drift_over_no_distance_is_todays_rain(world)      # identical arrays at rain_drift_km=0.0
def test_drifting_rain_keeps_its_water(world)              # sums agree to rel 1e-9, spread 0.0 and 0.5
def test_drifting_rain_moves_downwind_by_the_drift_distance():
    # one wet cell in a uniform eastward wind at the equator, n=64, eddy 0:
    # mean eastward displacement weighted by landed rain is within 15% of rain_drift_km
def test_drift_is_in_real_kilometres():
    # the same rain_drift_km on spheres of 65 and 6371 km gives fall = 1 / (1 + drift / spacing) on each
def test_a_mean_anchor_sets_the_land_mean(world)           # target 800: area-weighted land mean 800 within 0.1%
def test_the_degenerate_anchor_is_refused_with_a_mean_anchor_too(world)   # ValueError, as at line 462
```

- [ ] **Step 2: Run them.** Expected: FAIL, unexpected keyword `rain_drift_km`.

- [ ] **Step 3: Implement.** Drift runs on `precip` after the last `_advect_step`, before any anchoring:

```
aloft = precip
repeat:  landed += fall * aloft
         rest = (1 - fall) * aloft
         aloft = gather of rest through w, where w = (1 - spread) * out_w + spread / degree
         any share of a row of w that does not sum to 1 lands where it is
until aloft.sum() < 1e-12 * precip.sum();  then landed += aloft
```

`fall = 1 / (1 + rain_drift_km / spacing_km)`, which makes the mean distance equal `rain_drift_km`. Unlike the other lengths in this class it does **not** scale with the radius; say so in its comment. Drifting all rain, not only the orographic part, is deliberate: the rest varies smoothly, so drift hardly moves it. With `target_mean_precip_mm > 0`, `_annual_anchor_scale` returns target ÷ mean after the same ratio check.

- [ ] **Step 4:** Set Earth values: `orographic_coeff=4e-4`, `rain_drift_km=20.0`, `target_mean_precip_mm=800.0`, `river_runoff_mm=330.0` (50,827 km³ over the test world's 153 million km² of land).

- [ ] **Step 5: Measure on the saved world.** `spikes/earth_rain.py` loads `data/earth_retuned_n2_n785_s42.npz`, solves the climate once per listed setting, and prints the spec's Part 2 rows plus the Köppen B share. About 2 minutes a solve. It must also print the first-solve ratio on raw crust.

Pass: neighbours differing 2× or more ≤ 5%; wettest 1% ≤ 7,000 mm; total flow 30,000–60,000 km³; Köppen B 20–40%; ratio ≥ 0.03. If neighbours fail, try `rain_drift_spread` 0.25 and 0.5, then drift 10 and 30 km. If only dry climate fails, try a mean of 900 and 1,000 mm. **If nothing passes, stop for the owner.**

- [ ] **Step 6: Run** the whole suite, repeat Task 1 Step 5, record the table in `earth-radius.md`. **Commit:** `feat: Earth-size rain drifts downwind and is anchored on its mean`.

### Task 3: Cutoffs that belong to the small planet

**Files:** Modify `terrain/scale.py`, `earth-radius.md`. Test `tests/test_scale.py`.

- [ ] **Step 1: Write the failing test**

```python
def test_earth_uplift_cutoffs_keep_their_place():
    s, e = scale.small(), scale.earth()
    assert e.minerals.coal_max_uplift == 100.0      # 5 x the craton floor, as on the small planet
    assert e.minerals.old_belt_max_uplift == 360.0  # 0.3 x the uplift ceiling, likewise
    for x in (s, e):
        assert x.minerals.coal_max_uplift == 5 * x.plates.craton_floor_m_per_myr
        assert x.minerals.old_belt_max_uplift == 0.3 * x.plates.u_max_m_per_myr
```

- [ ] **Step 2:** Run it (FAIL), set the two values, run it again (PASS).
- [ ] **Step 3: Audit the rest.** Add a table to `earth-radius.md` with one row for each fixed cutoff on slope, area, distance, uplift or river width in `minerals.py`, `hydrology.py`, `flow.py`, `lithology.py`, `soil.py`, `biomes.py` and `metrics.py`: name, value, what it does at Earth size, and *rescaled*, *moved to shares* (soil's 0.25 slope, `RIPARIAN_WIDTH_M`; Task 11) or *fine, because…*. Any further rescaling gets an assertion in the test above.
- [ ] **Step 4: Commit:** `fix: uplift cutoffs for minerals follow the planet's size`.

### Task 4: Run until settled, and check against the targets

**Files:** Modify `terrain/coupled.py`, `scripts/generate_world.py`. Create `scripts/check_earth.py`, `tests/test_check_earth.py`. Test `tests/test_coupled.py`.

**Interfaces, produces:** `coupled.run(..., max_passes: int = None, settle_m: float = 0.0)`; `check_earth.measure(grid, fields, meta, baseline=None) -> dict[str, float]`; `check_earth.TARGETS: dict[str, tuple[float, float]]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_passes_stop_once_settled(setup)          # settle_m=1e9, passes=2, max_passes=5 -> 2 passes
def test_passes_go_on_until_the_limit(setup)      # settle_m=1e-9, passes=2, max_passes=4 -> 4 passes
def test_without_a_settling_limit_nothing_changes(setup)   # elevation identical to run(passes=2)
def test_measure_on_a_made_up_world():
    # n=16 Earth grid with hand-set elevation, rain and discharge: exact peak, area-weighted mean
    # and SD, total and largest flow, neighbour-jump share, and river share
def test_every_spec_target_is_present():
    # TARGETS holds the numeric rows of the spec's table with the same bounds
```

- [ ] **Step 2:** Run them (FAIL), then implement. `passes` is the minimum. `CoupledResult.passes` is the number run. The manifest records passes run and the last pass's change. Total flow is the sum of runoff × area over land, as in the spec's table. Rows that need shares print "not yet" when the fields are absent. `--baseline DIR` adds the land-share and minerals comparison against a `_v3` world.
- [ ] **Step 3:** Run the whole suite. **Commit:** `feat: erosion runs until it settles, and a check against the Earth targets`.

### Task 5: Baseline, deposition and tuning

**Files:** Modify `terrain/scale.py`, `earth-radius.md`. No new code unless a run shows a bug.

Every run uses: `PY scripts/generate_world.py --n 785 --seed 42 --preset continents --target-land-fraction 0.35 --continental-fraction 0.39 --crust-frequency 1.1 --out C:/Projects/Data/world_42_e`, in the background, followed by `check_earth.py` with `--baseline C:/Projects/Data/world_42_v3`. Keep each run's check output and settings as a row in `earth-radius.md`. Keep only the best world on disk.

- [ ] **Step 1: Baseline run,** with `G` = 0.
- [ ] **Step 2: Deposition run,** with `G` = 0.5 and nothing else changed. Check that heights are finite and that less than 1% of starting land is more than 100 m below the sea.
- [ ] **Step 3: Choose.** Keep `G` = 0.5 if the troughs fill and no run passes 2 hours. Otherwise set `G` = 0 and lower `max_subsidence_m` to 300.
- [ ] **Step 4: Tune,** at most 6 runs, changing only what the spec's Part 3 lists. Change one thing at a time unless two act on different targets. Peaks and mean height both fall as `K` rises. `craton_floor_m_per_myr` and belt width move mean height more than peaks. If a run would pass 2 hours, lower `max_passes` and report how far the world was from settling.
- [ ] **Step 5: Wetland cutoff.** If wetlands fall outside 5–8% of land on the best run, set `hydrology.wetland_wetness` for Earth from that world's own wetness quantiles. This needs no new run.
- [ ] **Step 6:** Update `tests/test_scale.py` to the final values, record the result and the settings that won. **Commit:** `feat: Earth-size erosion tuned on seed 42`.
- [ ] **Gate:** if a target that must hold is still missed, stop for the owner with the table.

---

# Part B: what is inside a cell

Tasks 6–9 need only Task 1 and can be done before Task 5.

### Task 6: Valley floor

**Files:** Create `terrain/shares.py`, `tests/test_shares.py`.

**Interfaces, produces:**

```python
KINDS = ("floor", "gentle", "steep", "cold")

@dataclasses.dataclass(frozen=True)
class ShareRules:             # provisional until Task 10 replaces them
    width_km: float = 0.2     # floor width at 1 m3/s on level ground
    width_power: float = 0.4
    confine_m: float = 100.0  # neighbour spread that halves the width
    river_length: float = 1.0 # river length in a cell over the step to its receiver
    reach_m: float = 2.0      # how far above its river a floor may lie at 1 m3/s
    reach_power: float = 0.3
    shore_km: float = 0.5
    spread_gain: float = 0.8  # height spread inside a cell over the spread between neighbours
    profile_power: float = 1.5
    steep_m: float = 150.0    # inside spread at which 63% of dry ground is steep
    steep_power: float = 1.0
    rain_gain: float = 0.9    # log-rain spread inside a cell over the spread between neighbours

def neighbour_spread_m(z, nbr) -> np.ndarray             # SD over a cell and its neighbours, sea as 0
def floor_width_km(flow_m3s, spread_m, rules) -> np.ndarray
def valley_floor(grid, z, land, lake, receiver, discharge_km3, rules) -> tuple[share, width_m, river]
    # (N,) f64 0..1; (N,) f32 own river's width before spilling; (N,) i32 source cell, -1 if none
```

- [ ] **Step 1: Write the failing tests**

```python
def test_more_flow_never_narrows_a_floor()           # flows 0.01..1e5 m3/s at spreads 0, 50, 500 m
def test_steep_country_narrows_a_floor()
def test_a_small_streams_share_is_width_times_length_over_area()   # rel 1e-6, one river, no spill
def test_a_wide_floor_spills_onto_low_ground()       # 30 km wide on a plain: neighbours > 0, river id = source
def test_spill_stays_below_its_height_limit()        # ground above z_river + reach_m * Q**reach_power gets none
def test_spill_never_enters_water()                  # sea and lake cells stay 0, and do not pass floor on
def test_spill_is_connected()                        # low ground behind a ridge gets none
def test_the_larger_river_names_a_shared_floor()     # two rivers reaching one cell
def test_a_desert_cell_keeps_a_through_rivers_floor()   # same cell without the river: share < 0.005
def test_a_lakeshore_has_a_strip_of_floor()          # edge_len * shore_km / area; river id is the lake cell
def test_share_stays_within_the_cell()               # random worlds: 0 <= share <= 1, and 0 off dry land
def test_a_cell_ringed_by_lake_and_a_world_with_no_lakes()
```

- [ ] **Step 2: Run.** Expected: FAIL, no module `terrain.shares`.
- [ ] **Step 3: Implement.** Width = `width_km * Q**width_power / (1 + spread / confine_m)`, with 1 km³/yr = 31.69 m³/s. Own share = width × `river_length` × step to receiver ÷ area, plus lakeshore. Spilling is a Numba loop:

```
for each land river cell c with width/2 > spacing/2, greatest flow first, ties to the lower id:
    walk outward from c over land cells that are not lake and have z <= z[c] + reach_m * Q**reach_power
    cover(j) = clip((width/2 - (distance(c, j) - spacing/2)) / spacing, 0, 1);  do not go on past cover 0
    where cover(j) > spilled[j]:  spilled[j] = cover(j), source[j] = c
share = spilled + (1 - spilled) * min(own, 1)
river = source where spilled >= (1 - spilled) * own, else the cell itself, or the lake cell where shore is the larger part
```

- [ ] **Step 4:** Run (PASS). Time it at n=785 on the saved world: it must take under 60 s. **Commit:** `feat: valley floor from river flow`.

### Task 7: Height bands and the other three kinds

**Files:** Modify `terrain/shares.py`, `tests/test_shares.py`.

**Interfaces, produces:**

```python
def profile_mean(a, b, power) -> np.ndarray      # mean of the profile over ranks a..b
def heights_inside(z, spread_m, floor_share, rules) -> tuple[floor_height_m, band_height_m]   # (N,), (4, N) f32
def split_dry_ground(z, spread_m, floor_share, warmest_month_c, rules) -> tuple[gentle, steep, cold]
def to_u16(parts) -> np.ndarray                  # (4, N), largest remainder, sums to 65535
```

- [ ] **Step 1: Write the failing tests**

```python
def test_the_profile_has_mean_zero_and_unit_spread()         # powers 0.5, 1, 1.5, 3
def test_bands_rise_and_average_back_to_the_cell()
    # share * floor + (1 - share) * bands.mean(0) == z within 0.01 m; shares 0, 0.1, 0.5, 1
def test_low_coasts_and_ground_below_the_sea_stay_finite_and_ordered()   # z of -5, 0, 1 m; spread 200 m
    # and no band or floor of a cell at z >= 0 lies below 0
def test_a_one_cell_island_has_level_bands()                 # spread 0
def test_cold_ground_is_the_part_above_the_tree_line()
    # warmest month 16.5 C at z=1000: ground above 2000 m is cold; all warm -> 0; all below 10 C -> all dry ground
def test_floor_in_a_cold_cell_stays_floor()
def test_steeper_country_has_more_steep_ground()
def test_shares_add_up_exactly()                              # 1e5 random cells: sums all 65535
```

- [ ] **Step 2: Run** (FAIL), then implement. Ground rank `u` runs 0 to 1 from lowest to highest. The profile is `q(u) = (u**p - 1/(p+1)) / s`, with `s = sqrt(1/(2p+1) - 1/(p+1)**2)`; its mean over `a..b` is `((b**(p+1) - a**(p+1)) / ((p+1)(b-a)) - 1/(p+1)) / s`. Floor takes ranks 0 to its share, and the bands take the rest in four equal parts. Inside spread = `spread_gain * spread_m`, limited so that `q(0)` does not put ground below 0 where `z >= 0`. Cold starts at height `z + (warmest_month_c - 10) / 0.0065`, turned into a rank by inverting `q`. Steep share of the remainder = `1 - exp(-(inside / steep_m)**steep_power)`.
- [ ] **Step 3:** Run (PASS). **Commit:** `feat: height bands and kinds of land inside a cell`.

### Task 8: Climate zones inside a cell

**Files:** Modify `terrain/shares.py`, `tests/test_shares.py`.

**Interfaces, produces:** `zones(grid, z, land, lake, floor_share, floor_height_m, band_height_m, temperature_season, precipitation_season, precipitation_mm, rules) -> tuple[zone_code, zone_share]`, `(3, N)` i8 and u8. Empty places are code −1, share 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_uniform_cell_has_one_zone_the_cells_own()      # equals koppen.classify, share 255
def test_a_tall_cell_mixes_zones_by_height()              # warm base, bands to 4000 m: two or more, largest first
def test_uneven_rain_mixes_zones_on_flat_ground()
def test_zone_shares_add_up_to_255()                      # every dry land cell; 0 and -1 elsewhere
```

- [ ] **Step 2: Run** (FAIL), then implement: five heights (floor and four bands, weighted by area) × three rain levels at `exp(-√3 s)`, 1, `exp(+√3 s)` with weights 1/6, 2/3, 1/6, divided by their weighted mean so the cell keeps its rain. `s` is `rain_gain` × the SD of log rain over the cell and its land neighbours. Temperature shifts by 6.5 °C per km from `z`. Work in `koppen.CHUNK` pieces over dry land only.
- [ ] **Step 3:** Run (PASS). At n=785 it must take under 3 minutes. **Commit:** `feat: climate zones inside a cell`.

### Task 9: True shares from a real elevation tile

**Files:** Create `terrain/realland.py`, `tests/test_realland.py`.

**Interfaces, produces:**

```python
@dataclasses.dataclass
class CutTile:                 # one entry per whole hexagon
    z, neighbour_spread_m, inside_spread_m, floor, gentle, steep, flow_m3s: np.ndarray
def floor_reach_m(upstream_km2) -> np.ndarray
def cut_tile(z_90m, lat, lon, reaches, hex_km=9.81) -> CutTile
    # reaches: list of (lonlat (k, 2), upstream_km2, flow_m3s)
```

- [ ] **Step 1: Write the failing tests on made-up land**

```python
def test_a_flat_bottomed_valley_is_measured()       # 2 km floor between 20 degree walls: floor share within 10%
def test_a_river_from_outside_the_tile_keeps_its_size()   # flow comes from the reach, not from the tile's area
def test_slope_splits_gentle_from_steep_at_8_5_degrees()
def test_only_whole_hexagons_count()
def test_sea_and_missing_heights_are_left_out()     # hexagons over 5% sea or missing are dropped
```

- [ ] **Step 2: Run** (FAIL), then implement. Reaches draining at least 83 km² are burned in at the lowest ground within 500 m of their line. Each 90 m cell follows the flow (`flow.route` on the window's 8-way graph, as in `dem.py`) to the channel it drains to. True floor is ground no more than `floor_reach_m` above that channel and no steeper than 2°. `floor_reach_m` is the published relation `h = a·A**0.3`. Take `a` and its units from Nardi et al. 2019 (GFPLAIN), and cite it in the docstring. Slope is measured over 90 m. Hexagons are regular, 9.81 km between centres.
- [ ] **Step 3:** Run (PASS). **Commit:** `feat: measure true land shares on real elevation`.

### Task 10: Fit the rules to real land

**Files:** Create `scripts/fit_shares.py`, `terrain/share_rules.json`, `tests/test_fit_shares.py`. Modify `terrain/shares.py` (`ShareRules.fitted()` reads the JSON), and the `pip install` line at `README.md:24` (add `pyshp`).

- [ ] **Step 1: STOP for permission.** Give the owner the exact list: 12 Copernicus GLO-30 tiles with URLs and sizes, the HydroRIVERS regional files they need, and `pyshp`. Cover plains, hills, high mountains, deserts and large floodplains. Mark 8 for fitting and 4 for checking, each group holding plains, mountains and a large floodplain. Download only after a yes, into an empty `C:\Projects\Data\realland\`.
- [ ] **Step 2: Write the failing tests**

```python
def test_the_fit_recovers_rules_that_made_the_data()      # synthetic CutTiles from known ShareRules: each within 10%
def test_the_score_is_the_area_in_the_wrong_kind()        # hand-worked example over floor, gentle and steep
```

- [ ] **Step 3: Implement** `fit(tiles) -> ShareRules` and `score(rules, tiles) -> dict`, using `scipy.optimize.least_squares` in three separate fits: floor width, inside spread and profile, then steep share. Real-land floor comes from own rivers and spill together, so compare total floor per tile as well as per hexagon. `rain_gain` and `shore_km` stay as they are, because these maps cannot fit them.
- [ ] **Step 4: Fit and check.** Print on the 4 unseen tiles: area in the wrong kind against assuming the average mix; typical inside-spread error; total floor error. Pass: at least a third less area wrong, spread within 30%, floor within a quarter.
- [ ] **Step 5: Does the model's land resemble real land?** Print the median and 90th percentile of `neighbour_spread_m` for plains and mountains, for the tiles and the best Task 5 world. Pass: medians within half.
- [ ] **Step 6:** Commit the script, the JSON (numbers, tile names, scores) and a section in `earth-radius.md`, never the maps. **Commit:** `feat: share rules fitted on real land`.
- [ ] **Gate:** if Step 4 or 5 fails, stop for the owner.

### Task 11: Ship the shares

**Files:** Modify `terrain/export.py`, `terrain/soil.py`, `terrain/biomes.py`, `terrain/shares.py`, `scripts/generate_world.py`, `scripts/check_earth.py`. Tests `tests/test_export.py`, `tests/test_soil.py`, `tests/test_biomes.py`, `tests/test_shares.py`.

**Interfaces, produces:** `shares.compute(grid, z, land, lake, receiver, discharge_km3, temperature_season, precipitation_season, precipitation_mm, rules) -> dict[str, np.ndarray]`, keyed by the spec's field names. `export_world(..., shares: dict = None)`. `soil.classify(..., steep_share=None)`. `biomes.classify(..., riparian=None)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_shares_reach_the_archive(tmp_path)
    # names, dtypes and shapes exactly as the spec's Part 5; format 3; sums 65535 and 255 on dry land
def test_everything_is_zero_off_dry_land()           # except floor_river and zone_code, which are -1
def test_a_small_world_is_still_format_2(tmp_path)   # --size small: no share fields
def test_a_format_2_file_still_loads()               # meta["format"] == 2, no share_* keys
def test_steep_share_decides_thin_soil_when_given()  # >= 0.5 of the dry ground is THIN; slope is ignored
def test_a_riparian_mask_replaces_the_width_rule()
def test_an_earth_world_repeats_exactly(tmp_path)    # --size earth --n 16 twice: identical arrays
```

- [ ] **Step 2: Run** (FAIL), then implement. The order in `generate_world.py` becomes hydrology, shares, biomes, soil. Riparian at Earth size is dry country whose floor share is at least 0.5. `save_native` writes format 3 only when shares are given. The manifest gains `"shares"`: the rules, their tiles, and the share of land in each kind. `check_earth.py` fills in its remaining rows. Floor of rivers draining 1,000 km² or more means cells whose `floor_river` has `drainage_km2 >= 1000`. Mountain cells are those with `neighbour_spread_m >= 300`.
- [ ] **Step 3:** Run the whole suite and repeat Task 1 Step 5. **Commit:** `feat: Earth worlds ship land shares, height bands and climate zones`.

### Task 12: Three seeds

- [ ] **Step 1:** Generate seeds 42, 1 and 149 with the Task 5 command, one at a time, into `C:/Projects/Data/world_<seed>_e`, each checked against its `_v3` baseline.
- [ ] **Step 2:** On each, check that most mountain cells have some floor, that at most a tenth are more than a fifth floor, and that each of the three largest rivers has a connected floodplain at least 3 cells wide somewhere. Map floor share for each and look at it.
- [ ] **Step 3:** Record the table in `earth-radius.md`. **Commit:** `docs: three Earth-size worlds against their targets`. **Gate:** on any miss, report it to the owner with the cause. Do not bend the floor rule.

### Task 13: Documentation and viewer

**Files:** Modify `README.md`, `earth-radius.md`, `viewer/app.js`, `viewer/index.html`, `scripts/view_worlds.py`.

- [ ] **Step 1: Viewer.** Add a layer for each of the four shares, and show all four plus the floor width in the cell readout. A format 2 world shows these layers as unavailable. Check in the browser with one `_v3` and one `_e` world: no console errors.
- [ ] **Step 2: README.** `--size`, the new fields, run time and memory as measured, and `--size small` in every command meant for the small planet. Rewrite the parts that say cell size is fixed at 100 m.
- [ ] **Step 3:** Update the recommendation in `earth-radius.md`. Add the spec's "What BotWorld5 would need" list to the README's output section as notes for readers of format 3.
- [ ] **Step 4:** Run the whole suite, and Task 1 Step 5 one last time. **Commit:** `docs: Earth size, and what a cell now says about itself`.
