# Landform Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove straight basin sides and grid-following rivers from Earth-size worlds, and settle the eight open decisions.

**Architecture:** A new `plates.influence` averages nearby boundaries; uplift, crust thickness and rocks read it. A per-edge `ease` array on the grid steers `flow.route`. Climate gains a land-share term. All are new settings, off by default, on in `scale.earth()`.

**Tech Stack:** Python, numpy, numba, scipy, pytest.

**Spec:** docs/superpowers/specs/2026-12-17-landform-fixes-design.md

## Global Constraints

- The small planet stays bit-identical; new settings are listed in `scale.NEW_SETTINGS`.
- Results do not depend on the thread count.
- No run over 2 hours; never overwrite a world in `C:\Projects\Data`.
- Python is `C:\Projects\Terrain\.venv\Scripts\python.exe`.

## Review Focus

- A cell beyond the uplift reach: gets only background uplift, no NaN from empty weights.
- A world with no closing, or no boundary of some type: influence 0, not an error.
- A flat filled lake with `ease` on: every cell still drains out, no loops.
- A world loaded from file: its stored receivers are used, not re-routed without the ease.
- Floor in a cell with no river flow and dry air: watered share 0, never above the floor.

### Task 1: Blend boundary influence

**Files:** Modify `terrain/plates.py`, `terrain/stage1.py`, `terrain/lithology.py`, `terrain/scale.py`; Test `tests/test_plates.py`, `tests/test_scale.py`

**Interfaces:** Produces `plates.Influence(collision, arc, load, opening, sliding, dist_km)`, all (N,) f32; `plates.influence(grid, plates, conv, params, seed, cells=None) -> Influence`; `derive_uplift(..., influence=None)`, `foreland(..., influence=None)`; `PlateParams.blend_km=0.0, blend_share=0.0, wander_km=0.0` (true km; `blend_km` 0 is off); `TectonicCrust.influence`.

- [ ] Tests: values lie within the range of the boundaries' own; a uniform closing boundary gives the unblended uplift within 5%; steps over 200 m/Myr on an n=64 Earth-radius world fall by half or more; no NaN beyond reach; off by default gives the same arrays as before.
- [ ] Run, expect failure; implement; run, expect pass; commit.

### Task 2: Ease of crossing

**Files:** Modify `terrain/flow.py`, `terrain/grid.py`, `terrain/stage2.py`, `terrain/coupled.py`, `terrain/glacial.py`, `terrain/hydrology.py`, `terrain/metrics.py`, `terrain/scale.py`, `scripts/generate_world.py`; Test `tests/test_flow_metrics.py`

**Interfaces:** Produces `flow.crossing_ease(neighbours, seed, sigma) -> (N, k) f32`, symmetric; `flow.route(..., ease=None)`; `Grid.ease` (None by default, never saved); `LemParams.crossing_spread: float = 0.0`.

- [ ] Tests: symmetric; same for the same seed; `ease=None` and all-ones give today's receivers; on a smooth tilted plane at sigma 2 steps keeping direction fall below 60% from over 90%; a filled basin drains with no loop.
- [ ] Run, expect failure; implement; run, expect pass; commit.

### Task 3: Temperature

**Files:** Modify `terrain/climate.py`, `terrain/shares.py`, `terrain/scale.py`, `scripts/generate_world.py`, `scripts/check_earth.py`; Create `scripts/fit_temperature.py`; Test `tests/test_climate.py`, `tests/test_shares.py`, `tests/test_scale.py`

**Interfaces:** Produces `climate.land_share(grid, land, scale_km) -> (N,) f64`; `ClimateParams.land_share_km=0.0, seasonal_land_share=0.0`; `shares.compute(..., lapse_c_per_km=6.5)`.

- [ ] Tests: land share is 1 on an all-land globe, 0 on all sea, higher mid-continent than on an islet; two cells at one latitude and coast distance swing less where land is scarce; the cold share follows the lapse given.
- [ ] Run, expect failure; implement; refit with `scripts/fit_temperature.py`; set values; commit.

### Task 4: Watered floor, default grid, leftovers

**Files:** Modify `terrain/shares.py`, `terrain/export.py`, `scripts/generate_world.py`, `scripts/check_earth.py`, `scripts/view_worlds.py`, `README.md`, `tests/test_export.py`, `tests/small_world_n16.json`

**Interfaces:** Produces `shares.watered_floor(grid, floor_share, floor_river, discharge_km3, lake, precipitation_mm, pet_mm) -> (N,) f64`; field `share_floor_watered` u16, at most `share_floor`.

- [ ] Tests: wet climate gives the whole floor; a dry cell with no flow 0; a great river in a desert the whole floor; lakeshore watered; `--n` default by size; the guard notices one changed cell.
- [ ] Run, expect failure; implement; run the whole suite; commit.

### Task 5: Seed 42 at full size

- [ ] Run `world_42_f` (about 45 min); run `check_earth.py` and the river table; retune `K` (peak 10,450 m or less, land mean 300-500 m) with at most two more runs; report the largest river to the owner.

### Task 6: Seeds 1 and 149, documents, final review

- [ ] Make both worlds; check; write results in `earth-radius.md` and `README.md`; whole suite; independent review; fixes.
