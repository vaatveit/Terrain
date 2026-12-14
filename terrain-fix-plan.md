# Terrain Fixes and Modelling Gaps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix review errors 3–11, the minor errors and the performance problems, and fill the modelling gaps, in an order that keeps every step testable.

**Architecture:** Performance goes first, because it must not change any output and it makes every later run cheaper. Bug fixes follow, then the modelling gaps, each behind its own test. All recalibration waits for one phase at the end, so the expensive n=785 runs happen once.

**Tech Stack:** Python 3.14, NumPy, Numba, SciPy (`cKDTree`), pytest.

**Spec:** [terrain-review.md](terrain-review.md). Item codes (3–11, M1–M3, P1–P7, G1–G5, H1–H4, C1, L1–L3) are its codes.

**Status:** In progress; ticked tasks are done. Written 2026-12-13 at commit `a083bbb`. Tick boxes and commit as tasks finish, so this file is always the record of progress.

## Global Constraints

- Python is `C:\Projects\Terrain\.venv\Scripts\python.exe` (below: `PY`). Tests: `PY -m pytest tests -q`. The whole suite takes about 10 minutes; run only the named files inside a task and the whole suite at the end of a phase.
- **Ask before any n=785 run or timing job.** The computer is shared and can be heavily loaded. Everything before Phase 5 is proved at n ≤ 256.
- `C:\Projects\Data` holds nine saved worlds. Read them; never write there.
- Cell size is 100 m at every n. World-scale lengths scale with the radius (`PlateParams.for_radius`, `climate.per_step_relax`); cell-scale lengths do not.
- Every new parameter is a field on an existing `*Params` dataclass with a comment giving its source, or the word *judgement*.
- Do not raise `u_max_m_per_myr`: it is a spent budget (see its comment). Recalibrate relief with `LemParams.K`.
- Commit after every task, with the message style of `git log` and the attribution line.
- The sim is pre-industrial. This plan supplies map inputs; mineral scoring stays in [mineral-plan.md](mineral-plan.md).

## Review Focus

1. **A world saved before this plan is loaded:** it must still load, render and re-score, with no new fields and 12-month rows. Test in Task 6.
2. **`--no-glacial`:** ice cover, biomes and soil must still work. Test in Task 13.
3. **A world with nothing of some kind** (no convergent boundary, no lake, no ice, no ocean crust near a belt): empty masks, not a crash or a NaN. Tests in Tasks 14, 15 and 20.
4. **`--preset continents`:** belts are three times wider, so bands measured from the belt can run past the uplift reach. Test in Task 18.
5. **The first coupling pass:** no discharge and no lakes exist yet. Test in Task 22.

## Decisions taken

Each is the default unless you say otherwise before its task starts.

| # | Decision | Why |
|---|---|---|
| D1 | All work changes the terrain, so **the nine saved worlds cannot be reproduced afterwards**. Tag `worlds-v1` first | Saved worlds rebuild plates and cratons from the seed; Tasks 10 and 17 change that |
| D2 | The archive stores four seasons, not twelve months. `--export-monthly` keeps the old rows | Halves the file. **Any program outside this repo that reads `field_*_monthly*` needs the flag or the new loader** |
| D3 | `field_biome` becomes the monthly classification (Task 27) | Biome shares in the docs stop being comparable; Task 31 re-measures them |
| D4 | River width becomes `7.2·√Q` (Q in m³/s) in both places | Between the two laws now in use. From memory of Moody & Troutman (2002). **Still unverified:** the paper could not be reached in Task 11, nor a source quoting the 7.2. The 0.5 exponent is standard |
| D5 | Old belts add nothing to the terrain; they feed rocks, cratons and minerals only | Same choice as mineral-plan.md, decision 5 |
| D6 | Deposition ships switched on, at the value Task 21 selects | It is the point of error 4 and gap G5 |

## How this relates to mineral-plan.md

That plan works around model gaps with post-processing. This one fixes some of them at source:

| mineral-plan.md item | Here |
|---|---|
| Step 0, belt width ignored in scoring | Done in Task 15 |
| Addition 1, rewind the plates | `plates.paleolatitude`, Task 20 |
| Addition 2, old belts and cratons between them | Task 19 |
| Addition 3, ocean-side or collision | Task 15, same thresholds (2 and 6 km) |
| Addition 5, river-borne sediment | Task 21 gives real thickness |
| Addition 6, rock map | Task 20, and it affects erosion |
| Gap 6, no foreland | Task 18 |
| Additions 4, 7, 8 and all scoring | Stay there |

## Task index

| Phase | Tasks | Output changes? |
|---|---|---|
| 0 Baseline | 1 | No |
| 1 Performance | 2 climate cache (P1), 3 routing buffers (P3), 4 erosion kernels (P4, P5), 5 small items (P7), 6 archive (P6) | No |
| 2 Bugs | 7 anomaly convergence (P2), 8 wind seed (7), 9 monsoon (6), 10 plate rate (11, M1), 11 river width (10), 12 glacier balance (8), 13 one ice (9), 14 lakes (5), 15 polarity (3, G1), 16 deposition operator (4), 17 noise and docstrings (M2, M3) | Yes |
| 3 Geology, hydrology | 18 foreland (G4), 19 fossil epoch (G2), 20 lithology (G3), 21 deposition on (G5), 22 lakes in climate (H1), 23 monthly runoff (H2), 24 wetness (H3), 25 glacier width (H4) | Yes |
| 4 Climate, land cover | 26 Köppen w (C1), 27 monthly biomes (L1), 28 wetland, riparian, ice (L2), 29 soil (L3) | Yes |
| 5 Calibration | 30 n=785 runs, 31 documentation | Yes |

Dependencies: 13 needs 12. 18 needs 15. 19 needs 15. 20 needs 18 and 19. 25 needs 12. 21 needs 16 and 20. 22 needs 14. 28 needs 13, 24 and 27. 29 needs 20, 21 and 28. Everything else is independent within its phase.

---

## Phase 0: baseline

### Task 1: World statistics and a hash

**Files:** Create `scripts/world_stats.py`, `tests/test_world_stats.py`.

**Interfaces — Produces:**
- `stats(grid, fields: dict, meta: dict) -> dict[str, float]`, keys: `land_fraction, peak_m, mean_uplift, basin_theta, hack_h, lake_share, endorheic_lakes, ice_share, median_rain_mm, log10_sd_rain, wettest5_share, interior_coast_ratio, max_discharge, koppen_A..koppen_E, biome_<name>`. Shares are of land area. A missing field gives `nan`.
- `field_hash(fields: dict) -> str`, sha256 over sorted names, dtypes and bytes.
- CLI: `PY scripts/world_stats.py WORLD [WORLD ...] [--hash] [--json OUT]`.

- [x] **Step 1:** Tag the current code: `git tag worlds-v1 a083bbb && git push origin worlds-v1`.
- [x] **Step 2: Write the failing tests**

```python
def test_hash_changes_with_one_value_and_not_with_key_order():
    a = {"x": np.arange(4, dtype=np.float32), "y": np.zeros(3, np.uint8)}
    b = {"y": a["y"].copy(), "x": a["x"].copy()}
    assert field_hash(a) == field_hash(b)
    b["x"][0] += 1
    assert field_hash(a) != field_hash(b)

def test_stats_survive_a_world_with_missing_fields(small_world):   # n=48 grid, elevation + land_mask only
    s = stats(*small_world)
    assert 0 < s["land_fraction"] < 1 and np.isnan(s["koppen_A"])
```

- [x] **Step 3:** Run `PY -m pytest tests/test_world_stats.py -q`. Expected: import error.
- [x] **Step 4:** Implement. Reuse `metrics.report`, `climate._area_median`, `koppen.summary`, `biomes.summary`. "Interior" is ≥ 16 km from the coast, "coast" ≤ 1 km, as in the table in `climate._annual_anchor_scale`.
- [x] **Step 5:** Run the test again. Expected: 2 passed.
- [x] **Step 6:** Record the reference world: `PY scripts/generate_world.py --n 96 --seed 1 --steps 90 --passes 3 --out data/ref96`, then `PY scripts/world_stats.py data/ref96 --hash`. Write the hash here: `ref96 = f985fd68…417840ef`. (`data/` is git-ignored.)
- [x] **Step 7:** Commit.

**The unchanged-output check**, used by Tasks 2–6: regenerate `ref96` and compare the hash. It must match, except where the task says otherwise.

---

## Phase 1: performance, with unchanged output

### Task 2: Compute coastline-only climate work once (P1)

**Files:** Modify `terrain/climate.py` (`_effective_lat`, `wind_field`, `rainout_factor`, `current_field`, `sst_anomaly`, `maritime_anomaly`, `precipitation`, `compute_climate`, `compute_seasons`), `terrain/coupled.py:run`. Test `tests/test_climate.py`.

**Interfaces — Produces:**
```python
class ClimateSetup:
    """Everything the climate derives from grid, land mask and params alone."""
    def __init__(self, grid, land_mask, params: ClimateParams): ...
    coast_distance_km: np.ndarray   # the KD-tree query, once
    rev: np.ndarray                 # _reverse_slots, once
    spacing_km: float
    meander: np.ndarray             # unit fBm field, once; _effective_lat scales and shifts it
    mean_insol: np.ndarray
    def season(self, decl_deg) -> SeasonSetup   # memoised: eq, wind, sst_anomaly, maritime, rainout
```
`compute_climate(..., setup=None)` and `compute_seasons(..., setup=None)` build one when not given, and raise `ValueError` if `setup` was built for another land mask or other params. `coupled.run` builds one before its loop and passes it to every solve.

- [x] **Step 1: Write the failing tests**

```python
def test_a_shared_setup_gives_the_same_climate(world):
    g, z, land = world
    s = climate.ClimateSetup(g, land, climate.ClimateParams())
    a, b = climate.compute_seasons(g, z, land), climate.compute_seasons(g, z, land, setup=s)
    for f in ("temperature_c", "precipitation_mm", "wind", "sst_anomaly_c", "coast_distance_km"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f

def test_the_coastline_work_runs_once_per_setup(world, monkeypatch):
    calls = []
    real = climate._reverse_slots
    monkeypatch.setattr(climate, "_reverse_slots", lambda *a: (calls.append(1), real(*a))[1])
    g, z, land = world
    s = climate.ClimateSetup(g, land, climate.ClimateParams())
    climate.compute_seasons(g, z, land, setup=s)
    climate.compute_seasons(g, z * 0.5, land, setup=s)
    assert len(calls) == 1

def test_a_setup_for_another_coastline_is_refused(world):
    g, z, land = world
    with pytest.raises(ValueError):
        climate.compute_seasons(g, z, ~land, setup=climate.ClimateSetup(g, land, climate.ClimateParams()))
```

- [x] **Step 2:** Run them; expect `AttributeError: ClimateSetup`.
- [x] **Step 3:** Implement. Keep only per-season arrays of shape (N,) in the memo, plus `wind` as float64 (N, 3); do not cache `out_w`, which is 296 MB a season at n=785.
- [x] **Step 4:** Run `tests/test_climate.py tests/test_coupled.py`; expect all pass. Do the unchanged-output check.
- [x] **Step 5:** Commit.

### Task 3: Reuse routing buffers (P3)

**Files:** Modify `terrain/flow.py:route`, `terrain/stage2.py:evolve`, `terrain/glacial.py:erode`. Test `tests/test_flow_metrics.py`.

**Interfaces — Produces:** `flow.RouteBuffers(n)`; `flow.route(..., metrics=True, slope=True, buffers=None)`. With `buffers`, the result's arrays are the buffers and are overwritten by the next call. With `slope=False`, `FlowResult.slope` is `None`.

- [x] **Step 1: Write the failing test**

```python
def test_reused_buffers_give_the_same_routing():   # use the module's existing random-terrain helper
    z1, z2, nbr, arc, area, sink = two_terrains()
    buf = flow.RouteBuffers(z1.size)
    flow.route(z1, nbr, arc, area, sink, buffers=buf)          # dirty the buffers
    a = flow.route(z2, nbr, arc, area, sink)
    b = flow.route(z2, nbr, arc, area, sink, buffers=buf)
    for f in dataclasses.fields(flow.FlowResult):
        assert np.array_equal(getattr(a, f.name), getattr(b, f.name)), f.name
    assert b.filled is buf.filled
```

- [x] **Step 2:** Run; expect failure on `RouteBuffers`. Implement; `evolve` and `erode` make one `RouteBuffers` each and pass `slope=False, metrics=False`.
- [x] **Step 3:** Check that `evolve` keeps nothing from the previous `fr` across a call other than `in_lake`, which is its own copy.
- [x] **Step 4:** Run `tests/test_flow_metrics.py tests/test_stage2.py tests/test_glacial.py`; expect all pass. Unchanged-output check. Commit.

### Task 4: One compiled kernel for diffusion, one for step statistics (P4, P5)

**Files:** Modify `terrain/stage2.py`. Test `tests/test_stage2.py`.

**Interfaces — Produces:**
- `diffuse(z, nbr, edge_len_km, arc_dist_km, area_km2, D, dt_sub, n_sub, is_fixed, in_lake, tmp) -> None`, `@njit(parallel=True)`, updates `z` in place. `hillslope_diffusion` stays for its tests.
- `step_stats(z, z_before, is_fixed) -> (mean_abs_dz, z_min, z_max)` over non-fixed cells, `@njit(parallel=True)`.

- [x] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("n_sub", [1, 2, 7])
def test_the_diffusion_kernel_matches_the_python_loop(n_sub):
    g, z, fixed, lake = rough_fixture()          # n=32, random z, random 20% fixed, 5% lake
    args = (np.ascontiguousarray(g.neighbours), g.edge_len, g.arc_dist, g.area, 0.02)
    want, dz = z.copy(), np.empty_like(z)
    for _ in range(n_sub):
        stage2.hillslope_diffusion(want, *args, 1e4, fixed, lake, dz); want += dz
    got = z.copy()
    stage2.diffuse(got, *args, 1e4, n_sub, fixed, lake, np.empty_like(z))
    assert np.array_equal(got, want)
```

- [x] **Step 2:** Run; expect failure. Implement as a double-buffered Jacobi sweep; if `n_sub` is odd, copy back at the end.
- [x] **Step 3:** Replace the loop in `evolve`, and replace the `rate`/`land` block with `step_stats`. `history` keeps its tuple layout. The land mean may differ in the last bits; nothing feeds it back.
- [x] **Step 4:** Run `tests/test_stage2.py`; unchanged-output check; commit.

### Task 5: Small performance items (P7)

**Files:** Modify `terrain/stage1.py` (lines 130, 169, 245, 388), `terrain/plates.py` (`build_plates`, `boundary_slip`, `boundary_types`), `terrain/grid.py:_build_neighbour_table`, `terrain/koppen.py:classify`.

- [x] **Step 1:** Replace each `np.add.at(sizes, labels[m], area[m])` with `np.bincount(labels[m], weights=area[m].astype(np.float64), minlength=n_lab)`.
- [x] **Step 2:** `boundary_slip` and `boundary_types` gain `motion=None`, the tuple from `_boundary_motion`; `build_plates` computes it once and passes it to both.
- [x] **Step 3:** In `_build_neighbour_table`, replace the per-cell list with `start = np.concatenate([[0], np.cumsum(degree)[:-1]]); slot = np.arange(u.size) - start[u]`.
- [x] **Step 4:** In `koppen.classify`, work in slices of 500,000 cells, so the (12, N) arrays never cover the whole grid.
- [x] **Step 5:** Add `test_koppen_is_the_same_in_slices` (classify 1,200 cells with the slice set to 500 by a module constant `CHUNK`, assert equal to one slice).
- [x] **Step 6:** Run `tests/test_grid.py tests/test_plates.py tests/test_noise_stage1.py tests/test_koppen.py`; unchanged-output check; commit.

### Task 6: Store four seasons, not twelve months (P6)

**Files:** Modify `terrain/export.py`, `scripts/generate_world.py`. Test `tests/test_export.py`. Document in README "Output".

**Interfaces — Produces:** fields `temperature_season_c` and `precipitation_season_mm`, (4, N) f32; `_format = 2` in the archive. `export_world(..., temperature_season_c=None, precipitation_season_mm=None, export_monthly=False)`. `load_native(path, grid=None, monthly=True)` rebuilds `temperature_monthly_c` and `precipitation_monthly_mm` with `koppen.monthly_from_seasons` and `koppen.monthly_precipitation` when they are absent.

- [x] **Step 1: Write the failing tests**

```python
def test_months_rebuilt_on_load_are_the_months_that_used_to_ship(world, tmp_path):
    _, f, _ = export.load_native(write(world, tmp_path), grid=world.grid)
    assert np.array_equal(f["temperature_monthly_c"], world.t_month.astype(np.float32))
    assert np.allclose(f["precipitation_monthly_mm"], world.p_month, rtol=1e-5)

def test_a_version_1_archive_still_loads(tmp_path, grid):     # months stored, no _format key, no new fields
    _, f, meta = export.load_native(write_v1(tmp_path, grid), grid=grid)
    assert f["temperature_monthly_c"].shape == (12, grid.cell_count) and meta["format"] == 1
```

- [x] **Step 2:** Run; expect failure. Implement; update the existing seasonal-cycle test to the new arguments.
- [x] **Step 3:** Confirm by hand on one saved world, read-only: `PY scripts/world_stats.py C:/Projects/Data/world_42_v`.
- [x] **Step 4:** Run `tests/test_export.py`. The `ref96` hash changes here by design: compare every field except the seasonal and monthly ones, then record the new hash: `ref96 v2 = ________`. Commit.
- [x] **Phase gate:** run the whole suite. Expected: all pass.

---

## Phase 2: bugs

Outputs change from here on. Each task ends by running `world_stats.py` on a fresh `ref96` and pasting the changed rows into its commit message.

### Task 7: Run the sea-surface and maritime anomalies to convergence (P2)

**Files:** Modify `terrain/climate.py` (`ClimateParams`, `_advect_relax`, `sst_anomaly`, `maritime_anomaly`). Test `tests/test_climate.py`.

Replace `current_iterations` and `maritime_iterations` with `anomaly_tol_c: float = 1e-3`. `_advect_relax` returns the largest change. Stop when `change / relax <= anomaly_tol_c`, which bounds the remaining error because the sweep contracts by `1 - relax`. Cap at `ceil(20 / relax)` and raise if the cap is reached.

- [x] **Step 1: Failing test** `test_the_sea_surface_anomaly_is_converged`: run once at `1e-3` and once at `1e-6`; assert `np.abs(a - b).max() < 2e-3`. With the fixed 400 sweeps on the module's fixture first confirm the old residual is larger than that, by monkeypatching the tolerance loop to 400; if it is not, use a grid with `current_scale_km` doubled.
- [x] **Step 2:** Implement, run `tests/test_climate.py`, commit. Expected effect: anomalies about 2% stronger.

### Task 8: Seed the wind meander (error 7)

**Files:** Modify `terrain/climate.py` (`ClimateParams`, `ClimateSetup`, `_effective_lat`), `scripts/generate_world.py`, `scripts/run_stage2.py`. Test `tests/test_climate.py`.

- [x] **Step 1: Failing test**

```python
def test_worlds_do_not_share_one_wind_meander(world):
    g, z, land = world
    a, b = (climate.wind_field(g, climate.ClimateParams(wind_seed=s)) for s in (1, 2))
    assert np.abs(a - b).max() > 0.1
    assert np.array_equal(a, climate.wind_field(g, climate.ClimateParams(wind_seed=1)))
```

- [x] **Step 2:** Add `wind_seed: int = 0`. In both scripts build `clim_params = climate.ClimateParams(wind_seed=args.seed)` once and pass it to `coupled.run(clim=...)`, to the `[5c]` re-solve, to the month labels and to the exported `params["climate"]`. Today `[5c]` and the export each make a fresh default.
- [x] **Step 3:** Run `tests/test_climate.py tests/test_coupled.py`; commit.

### Task 9: Monsoon wind reads sea-level temperature (error 6)

**Files:** Modify `terrain/climate.py` (`temperature`, `compute_climate`, `monsoon_wind`). Test `tests/test_climate.py`.

**Interfaces — Produces:** `sea_level_temperature(temperature_c, elevation_m, p)` adds back `lapse_rate_c_per_km * climate_relief_gain * max(z, 0) / 1000`. `compute_climate` passes that to `monsoon_wind`; everything else keeps surface temperature.

- [x] **Step 1: Failing test**

```python
def test_a_mountain_does_not_make_its_own_monsoon(world):
    g, z, land = world
    p = climate.ClimateParams()
    flat = np.where(land, 1.0, -100.0).astype(np.float32)
    hill = flat + np.where(land, 2000.0 * np.exp(-((g.lat - 20) ** 2 + (g.lon - 10) ** 2) / 50), 0).astype(np.float32)
    winds = [climate.compute_climate(g, e, land, p, decl_deg=22.0).wind for e in (flat, hill)]
    assert np.abs(winds[0] - winds[1]).max() < 1e-4      # float32 temperature
```

- [x] **Step 2:** Run; expect failure. Implement. Run `tests/test_climate.py`; `test_the_monsoon_wind_actually_reverses` must still pass. Commit.

### Task 10: Absolute plate rates drive uplift; never short on plates (error 11, M1)

**Files:** Modify `terrain/plates.py` (`PlateParams`, `derive_uplift`, `seed_plates`), `terrain/stage1.py:generate_crust_tectonic`. Test `tests/test_plates.py`.

**Interfaces — Produces:** `PlateParams.full_uplift_rate_mm_per_yr: float = 50.0`; `boundary_strength(plates, params) -> (near_type, strength)`, with `strength = clip(|near_stress| / full_uplift_rate, 0, 1.5)`. Both call sites use it, replacing the two copies of the percentile code.

50 is measured: the 90th percentile it replaces averaged 51.1 mm/yr on the default preset and 49.3 on `continents`, over seeds 1–12 at n=96 (range 38 to 61). So the average world keeps its uplift and slow-plate worlds become quieter.

- [x] **Step 1: Failing tests**

```python
def test_slower_plates_build_lower_mountains(g):
    land = cont = np.ones(g.cell_count, bool)
    u = [plates.derive_uplift(plates.build_plates(g, p, 1), cont, land, p)
         for p in (plates.PlateParams(), plates.PlateParams(max_speed_mm_per_yr=20.0))]
    assert u[1].mean() < 0.6 * u[0].mean()

def test_the_plate_count_asked_for_is_the_count_returned(g):
    p = plates.PlateParams(plate_count=120, min_separation_deg=18.0)
    assert plates.seed_plates(g, p, 1).shape[0] == 120      # gave 76
```

- [x] **Step 2:** Implement. In `seed_plates`, loop until the count is met, and change the relaxing line to `separation = 1.0 - (1.0 - separation) / 1.3`: it multiplies now, which tightens the spacing. Dividing gives all 120 in 6,034 attempts. The presets never reach that line (at most 44 attempts). Assert that for the default preset, seeds 1–12, the sites equal those from `git show worlds-v1:terrain/plates.py`.
- [x] **Step 3:** Run `tests/test_plates.py tests/test_noise_stage1.py`; commit.

### Task 11: One river-width law (error 10)

**Files:** Modify `terrain/flow.py` (new function), `terrain/climate.py` (`ClimateParams`, `open_water_fraction`), `terrain/hydrology.py`. Tests `tests/test_climate.py`, `tests/test_hydrology.py`.

**Interfaces — Produces:** in `flow.py`, `CHANNEL_WIDTH_COEFF = 40.5`, `CHANNEL_WIDTH_EXPONENT = 0.5`, `channel_width_m(discharge_km3_per_yr)`. 40.5 is 7.2 × √31.7, since 1 km³/yr is 31.7 m³/s. `ClimateParams.river_runoff_mm: float = 600.0` (the README's mean runoff) replaces `river_full_area_km2`; `open_water_fraction(discharge_km2, p, spacing_km)` is `clip(channel_width_m(A * runoff * 1e-6) / (spacing_km * 1000), 0, 1)`. `HydrologyParams.width_coeff_m` and `width_exponent` go.

- [x] **Step 1:** Check 7.2 and 0.50 against Moody & Troutman (2002), *Earth Surface Processes and Landforms* 27. If they differ, use the paper's and correct D4.
- [x] **Step 2: Failing test** `test_climate_and_hydrology_agree_on_river_width`: for A in (1, 100, 1000) km², `open_water_fraction(A, p, 0.1) * 100` equals `channel_width_m(A * 600e-6)` to 1e-6, and equals the width `hydrology.analyse` reports for the same discharge.
- [x] **Step 3:** Implement; update `test_open_water_fraction_follows_hydraulic_geometry` and `test_a_river_waters_the_ground_it_runs_through` to a discharge that fills a cell.
- [x] **Step 4:** Rewrite the comment above `river_evaporation`: its hydraulic-geometry paragraph is superseded. Inland open water roughly doubles, so note the `interior_coast_ratio` before and after. Commit.

### Task 12: Glacier balance from snowfall and monthly melt (error 8)

**Files:** Modify `terrain/glacial.py` (`GlacialParams`, `mass_balance`, `erode`), both scripts. Test `tests/test_glacial.py`.

**Interfaces — Produces:**
- `mass_balance(temperature_season, precipitation_season, p) -> (N,) float64`, m of ice a year. Over twelve months: snow is the rain of months with T < `snow_threshold_c`; melt is `melt_mm_per_degc_day` × 30.4 × Σ max(T, 0); balance is `(snow - melt) / 917`, clipped to ±`max_balance_m_per_yr`.
- `erode(grid, z0, temperature_season, precipitation_season, is_ocean, params=None, verbose=False)`.
- Params: `snow_threshold_c = 1.0`, `melt_mm_per_degc_day = 5.0` (both standard degree-day values, from memory: *judgement* until sourced). `freeze_c` and `balance_per_degc` go.

- [x] **Step 1: Failing tests**

```python
def seasons(*v): return np.array(v, dtype=np.float32)[:, None]

def test_ice_needs_snow_as_well_as_cold():
    p, cold = glacial.GlacialParams(), seasons(-30, -30, -30, -30)
    desert, snowy = (glacial.mass_balance(cold, seasons(*[r] * 4), p)[0] for r in (20, 917))
    assert 0 < desert < 0.03 and snowy == pytest.approx(1.0, rel=0.01)     # desert got 3.0 before

def test_a_hot_summer_melts_a_cold_years_snow():
    p = glacial.GlacialParams()           # mean -10 C, summer +15 C: Siberia, no ice
    assert glacial.mass_balance(seasons(-35, -10, 15, -10), seasons(300, 300, 300, 300), p)[0] < 0
```

- [x] **Step 2:** Implement. Build months in slices as in Task 5. Update the `world` fixture and the three direct calls; delete `test_mass_balance_is_positive_only_where_cold`.
- [x] **Step 3:** Re-sweep `K` at n=128 over {3e-3, 4e-3, 6e-3, 9e-3} and replace the table above it. Choose the value whose lowering is 5–10% of relief and whose rate is 0.1–10 mm/yr, the two criteria already written there. Commit.

### Task 13: One definition of ice (error 9)

**Files:** Modify `terrain/glacial.py`, `terrain/biomes.py`, `terrain/export.py`, both scripts, `scripts/view_worlds.py` (no change expected; it reads the biome). Tests `tests/test_glacial.py`, `tests/test_biomes.py`, `tests/test_export.py`.

**Interfaces — Produces:**
- `glacial.ice_cover(grid, z, temperature_season, precipitation_season, is_ocean, p=None) -> (ice_mask: bool, ice_flux_km3_per_yr: f32)`: one routing and `accumulate_ice`, no erosion. Run after step `[5c]`, on the shipped climate, whether or not Stage 5 ran.
- `biomes.classify(..., ice_mask=None)`: when given, it is the only ice rule. When `None`, the old rule stands, so saved-world callers are unaffected.
- Exported fields `glacier` (u8) and `ice_flux_km3_per_yr` (f32).

- [x] **Step 1: Failing tests**

```python
def test_the_ice_mask_is_the_only_ice_rule():
    t, p, land = np.array([-20.0, 3.0]), np.array([10.0, 900.0]), np.ones(2, bool)
    b = biomes.classify(t, p, land, ice_mask=np.array([False, True]))
    assert b[0] != biomes.ICE and b[1] == biomes.ICE

def test_ice_cover_works_without_stage_5(world):
    g, crust, res, _ = world
    c = res.climate
    ice, flux = glacial.ice_cover(g, res.elevation, c.temperature_season, c.precipitation_season, ~crust.land_mask)
    assert not ice[~crust.land_mask].any() and np.isfinite(flux).all()
    warm, _ = glacial.ice_cover(g, res.elevation, c.temperature_season + 60, c.precipitation_season, ~crust.land_mask)
    assert not warm.any()
```

- [x] **Step 2:** Implement; run the three test files; run `generate_world.py --n 64 --no-glacial` to the end. Note `ice_share`; Earth's is about 10% of land, and Task 30 judges it at n=785. Commit.

### Task 14: Lakes lose water to the air (error 5)

**Files:** Modify `terrain/hydrology.py` (`_label_depressions` → `_label_by_outlet`, `analyse`). Test `tests/test_hydrology.py`.

**Design:** Label each raised cell by the cell where its water leaves the depression. Walking `order` receivers-first: `out[i] = out[rec[i]]` if `rec[i]` is raised, else `i`. Labels made this way cannot drain into each other in a circle. Then take lakes **upstream first** (descending position of the outlet in `order`):

1. `inflow = discharge[outlet]`, already reduced by lakes above it.
2. Solve the level as now, but against `max(PET − AET, 0)` instead of `PET`, where AET is what `runoff_mm` already took from those cells. Counting PET in full would charge that water twice.
3. `loss = min(inflow, wet_area × max(PET − AET, 0))`.
4. An endorheic lake loses its whole inflow. Subtract the loss from every cell from the outlet down to the sea, by walking `rec`.
5. In an endorheic depression, dry cells whose receiver is higher than themselves get no river.

Each entry of `lakes` gains `evaporation_km3_per_yr` and `outflow_km3_per_yr`.

- [x] **Step 1: Failing tests** (extend the constructed-basin helper with a river valley from the spill point to the sea)

```python
def test_nothing_flows_out_of_an_endorheic_lake():
    h, outlet_path = basin_with_outlet(rain=250.0, temp=24.0)
    assert h.lakes[0]["endorheic"] and h.lakes[0]["outflow_km3_per_yr"] == 0.0
    assert h.discharge[outlet_path[0]] == pytest.approx(0.0, abs=1e-9)

def test_water_is_conserved_through_lakes(world):
    g, crust, res, h = world
    local = float((h.runoff_mm * 1e-6 * g.area).sum())
    to_sea = float(h.discharge[~crust.land_mask].sum())
    lost = sum(L["evaporation_km3_per_yr"] for L in h.lakes)
    assert to_sea + lost == pytest.approx(local, rel=1e-4)

def test_a_world_without_lakes_is_unchanged():      # a cone draining to the sea
    assert cone_hydrology().lakes == []
```

- [x] **Step 2:** Run; expect failures. Implement; accumulate `discharge` in float64 and store f32. The per-lake loop must gather cells from one sort of the labels, not one `flatnonzero` per label.
- [x] **Step 3:** Run `tests/test_hydrology.py tests/test_export.py`; commit. `coupled.routed_discharge`, the erosion weight, is left alone on purpose.

### Task 15: Subduction polarity (error 3, G1; mineral-plan Step 0)

**Files:** Modify `terrain/plates.py`, `terrain/stage1.py`, `terrain/minerals.py:deposit_scores`, `terrain/export.py`, `scripts/generate_world.py`, `scripts/tune_mineral_weights.py`. Tests `tests/test_plates.py`, `tests/test_minerals.py`.

**Interfaces — Produces:**
```python
@dataclasses.dataclass
class Convergence:
    subduction: np.ndarray   # (N,) f32 0..1, carried inland from the nearest boundary cell; 0 off convergent ground
    overriding: np.ndarray   # (N,) bool, this cell's plate is the upper one at that boundary
    def weights(self) -> tuple[np.ndarray, np.ndarray]:   # (collision, arc), each (N,) f32
        # collision = 1 - 0.6*s on the overriding side, 1 - s on the other; arc = s on the overriding side, else 0

def convergence(grid, plates, is_continental, params=None) -> Convergence
```

**Rules.** At each convergent boundary cell, `ocean_km` is the smaller distance to oceanic crust from either side; `subduction = clip((6 − ocean_km)/(6 − 2), 0, 1)`, smoothed along strike with `smooth_along_boundary`. The 2 and 6 km scale with the radius. For each plate pair, the plate with the larger oceanic share among its cells within 2 km of their common boundary goes down; on a tie the lower plate id does. Continent meets continent almost everywhere in this model (97–98% of closing boundary), which is why this is ranked by distance and not by the crust at the line.

`derive_uplift(..., convergence=None)` multiplies its collision term by `collision` and its arc term by `arc`; `None` means the old behaviour. `generate_crust_tectonic` applies `collision` to the thickening. `deposit_scores` gains `subduction` and `overriding` (optional, default: old behaviour) and multiplies its `arc` by the arc weight and `axis` by the collision weight. Export `subduction` (f32) and `overriding_plate` (u8).

- [x] **Step 1: Failing tests** (two head-on hemispheres, as in the existing `head_on` fixture)

```python
def test_the_arc_stands_on_the_overriding_side_only():
    g, pl, cont = ocean_under_continent()          # plate 0 oceanic within 2 km, plate 1 continental
    c = plates.convergence(g, pl, cont)
    near = (pl.boundary_dist_km < 2) & (pl.nearest_boundary >= 0)
    assert c.overriding[near & (pl.plate_id == 1)].all() and not c.overriding[near & (pl.plate_id == 0)].any()
    assert (c.weights()[1][pl.plate_id == 0] == 0).all()

def test_continents_meeting_make_no_arc():
    g, pl, _ = ocean_under_continent()
    c = plates.convergence(g, pl, np.ones(g.cell_count, bool))      # no ocean crust anywhere
    assert c.subduction.max() == 0 and (c.weights()[1] == 0).all()

def test_wider_belts_score_a_wider_arc():          # mineral-plan Step 0
    narrow, wide = (minerals.deposit_scores(**belt([0.0, ARC_KM, 3 * ARC_KM], plate_params=q))["porphyry"]
                    for q in (plates.PlateParams(), plates.PlateParams(arc_width_km=3.06)))
    assert wide[2] > narrow[2]
```

- [x] **Step 2:** Run; expect failures. Implement.
- [x] **Step 3:** Make `plate_params` a required argument of `deposit_scores` and `resources`; pass `plate_params` from `generate_world.py`, and rebuild it from `_params_json` in the tuner. Re-tuning the weights waits for Task 30.
- [x] **Step 4:** Run `tests/test_plates.py tests/test_minerals.py tests/test_noise_stage1.py tests/test_export.py`. Record mean land uplift for seeds 1–3 before and after at n=256, Stage 1 only. Expect it to fall; do not compensate here. Commit.

### Task 16: A correct deposition operator (error 4)

**Files:** Modify `terrain/stage2.py` (`accumulate_sediment` → `deposit_sediment`, `evolve`, `LemParams`). Test `tests/test_stage2.py`.

**Design.** The rate is `G · Qs / A`, with `A` the drainage area, as in Yuan et al. (2019). `G` is dimensionless. In one pass, donors before receivers:

```text
in  = erosion[i]·area[i] + Σ outflux of donors           (m³ per step)
river cell:  g = G · area[i] / acc[i];  dep = in · g / (1 + g)
lake cell:   dep = min(in, (filled[i] − z[i]) · area[i])
ocean cell:  dep = 0, and the flux leaves the model (counted)
outflux = in − dep
```

The `g / (1 + g)` form is the rate written against the flux that *leaves* the cell. Checked on a 50-cell chain at steady state: it gives gross erosion of exactly (1 + G)·U in every cell for G = 0.5, 1 and 2. The obvious form, `min(g · in, in)`, does not: at G ≥ 1 a headwater cell redeposits all it erodes and rises without limit.

It must not be added after the solve, or rivers would saw-tooth: at 100 m/Myr upstream it would add about 50·G metres and cut it off again each step. Instead feed it into the next solve as a source: for `deposition_iters = 3` iterations, solve with `uplift + deposit_rate` from the last iterate, starting from the previous step's rate, then recompute. After the last iteration add only the lake deposits to `z`. Do this only if `G > 0`, so `G = 0` stays bit-identical.

**Interfaces — Produces:** `deposit_sediment(order, rec, erosion_m, area_km2, acc_km2, z, filled, in_lake, is_fixed, G, deposit_m) -> float` (m³ reaching the sea); `EvolveResult.sediment_m: np.ndarray`, the sediment still standing, updated each step as `max(sediment + deposit − gross erosion, 0)`. `coupled.run` carries it from pass to pass.

- [ ] **Step 1: Failing tests**

```python
def test_sediment_is_conserved():
    case = random_drainage(n=64, seed=3)          # order, rec, erosion, area, acc, z, filled, in_lake, fixed
    dep = np.empty(case.n)
    to_sea = stage2.deposit_sediment(*case.args, 1.0, dep)
    eroded = (case.erosion * case.area * 1e6).sum()
    assert to_sea + (dep * case.area * 1e6).sum() == pytest.approx(eroded, rel=1e-9)
    assert (dep >= 0).all() and (z_after(case, dep)[case.in_lake] <= case.filled[case.in_lake] + 1e-6).all()

def test_steady_slope_rises_by_one_plus_G():
    # Uniform uplift, n=1: deposition multiplies the steady slope by (1+G). D=0, no wasting.
    s0, s1 = (trunk_slope_at_steady_state(G) for G in (0.0, 1.0))
    assert np.median(s1 / s0) == pytest.approx(2.0, rel=0.1)

def test_G_zero_is_the_old_solver():               # hash of a 40-step n=48 run, recorded before the change
    assert evolve_hash(G=0.0) == "________"
```

- [ ] **Step 2:** Record the hash, run, expect two failures. Implement. `LemParams.G` stays 0.0 here; Task 21 turns it on.
- [ ] **Step 3:** Run `tests/test_stage2.py tests/test_coupled.py`; unchanged-output check; commit.

### Task 17: Noise kernel and stale docstrings (M2, M3)

**Files:** Modify `terrain/noise.py:97-113`, docstrings in `terrain/grid.py:8`, `terrain/glacial.py:1-35`, `terrain/biomes.py:1-20`. Test `tests/test_noise_stage1.py`.

- [ ] **Step 1: Failing test** `test_noise_has_no_jumps`: 2,000,000 uniform points in ±20, offset by 1e-6 in x, one octave: `np.abs(a - b).max() < 1e-5`. At 0.6 this measured 2.9e-3.
- [ ] **Step 2:** Change the four `0.6` to `0.5` and the factor `32.0` to `83.38`. Measured on 400,000 points: 0.6 with 32 has a standard deviation of 0.4259, and 0.5 with 32 has 0.1635, so 83.38 keeps the amplitude every caller was tuned on.
- [ ] **Step 3:** Correct the docstrings: `grid.py`, 100 m cells and R = 64.927 km; `glacial.py`, `stage2.mass_wasting` is the talus operator; `biomes.py`, Köppen exists in `koppen.py` and months come from four seasons.
- [ ] **Step 4:** Every seed now draws different coastlines. Run the **whole suite**. Tests that pin a measured value on one seed may move: check each against its stated reason and re-measure over three seeds before touching a threshold. Commit. Phase gate.

---

## Phase 3: geology and hydrology

### Task 18: Foreland basins (G4)

**Files:** Modify `terrain/plates.py` (`PlateParams`, `UPLIFT_REACH_R`, `derive_uplift`). Test `tests/test_plates.py`.

Add to `derive_uplift`, on convergent continental ground: `−foreland_share · exp(−((d − 2.5λ)/(0.6λ))²) · strength · collision`, where λ is `orogen_decay_km`, and on the overriding side also behind arcs (use `max(collision, arc)`). `foreland_share = 0.18`, so the net at the trough is about −0.10 of `u_max`, −10 m/Myr, bounded by `max_subsidence_m`. Raise `UPLIFT_REACH_R` to 0.35, because with `belt_width` 3 the trough sits at 15.3 km and the present reach is 12.2. Values are *judgement*. 5.1 km from the boundary here is 500 km on Earth, outboard of a collision belt 200 km wide; check it against a real foreland before Task 30.

- [ ] **Step 1: Failing tests** `test_ground_sinks_outboard_of_a_collision` (two continental hemispheres, full rate: mean uplift in 2.2–2.8 λ is below −5 and the belt axis is above +50) and the same with `belt_width` 3, asserting the trough is inside the reach.
- [ ] **Step 2:** Implement. Export `foreland` (f32, the gaussian × weight) for the rock map and minerals. Run `tests/test_plates.py tests/test_stage2.py`; commit.

### Task 19: A fossil plate epoch (G2)

**Files:** Create `terrain/fossil.py`. Modify `terrain/minerals.py:invent_cratons`, `terrain/stage1.py` (`TectonicCrust` fields), `terrain/export.py`, `scripts/generate_world.py`. Test `tests/test_fossil.py`.

**Interfaces — Produces:**
```python
@dataclasses.dataclass
class FossilEpoch:
    belt_dist_km: np.ndarray    # (N,) f32 to the nearest old convergent boundary on continental crust; 1e30 beyond reach
    subduction: np.ndarray      # (N,) f32, as in plates.Convergence
    overriding: np.ndarray      # (N,) bool
    rift_dist_km: np.ndarray    # (N,) f32 to the nearest old divergent boundary on continental crust
    craton: np.ndarray          # (N,) bool
def fossil_epoch(grid, is_continental, present: Plates, params=None, seed=0) -> FossilEpoch
```
Plates are drawn with `build_plates(grid, params, seed + 7919)`. Boundary cells within one orogen decay of a present convergent boundary are dropped. Cratons are the continental cells farthest from any convergent or divergent boundary of either epoch, cut by `area_quantile` at `MineralParams.craton_fraction` (30%). Query that distance uncapped: `boundary_dist_km` stops at the uplift reach, and ties there would make the cut arbitrary. `invent_cratons(..., craton=None)` uses a given mask instead of drawing one, and still draws iron-formation provinces inside it.

- [ ] **Step 1: Failing tests:** deterministic in the seed; craton share of continental crust is 0.30 ± 0.01; every craton cell is farther from both epochs' boundaries than every other continental cell; terrain (`uplift`, `elevation`) is bit-identical with and without it (D5).
- [ ] **Step 2:** Implement; export `fossil_belt_dist_km`, `fossil_subduction`, `craton`; run the test files; commit.

### Task 20: Rocks, and rivers that feel them (G3)

**Files:** Create `terrain/lithology.py`, `tests/test_lithology.py`. Modify `terrain/stage2.py` (`solve_stream_power`, `evolve`), `terrain/coupled.py:run`, `terrain/plates.py` (`paleolatitude`), `terrain/export.py`, `scripts/generate_world.py`.

**Interfaces — Produces:**
- `plates.paleolatitude(xyz, plates, age_myr) -> (N,) float64` degrees: rotate each cell about its plate's pole by `−rate · age · R/6371`. Port `rot` and its call from `spikes/minerals/gap_additions.py`.
- Codes: `WATER 0, SHIELD 1, METAMORPHIC 2, GRANITE 3, VOLCANIC 4, CARBONATE 5, CLASTIC 6, BASIN_FILL 7, OPHIOLITE 8`, with `NAMES` and `COLOURS` like `koppen.py`.
- `lithology.build(grid, crust, fossil, params=None, seed=0) -> (N,) uint8`
- `lithology.erodibility(rock, area, land, params=None) -> (N,) float64`: class multipliers divided by their area-weighted geometric mean over land, so `K` keeps its meaning.
- `evolve(..., erodibility=None)` and `coupled.run(..., erodibility=None)`; the solver uses `K * erodibility[i]`.

| Class | Share of land | Placed by | Erodibility |
|---|---|---|---|
| Ophiolite | 1.0% | Within ~0.5 km of sutures: high `subduction`, present or old | 0.9 |
| Volcanic | 6.7% | Strongest present arc weight | 1.0 |
| Metamorphic | 4.1% | Strongest present belt axis | 0.8 |
| Granite | 7.4% | Next strongest, axis or old arc | 0.7 |
| Shield | 11.5% | Cratons, farthest first | 0.6 |
| Carbonate | 15.2% | Low ground joined to the sea at a raised level, past latitude below 35° fading to 50°, not sinking fast | 0.8 |
| Basin fill | 15.5% | Strongest subsidence: forelands and rifts | 2.5 |
| Clastic | Rest | Default | 1.5 |

Classes are assigned in that order, each cut with `area_quantile` on land not yet taken **and only where its score is above zero**. A world short of arcs or forelands falls short of those shares, and the rest goes to clastic. Shares are those in mineral-plan.md addition 6, from a published rock map. Erodibilities are *judgement*: the order is well known, the spread is kept to fourfold, far less than measured on Earth, so that relief stays calibrated.

Limits to write into the docstring: it is a surface map with no layers, so no cuestas from dipping beds; erosion does not uncover deeper rock.

- [ ] **Step 1: Failing tests**

```python
def test_no_class_exceeds_its_share(world_crust):
    g, crust, rock = world_crust
    for code, share in {1: .115, 2: .041, 3: .074, 4: .067, 5: .152, 7: .155, 8: .01}.items():
        got = g.area[crust.land_mask & (rock == code)].sum() / g.area[crust.land_mask].sum()
        assert got <= share + .01, code
        if code in (1, 5):                    # shield and carbonate always have candidates
            assert got == pytest.approx(share, abs=.01), code

def test_hard_rock_stands_higher():           # one island, uniform uplift, half k=0.5 and half k=2
    soft, hard = halves_after_erosion()
    assert hard.mean() > 1.5 * soft.mean()

def test_uniform_rock_changes_nothing():
    assert np.array_equal(evolve(k=None), evolve(k=np.ones(n)))

def test_a_world_with_no_arcs_still_builds():  # no convergent boundary: those shares fall to clastic, no NaN
    assert set(np.unique(build_quiet_world())) <= set(range(9))
```

- [ ] **Step 2:** Implement; export `rock` (u8) and `paleolatitude_100myr_deg` (f32). Add a rock colour mode to `view_worlds.py` and `viewer/app.js`, following the Köppen palette path. Run the new tests with `tests/test_stage2.py tests/test_coupled.py`; commit.

### Task 21: Turn deposition on (G5)

**Files:** Modify `terrain/stage2.py` (`LemParams.G`, `K` and their comments), `terrain/lithology.py` (`relabel_sediment`), `scripts/generate_world.py`, `terrain/export.py`. Tests `tests/test_stage2.py`, `tests/test_coupled.py`.

- [ ] **Step 1:** At n=256, seeds 1–3, run G ∈ {0, 0.5, 1.0} with `K` × (1 + G). The factor keeps the steady slope, by the result tested in Task 16.
- [ ] **Step 2:** Choose the largest G for which all hold: peaks within 15% of G = 0; lakes 1–4% of land; per-basin theta moves by less than 0.05; Hack h stays in 0.50–0.60. If none passes, keep `G = 0`, record the table in the comment, and tell the user D6 failed.
- [ ] **Step 3:** `relabel_sediment(rock, sediment_m, min_m=10.0)` marks ground with at least that much net deposit as `BASIN_FILL`. Export `sediment_m` (f32).
- [ ] **Step 4: Tests:** `test_a_closed_basin_fills_with_sediment_over_time` (floor rises, never above the spill); `test_lowlands_below_mountains_gain_sediment`. Update the docstrings in `stage2.py` and `hydrology.py` that say deposition is absent. Commit.

### Task 22: Lakes in the climate (H1)

**Files:** Modify `terrain/climate.py` (`precipitation`, `compute_climate`, `compute_seasons`), `terrain/coupled.py:run`, `scripts/generate_world.py`. Tests `tests/test_climate.py`, `tests/test_coupled.py`.

**Interfaces:** `compute_seasons(..., lake_mask=None)`. A lake cell's open-water fraction is 1. Coast distance becomes the smaller of the cached distance to the sea and the distance to lakes of at least `inland_sea_km2 = 50` (*judgement*), so large lakes moderate temperature as the sea does; the KD-tree for those is built once per solve, not per season. `coupled.run` gets the mask from `hydrology.analyse` after each pass, so the water balance decides how big each lake is. The final climate in `generate_world.py` needs one extra hydrology run before step `[5c]`.

- [ ] **Step 1: Failing tests** `test_an_inland_sea_waters_and_cools_its_shores` (put a 60 km² lake in the widest continent: rain within 2 km rises, and summer-to-winter range falls); `test_no_lakes_is_the_old_climate` (`None` and an all-false mask give identical arrays); `test_the_first_pass_needs_no_lakes` (a one-pass coupled run completes).
- [ ] **Step 2:** Implement; run both test files; commit.

### Task 23: Monthly runoff with snow (H2)

**Files:** Modify `terrain/hydrology.py`, `terrain/export.py`, `scripts/generate_world.py`. Test `tests/test_hydrology.py`.

**Interfaces — Produces:** `monthly_runoff_share(temperature_season, precipitation_season, p) -> (12, N) f32` summing to 1. Each month, rain below 1 °C goes to a snow store and melts at 5 mm per °C-day, the constants of Task 12; run the year twice so the store starts in balance, and spread whatever never melts evenly. With `w = liquid² / (liquid + PET/12)`, the share is `w / Σw`. The annual total stays `runoff_mm`, which is calibrated. Route the twelve months one at a time and keep only `flow_peak_month` (u8), `flow_peak_ratio` (largest month over mean, f32) and `flow_low_ratio` (smallest over mean, f32).

- [ ] **Step 1: Failing tests** `test_a_snowy_catchment_floods_in_spring` (−10 °C winter, +15 °C summer, even rain: the peak month is later than the first month above 0 °C and not in winter); `test_monthly_shares_sum_to_one`; `test_steady_warm_rain_gives_steady_rivers` (peak ratio below 1.05).
- [ ] **Step 2:** Implement in slices; run; commit.

### Task 24: Wetness index (H3)

**Files:** Modify `terrain/hydrology.py`, `terrain/export.py`, `scripts/generate_world.py`. Test `tests/test_hydrology.py`.

**Interfaces — Produces:** `wetness_index(drainage_km2, slope, cell_km, precipitation_mm, pet_mm) -> (N,) f32`: `ln(a / max(S, 1e-4)) · clip(P / PET, 0, 1.5)`, with `a` the drainage area per metre of cell width in metres. `wetland(wetness, land, lake, ice, threshold) -> bool`. `HydrologyParams.wetland_wetness` is set once, in Task 30, so wetlands cover 6% of land averaged over the calibration worlds (Earth: 5–8%, general knowledge). It is a fixed threshold, not solved per world, so dry worlds keep few wetlands. Use a placeholder of 12.0 until then.

- [ ] **Step 1: Failing tests** `test_flat_wet_valley_floors_are_wettest` (flat valley, steep slope, flat desert: in that order) and `test_lakes_and_ice_are_never_wetland`.
- [ ] **Step 2:** Implement; export `wetness_index` and `wetland`; commit.

### Task 25: Glaciers with width (H4)

**Files:** Modify `terrain/glacial.py` (`GlacialParams`, `erode`, new `widen`). Test `tests/test_glacial.py`.

**Interfaces — Produces:** `ice_width_km(flux_km3_per_yr) = clip(1.0 · (Q / 0.01)^0.4, 0, 2.0)`. Basis, *my arithmetic*: 1,000 m wide × 200 m thick × 50 m/yr is 0.01 km³/yr. `widen(nbr, xyz, radius_km, erosion_m, width_km, is_fixed, out)`: each cell takes the largest `e_c · (1 − (d / (w_c/2))²)` over ice centrelines `c` within half a width, spread outward cell by cell for at most 10 rings. The parabola is the U shape. `erode` applies it to the abrasion of every step.

- [ ] **Step 1: Failing tests** `test_a_big_glacier_cuts_a_wide_flat_floor` (a straight trough with 0.01 km³/yr: erosion at 300 m from the centreline is above 0.5 of the centre, and zero at 600 m); `test_a_small_glacier_stays_one_cell_wide`; `test_the_result_does_not_depend_on_cell_order` (shuffle the neighbour slots).
- [ ] **Step 2:** Implement. More ground is lowered, so re-sweep `K` as in Task 12 with the same two criteria. Update the module docstring. Run `tests/test_glacial.py`; commit. Phase gate: whole suite.

---

## Phase 4: climate classes and land cover

### Task 26: Köppen dry-winter classes (C1)

**Files:** Modify `terrain/koppen.py`. Test `tests/test_koppen.py`.

Append `CWA 15, CWB 16, DWA 17, DWB 18, DWC 19`, so saved codes keep their meaning, with names and conventional colours. Dry winter: driest month of the cold half is under a tenth of the wettest month of the warm half. If a cell meets both the dry-summer and dry-winter rules, the half with more rain decides. The viewer reads names and colours from this module, so it needs no change.

- [ ] **Step 1: Failing tests** `test_a_monsoon_is_dry_winter` (mean 20 °C, coldest 8 °C, monthly rain peaking at 300 mm in summer and 5 in winter → `CWA`; the same with even rain → `CFA`; the same with a coldest month of −10 °C → `DWA`) and `test_the_old_codes_have_not_moved` (`CSA == 7`, `EF == 14`).
- [ ] **Step 2:** Implement; run; commit.

### Task 27: Biomes from months (L1)

**Files:** Modify `terrain/biomes.py`, `scripts/generate_world.py`. Test `tests/test_biomes.py`.

`classify(..., temperature_season=None, precipitation_season=None)`. With seasons, count per cell the **dry months** (rain under half of PET/12) and **warm months** (≥ 10 °C). Without them, the old rules stand.

| Warmth | Dry months 0–2 | 3–6 | 7–9 | 10–12 |
|---|---|---|---|---|
| Coldest month ≥ 18 °C | Tropical rainforest | Tropical seasonal forest | Savanna | Subtropical desert |
| ≥ 4 warm months, mean ≥ 5 °C | Temperate rainforest if rain ≥ 1,800 mm, else temperate seasonal forest | Woodland/shrubland | Temperate grassland | Subtropical desert if mean ≥ 18 °C, else temperate desert |
| 1–3 warm months, or mean < 5 °C with ≥ 4 | Boreal forest | Boreal forest | Cold desert | Cold desert |
| 0 warm months | Tundra | Tundra | Tundra | Cold desert |

Limits are *judgement*, from how dry-season length separates forest from savanna.

- [ ] **Step 1: Failing tests:** one parametrised case per cell of the table, and `test_same_annual_rain_different_seasons` (1,200 mm at 26 °C: spread evenly is rainforest or seasonal forest, all in five months is savanna).
- [ ] **Step 2:** Implement in slices; run `tests/test_biomes.py tests/test_export.py`; commit.

### Task 28: Wetland, riparian and glacier ice (L2)

**Files:** Modify `terrain/biomes.py`, `scripts/generate_world.py`. Test `tests/test_biomes.py`.

Add `WETLAND 15` and `RIPARIAN 16` with names and colours. `classify(..., wetland=None, river_width_m=None, neighbours=None)`. Riparian is a river cell, or a neighbour of one, where the climate class is a desert, savanna or temperate grassland and the river is at least 2 m wide (*judgement*). Priority, highest first: ocean, lake, ice, wetland, riparian, climate class.

- [ ] **Step 1: Failing tests** `test_surface_classes_win_in_order` (one cell per pair in the priority list) and `test_a_desert_river_has_green_banks` (river in desert: river and neighbours riparian, two cells away desert; the same river in forest adds none).
- [ ] **Step 2:** Implement; run; commit.

### Task 29: Soil (L3)

**Files:** Create `terrain/soil.py`, `tests/test_soil.py`. Modify `terrain/export.py`, `scripts/generate_world.py`.

`soil.classify(land, lake, ice, wetland, rock, sediment_m, slope, temperature_c, precipitation_mm) -> (N,) uint8`, first match wins:

| Code | Class | Rule |
|---|---|---|
| 0 | None | Water or ice |
| 1 | Peat | Wetland and mean below 18 °C |
| 2 | Alluvium | Sediment ≥ 2 m, or other wetland |
| 3 | Thin upland | Slope ≥ 0.25 |
| 4 | Volcanic | Rock is volcanic |
| 5 | Desert | Rain < 250 mm |
| 6 | Calcareous | Rock is carbonate |
| 7 | Laterite | Mean ≥ 22 °C and rain ≥ 1,200 mm |
| 8 | Podzol | Mean < 5 °C |
| 9 | Loam | Everything else |

All limits are *judgement*.

- [ ] **Step 1: Failing tests:** one parametrised case per row, each built to match its own row and the next matching one, to prove the order; every land cell off ice gets a code above 0.
- [ ] **Step 2:** Implement with `NAMES` and `COLOURS`; export `soil` (u8); run; commit. Phase gate: whole suite.

---

## Phase 5: calibration and documentation

### Task 30: Production runs

**Ask the user first.** Each n=785 run uses the whole machine.

- [ ] **Step 1:** Write down the baseline: `world_stats.py` on `world_42_v`, `world_1_v`, `world_149_v`, noting their preset.
- [ ] **Step 2:** Generate seed 42 with the same preset. Adjust in this order, one knob each, re-running only seed 42:

| Quantity | Accept | Knob |
|---|---|---|
| Peak | 1,800–2,600 m | `LemParams.K` (relief goes as K^−0.67) |
| Per-basin theta | 0.24–0.34 (SRTM 0.290) | None; investigate if out |
| Hack h | 0.50–0.60 | None; investigate if out |
| Ice, share of land | 8–16% | `GlacialParams.melt_mm_per_degc_day`, 3–8 |
| Glacial lowering | 5–10% of relief | `GlacialParams.K` |
| Lakes | 1–4% of land | `LemParams.G` |
| Interior/coast rain | No worse than baseline | `ClimateParams.river_evaporation` |
| Wetland | 6% ± 2 | `HydrologyParams.wetland_wetness` |

- [ ] **Step 3:** Generate seeds 1 and 149 with the final values. Accept if every row holds on at least two of three seeds and none is out by more than half its range on the third.
- [ ] **Step 4:** Run `scripts/tune_mineral_weights.py` on the three and update `MineralParams`. Keep its present shares; the pre-industrial ones belong to mineral-plan.md Step 6.
- [ ] **Step 5:** Open the three in the viewer with the user: coastlines, ranges against rock, troughs, deltas, biomes.
- [ ] **Step 6:** Commit the values with the statistics table in the message.

### Task 31: Documentation

- [ ] **Step 1:** Update README: options, output field table (every field added above, and the removed monthly rows), parameter tables, "Known limitations". Replace measured figures with Task 30's.
- [ ] **Step 2:** Update terrain-algorithms.md: each stage section touched, the uplift table, the Köppen and biome shares.
- [ ] **Step 3:** Update mineral-plan.md: mark Step 0 done and the items in the table near the top as replaced; its measured figures come from the old worlds and need re-running before it is built.
- [ ] **Step 4:** Mark every row in terrain-review.md Fixed with its commit. Whole suite. Commit.

---

## Not covered

Plates simulated through time, plate edges drawn to coasts, a second air layer in the climate, layered rock, and dunes. The first three are discussed in mineral-plan.md, "What only a deeper change would fix".
