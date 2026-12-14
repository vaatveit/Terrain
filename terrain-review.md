# Terrain project review

Written 2026-12-13 against commit `b443bb6`. The fixes are planned in
[terrain-fix-plan.md](terrain-fix-plan.md).

**All of it is now fixed or built**, each item marked with its commit. What was measured on the
finished worlds, and what still falls short, is in the README's
[known limitations](README.md#known-limitations). Found since and not fixed: `max_subsidence_m`
limits each coupling pass rather than the whole run.

Covers every module in `terrain/` except `amplify.py` and `dem.py`, plus `generate_world.py` and
`mineral-distribution.md`. The viewer and the tests were not reviewed. Performance findings come
from reading the code; nothing was profiled. Line numbers are as of `a083bbb`.

## Errors

| # | Error | Where | State |
|---|---|---|---|
| 1 | Rivers entering a lake grade to the lake bed, not its surface | `stage2.solve_stream_power` | **Fixed**, `7a02fb0` |
| 2 | Köppen dry-summer test uses the driest winter month, not the wettest | `koppen.classify` | **Fixed**, `7a02fb0` |
| 3 | Arc and collision use the same mask: every convergent boundary in continental crust gets both, on both sides, with no subduction polarity | `plates.derive_uplift` (`plates.py:625`) | **Fixed**, `c46ea3e` |
| 4 | Deposition is wrong when `G > 0`: sediment flux is divided by cell area, not by drainage area, and what is deposited is never removed from the flux. Latent, because `G = 0` | `stage2.evolve` (the `p.G > 0.0` block) | **Fixed**, `b092511` |
| 5 | Lakes pass on all their water. Discharge is accumulated before lakes are classified and lake evaporation is never subtracted, so even an endorheic lake feeds a river below it. Small today: world 42 has one endorheic lake of 63, carrying 0.0025 km³/yr against a maximum of 0.77 | `hydrology.analyse` | **Fixed**, `b84bae3` |
| 6 | The monsoon wind reads temperature with the lapse rate in it, so mountains act as cold poles. By arithmetic, about 0.08 of wind speed on a 10% slope and 0.8 at 45°; not measured | `climate.monsoon_wind` | **Fixed**, `3b32a01` |
| 7 | The wind meander is never seeded: every world has the same band wobble | `climate._effective_lat`, always `seed=0` | **Fixed**, `c802530` |
| 8 | Glacier accumulation ignores precipitation. A polar desert accumulates up to 3 m of ice a year | `glacial.mass_balance` | **Fixed**, `b6e0a1d` |
| 9 | Ice is defined two ways: T < −12 °C for the biome, −2 °C plus a flux threshold in Stage 5. The Stage 5 mask is neither exported nor used for land cover | `biomes.classify`, `glacial.erode` | **Fixed**, `827fcee` |
| 10 | Two river-width laws: climate uses 0.5·√A, hydrology 90·√Q. For 1,000 km² at 600 mm of runoff, 16 m against 70 m | `climate.open_water_fraction`, `hydrology.analyse` | **Fixed**, `994d5c0` |
| 11 | `max_speed_mm_per_yr` does not affect terrain: stress is normalised by its own 90th percentile, while the minerals read absolute mm/yr | `plates.derive_uplift`, `stage1.generate_crust_tectonic` | **Fixed**, `fef872f` |

**Minor**

- M1. **Fixed**, `fef872f`. `seed_plates` can return fewer plates than asked, silently. Its "relax if we are stuck" step
  runs backwards: it multiplies `1 - cos(separation)` by 1.3, which *tightens* the spacing. Asked
  for 120 plates at 18°, it ends at a 71° spacing with 76 plates; dividing by 1.3 gives all 120 at
  12.1°. Both presets are unaffected: they fill within 44 attempts, and the step runs at 2,000.
- M2. **Fixed**, `b0c685c`. The simplex kernel radius is 0.6; 0.5 is the value that is continuous in 3D. Measured over
  400,000 random points: jumps of up to 0.003 across a step of 1e-6, at 2.5 points in a million.
- M3. **Fixed**, `b0c685c`. Stale docstrings: `grid.py` says production cells are 9.77 km; `glacial.py` says talus is
  unbuilt; `biomes.py` says Köppen and the monthly cycle do not exist.

## Performance

- P1. **Fixed**, `1ab2c5c`. **Climate rebuilds work that depends only on the coastline.** Each of the four season solves
  rebuilds the coast-distance KD-tree, `_reverse_slots` (three times, serial), `_outgoing_weights`
  (three times), the meander noise (four times), the sea-surface anomaly (400 Jacobi sweeps) and
  the maritime anomaly (300). A default run does 20 solves: about 14,000 full-grid sweeps and 20
  KD-trees. Inside `coupled.run` the land mask never changes.
- P2. **Fixed**, `3c5966b`. **The sea-surface and maritime loops are plain Jacobi with fixed counts.** They are also
  unconverged: at 100 m cells the relaxation per sweep is 0.01, so 400 sweeps leave a residual of
  about 2%.
- P3. **Fixed**, `29c33ce`. **`flow.route` allocates 14 full-size arrays a call**, about 660 calls a run, and computes
  `receiver_slope`, which `evolve` never reads.
- P4. **Fixed**, `8b57fd7`, `ff91d66`. **Diffusion sub-cycling runs through Python**: about 20 sub-steps × 600 steps, each a
  parallel kernel followed by a single-threaded `z += dz`.
- P5. **Fixed**, `8b57fd7`. **Per-step bookkeeping in `evolve`** makes several boolean-indexed copies of the grid.
- P6. **Fixed**, `46937e8`. **The archive stores 24 monthly rows** that are a fixed interpolation of 8 seasonal ones.
  They are about 85% of the 646 MB.
- P7. **Fixed**, `9eef888`. Smaller: `np.add.at` four times in `stage1.py`; `_boundary_motion` runs twice on identical
  arguments; a Python loop over every cell in `grid._build_neighbour_table`; several (12, N)
  float64 temporaries in `koppen.classify`.

## Modelling gaps that are feasible to fill

**Geology**
- G1. **Built**, `c46ea3e`. Subduction polarity (also error 3).
- G2. **Built**, `9ebea18`. A fossil plate layout: a second seed with no uplift, giving old sutures, arcs and forelands,
  and cratons derived as ground far from both epochs.
- G3. **Built**, `fdc1dcd`. Lithology with variable erodibility. `K` is uniform, so there are no resistant ridges.
- G4. **Built**, `6bfcc09`. Foreland flexure: a subsiding band outboard of collision belts.
- G5. **Built**, `b092511`, `b16e56e`. Deposition (needs error 4): floodplains, deltas, fans, basin fill.

**Hydrology**
- H1. **Built**, `56d3e7b`. Lakes and inland seas as open water in the climate. They are 2% of land on world 42 and
  contribute no evaporation or temperature moderation.
- H2. **Built**, `1947d11`. Monthly runoff with snow storage.
- H3. **Built**, `56f20ae`. A wetness index, to mark wetlands.
- H4. **Built**, `1dd7cb0`. Glacier width. Ice follows single-cell flow paths, so troughs are 100 m wide.

**Climate**
- C1. **Built**, `3cd202b`. Köppen dry-winter classes (Cw, Dw).

**Land cover**
- L1. **Built**, `977ad4c`. Classify on monthly data rather than annual means.
- L2. **Built**, `2d7c63d`, `827fcee`. Wetland, riparian strips in arid land, and glacier ice from Stage 5.
- L3. **Built**, `2caf575`. A soil class.

## Inputs for the ten minerals

The sim is pre-industrial, so sources are the ones hand miners could use. The geology in this
table is general knowledge, not checked against papers; [mineral-plan.md](mineral-plan.md) has the
sourced version.

| Mineral | Pre-industrial sources | Already in the model | Missing input |
|---|---|---|---|
| Copper | Oxidised caps over porphyries; accreted sea-floor sulphides; rift copper | Arc band, erosion depth, obliquity, rifts, climate | G1; sutures with ocean crust (G2) |
| Tin | Granites in collisions; mostly river placers | Thickening, erosion depth, placer routing | G1, G2 |
| Iron | Bog iron, laterite, shallow-marine ironstone, gossans | Climate, slope, uplift | H3, G3 |
| Gold | Placers, then lodes | Nearly everything | G2 for old lodes |
| Silver | Silver-bearing lead ore; shallow arc veins | Shallow arc scores, aridity | G1; lead's inputs |
| Lead | Carbonate-hosted ore on forelands; rift-basin ore; veins near arcs | Rifts, passive margins | G3, G4 |
| Mercury | Shallow veins on young arcs and strike-slip belts | Slip, transform type, shallow window | Nothing essential |
| Flint | Nodules in chalk and limestone; gravels below it | Placer routing, coast, slope | G3 |
| Nitrates | Hyper-arid closed basins; cave earth; guano on dry cold-current coasts | Endorheic flag, monthly rain, sea-surface anomaly (not exported) | G3; export the anomaly |
| Coal | Seams in forelands and rifts; peat from present wetlands | Rift subsidence, water surplus, slope | G2, G4, H3 |

In order of value: polarity (G1), lithology with carbonates (G3), forelands (G4), a wetland index
(H3), a fossil epoch (G2).
