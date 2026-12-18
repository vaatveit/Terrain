"""scripts/check_earth.py: an Earth-size world against the design's targets.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import dataclasses
import json
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from terrain import climate, export, flow, hydrology, koppen, scale  # noqa: E402
from terrain.grid import R_EARTH_KM, build_goldberg, radius_for_cell_km  # noqa: E402
import check_earth  # noqa: E402
from generate_world import recorded_radius_km  # noqa: E402

SPEC = ROOT / "docs" / "superpowers" / "specs" / "2026-12-15-earth-scale-terrain-design.md"


@pytest.fixture(scope="module")
def made_up():
    """An n=16 Earth grid with every field set by hand."""
    g = build_goldberg(16, radius_km=R_EARTH_KM)
    land = g.lat > 0
    idx = np.arange(g.cell_count)
    z = np.where(land, 200.0 + 37.0 * (idx % 50), -3000.0).astype(np.float32)
    z[np.flatnonzero(land)[7]] = 8123.0
    rain = np.where(g.lon > 0, 500.0, 2000.0).astype(np.float32)
    temp = np.full(g.cell_count, 15.0, dtype=np.float32)
    q = np.where(land, 0.5 * (idx % 13), 0.0).astype(np.float32)
    q[np.flatnonzero(land)[11]] = 1234.5
    width = np.where(land & (idx % 3 == 0), 30.0, 0.0).astype(np.float32)
    kop = np.where(g.lon > 1.0, koppen.BWH, koppen.CFB).astype(np.int8)
    fields = {"elevation": z, "land_mask": land.astype(np.uint8), "precipitation_mm": rain,
              "temperature_c": temp, "discharge_km3_per_yr": q, "river_width_m": width,
              "koppen": kop}
    meta = {"params": {"size": "earth",
                       "hydrology": dataclasses.asdict(scale.earth().hydrology),
                       "erosion": {"passes_run": 4, "last_pass_mean_dz_m": 31.5,
                                   "sunk_start_land_share": 0.004}}}
    return g, fields, meta


def test_measure_on_a_made_up_world(made_up):
    g, fields, meta = made_up
    m = check_earth.measure(g, fields, meta)
    land = fields["land_mask"].astype(bool)
    a = g.area.astype(np.float64)[land]
    z = fields["elevation"][land].astype(np.float64)

    assert m["peak_m"] == 8123.0
    mean = (z * a).sum() / a.sum()
    assert m["mean_land_m"] == pytest.approx(mean, rel=1e-12)
    assert m["sd_land_m"] == pytest.approx(math.sqrt(((z - mean) ** 2 * a).sum() / a.sum()),
                                           rel=1e-12)
    runoff = hydrology.runoff_mm(fields["precipitation_mm"], fields["temperature_c"],
                                 scale.earth().hydrology)
    assert m["total_flow_km3_yr"] == pytest.approx((runoff[land] * 1e-6 * a).sum(), rel=1e-12)
    assert m["largest_river_km3_yr"] == 1234.5
    assert m["river_cell_share"] == pytest.approx(
        (fields["river_width_m"][land] > 0).sum() / land.sum())

    # Neighbour jumps counted the slow way: each land-land edge once.
    rain = fields["precipitation_mm"]
    edges = jumps = 0
    for i in range(g.cell_count):
        for j in g.neighbours[i]:
            if j > i and land[i] and land[j]:
                edges += 1
                jumps += max(rain[i], rain[j]) >= 2 * min(rain[i], rain[j])
    assert 0 < jumps < edges
    assert m["rain_jump_share"] == pytest.approx(jumps / edges)

    assert m["wettest1_mm"] == pytest.approx(np.percentile(rain[land], 99))
    dry = land & (fields["koppen"] == koppen.BWH)
    assert m["koppen_b_share"] == pytest.approx(g.area[dry].sum() / g.area[land].sum())
    assert m["rain_anchor_ratio"] == pytest.approx(
        climate._area_median(rain, g.area, land) / ((rain[land] * a).sum() / a.sum()))
    assert m["sunk_start_land_share"] == 0.004
    assert m["passes_run"] == 4 and m["last_pass_mean_dz_m"] == 31.5
    # No shares, no baseline, no time: those rows are not measured.
    for key in ("big_river_floor_share", "floor_vs_tiles", "land_share_change",
                "run_minutes"):
        assert math.isnan(m[key]), key


def test_the_real_temperatures_by_latitude_are_committed():
    """CRU CL 2.0 lowland temperatures by band, kept small in the script so the check needs
    no climate files (Task 5d)."""
    t = check_earth.REAL_LOWLAND_C
    assert sorted(t) == list(range(-60, 90, 10))
    assert t[50] == (2.3, 17.3, -13.8) and t[0] == (26.7, 28.0, 25.6)
    assert t[-40] == (16.9, 23.5, 10.4) and t[70] == (-14.0, 7.2, -32.1)
    assert all(ann <= warm and cold <= ann for ann, warm, cold in t.values())
    assert check_earth.REAL_POLAR_SHARE == 0.078 and check_earth.LOWLAND_M == 300.0


def test_temperature_by_latitude_is_reported_beside_the_real_earth(made_up):
    g, fields, meta = made_up
    land = fields["land_mask"].astype(bool)
    lake = np.zeros(g.cell_count, bool)
    lake[np.flatnonzero(land)[::17]] = True
    lat = g.lat.astype(np.float64)
    # Four seasons that are a plain function of latitude: warm summers in the tropics,
    # under 10 C poleward of 60.
    base = 30.0 - 0.5 * np.abs(lat)
    t4 = np.stack([base, base + 5.0, base, base - 5.0]).astype(np.float32)
    f = dict(fields, temperature_season_c=t4, lake_mask=lake.astype(np.uint8))
    m = check_earth.measure(g, f, meta)

    months = koppen.monthly_from_seasons(t4)
    z = f["elevation"]
    a = g.area.astype(np.float64)
    low = land & ~lake & (z < 300.0)
    for band in range(-60, 90, 10):
        k = low & (lat >= band) & (lat < band + 10)
        for kind, v in (("annual", months.mean(0)), ("warm", months.max(0)),
                        ("cold", months.min(0))):
            key = f"t_lowland_{band}_{kind}"
            if k.any():
                assert m[key] == pytest.approx((v[k] * a[k]).sum() / a[k].sum()), key
            else:
                assert math.isnan(m[key]), key
    assert m["polar_share"] == pytest.approx(
        a[land & (months.max(0) < 10.0)].sum() / a[land].sum())
    for grp in "ABCDE":
        codes = [c for c, name in koppen.NAMES.items() if name.startswith(grp)]
        assert m[f"koppen_{grp}_share"] == pytest.approx(
            a[land & np.isin(f["koppen"], codes)].sum() / a[land].sum())

    text = check_earth.report(m)
    assert "temperature by latitude" in text
    assert "polar (warmest month under 10 C)" in text and "real 7.8%" in text
    # The 50-60 N row names the band and shows the real warmest month beside the world's.
    row = next(line for line in text.splitlines() if line.strip().startswith("50-60 N"))
    assert "17.3" in row


def test_without_seasons_there_are_no_temperature_rows(made_up):
    g, fields, meta = made_up
    m = check_earth.measure(g, fields, meta)
    assert not any(k.startswith("t_lowland_") for k in m) and "polar_share" not in m
    assert "temperature by latitude" not in check_earth.report(m)


def test_share_rows_say_not_yet_until_the_fields_exist(made_up):
    g, fields, meta = made_up
    text = check_earth.report(check_earth.measure(g, fields, meta))
    row = next(line for line in text.splitlines() if "1,000 km" in line)
    assert "not yet" in row


def test_big_river_floor_needs_floor_heights_and_the_flow_tree(made_up):
    g, fields, meta = made_up
    land = fields["land_mask"].astype(bool)
    cells = np.flatnonzero(land)
    drain = np.zeros(g.cell_count, dtype=np.float32)
    drain[cells[0]], drain[cells[1]] = 5000.0, 10.0      # one big river, one brook
    share = np.zeros(g.cell_count, dtype=np.uint16)
    owner = np.full(g.cell_count, -1, dtype=np.int32)
    share[cells[:20]] = 65535 // 2
    owner[cells[:10]] = cells[0]
    owner[cells[10:20]] = cells[1]
    m = check_earth.measure(g, {**fields, "drainage_km2": drain, "share_floor": share,
                                "floor_river": owner}, meta)
    assert math.isnan(m["big_river_floor_share"])
    assert "by floor_river" not in check_earth.report(m)


def test_river_paths_are_reported_beside_real_rivers(made_up):
    g, fields, meta = made_up
    land = fields["land_mask"].astype(bool)
    fr = flow.route(fields["elevation"], g.neighbours, g.arc_dist, g.area, ~land)
    m = check_earth.measure(g, {**fields, "drainage_km2": fr.acc * 100.0,
                                "flow_receiver": fr.rec}, meta)
    assert 0.0 < m["river_keeps_direction"] <= 1.0 and m["river_path_over_straight"] >= 1.0
    assert "real rivers" in check_earth.report(m)


def test_big_river_floor_is_floor_within_reach_of_a_big_river_downstream():
    """As the real 5-8% was measured (realland._highest_reach): a cell's floor counts if it
    lies no higher than floor height + 0.631 A^0.3 of some cell on its own flow path,
    itself included, that drains A >= 1,000 km^2."""
    from terrain import realland

    #            0      1      2      3      4     5      6 (lake) 7      8
    rec = np.array([1, 2, 3, 3, 2, 0, 2, 6, 8])
    drain = np.array([500.0, 800.0, 1500.0, 2000.0, 100.0, 100.0, 900.0, 50.0, 700.0])
    height = np.array([11.0, 9.0, 5.0, 3.0, 7.0, 30.0, 0.0, 10.0, 1.0], dtype=np.float32)
    share = np.full(9, 0.5)
    land = np.ones(9, bool)
    lake = np.arange(9) == 6
    got = check_earth.big_river_floor(share, height, drain, rec, land, lake)
    top2 = 5.0 + realland.floor_reach_m(1500.0)            # 10.66 m
    top3 = 3.0 + realland.floor_reach_m(2000.0)            # 9.17 m
    assert top3 < top2 < 11.0
    # 0 lies above both; 1, 2, 3 and 4 within; 5 far above; 7 reaches 2 through the lake;
    # 8 drains to itself and meets no big river, however low.
    assert got.tolist() == [False, True, True, True, True, False, False, True, False]


def test_all_floor_is_compared_with_the_tiles_like_for_like():
    """The tiles' true floor by class of neighbour spread and drainage area, weighted by the
    world's own mix of those classes, against the world's floor in the same classes."""
    table = {"spread_edges_m": [0.0, 50.0, 1e9], "drainage_edges_km2": [0.0, 1000.0, 1e12],
             "floor": [[0.10, 0.40], [0.02, 0.05]], "hexagons": [[50, 20], [30, 3]],
             "min_hexagons": 5}
    spread = np.array([10.0, 10.0, 100.0, 100.0, 10.0])
    drain = np.array([100.0, 100.0, 100.0, 5000.0, 5000.0])
    floor = np.array([0.2, 0.0, 0.04, 0.9, 0.6])
    area = np.array([1.0, 1.0, 2.0, 1.0, 1.0])
    ratio, covered = check_earth.floor_against_tiles(floor, spread, drain, area, table)
    # Cell 3's class has 3 hexagons, under the minimum: it is left out of both sides.
    world = 0.2 + 0.0 + 2 * 0.04 + 0.6
    tiles = 0.10 + 0.10 + 2 * 0.02 + 0.40
    assert ratio == pytest.approx(world / tiles)
    assert covered == pytest.approx(5.0 / 6.0)


def test_mountain_cells_report_how_many_have_floor():
    spread = np.array([100.0, 300.0, 400.0, 500.0, 900.0, 350.0])
    floor = np.array([0.0, 0.0, 0.05, 0.3, 0.1, 0.21])
    dry = np.array([True, True, True, True, True, False])
    some, over, count = check_earth.mountain_floor(spread, floor, dry)
    assert count == 4                         # spread >= 300 m, dry land
    assert some == pytest.approx(3 / 4)
    assert over == pytest.approx(1 / 4)


def test_the_tile_table_is_committed_and_names_the_fit_tiles():
    table = check_earth.load_tile_table()
    rules = json.loads((ROOT / "terrain" / "share_rules.json").read_text())
    assert table["tiles"] == [t["name"] for t in rules["fit_tiles"]]
    f, h = np.array(table["floor"]), np.array(table["hexagons"])
    assert f.shape == h.shape == (len(table["spread_edges_m"]) - 1,
                                  len(table["drainage_edges_km2"]) - 1)
    assert h.sum() > 2000 and ((f >= 0) & (f <= 1)).all()


def test_the_baseline_gives_land_share_and_minerals(made_up):
    g, fields, meta = made_up
    land = fields["land_mask"].astype(bool)
    base_land = land.copy()
    base_land[np.flatnonzero(land)[:30]] = False
    ore = np.zeros(g.cell_count, dtype=np.uint16)
    ore[np.flatnonzero(land)[:40]] = 60000
    base_ore = np.zeros(g.cell_count, dtype=np.uint16)
    base_ore[np.flatnonzero(base_land)[:10]] = 60000
    m = check_earth.measure(g, {**fields, "resource_tin": ore}, meta,
                            baseline={"land_mask": base_land.astype(np.uint8),
                                      "resource_tin": base_ore})
    a = g.area.astype(np.float64)
    assert m["land_share_change"] == pytest.approx(
        (a[land].sum() - a[base_land].sum()) / a.sum())
    share = a[np.flatnonzero(land)[:40]].sum() / a[land].sum()
    base_share = a[np.flatnonzero(base_land)[:10]].sum() / a[base_land].sum()
    assert m["mineral_tin"] == pytest.approx(share / base_share)


def test_neighbour_spread_percentiles_are_reported(made_up):
    """Dry land between 56 S and 60 N, as Task 10b Part 4 measured it: all of it, under
    500 m and over 1,500 m, each at the 10th to 90th percentiles."""
    from terrain import shares
    g, fields, meta = made_up
    land = fields["land_mask"].astype(bool)
    lake = np.zeros(g.cell_count, dtype=np.uint8)
    lake[np.flatnonzero(land)[:5]] = 1
    m = check_earth.measure(g, {**fields, "lake_mask": lake}, meta)
    z = fields["elevation"].astype(np.float64)
    sp = shares.neighbour_spread_m(z, g.neighbours)
    lat = np.asarray(g.lat, dtype=np.float64)
    dry = land & ~lake.astype(bool) & (lat >= -56.0) & (lat <= 60.0)
    for kind, sel in (("all", dry), ("below_500m", dry & (z < 500.0)),
                      ("above_1500m", dry & (z > 1500.0))):
        for p in check_earth.SPREAD_PCTS:
            assert m[f"spread_{kind}_p{p}"] == pytest.approx(np.percentile(sp[sel], p)), (kind, p)
    assert check_earth.SPREAD_PCTS == (10, 25, 50, 75, 90)
    # The real land it is read against: Task 10b Part 4, 30 random tiles weighted by side.
    assert check_earth.REAL_SPREAD_M["below_500m"] == (5.3, 8.1, 13.7, 30.0, 61.9)
    assert check_earth.REAL_SPREAD_M["all"] == (5.7, 9.4, 20.8, 61.7, 144.2)
    assert check_earth.REAL_SPREAD_M["above_1500m"] == (24.5, 36.0, 64.4, 159.4, 230.7)
    # Reported, never judged: it is not a target.
    assert not any(k.startswith("spread_") for k in check_earth.TARGETS)
    text = check_earth.report(m)
    rows = [line for line in text.splitlines() if line.lstrip().startswith("spread,")]
    assert len(rows) == 3
    below = next(r for r in rows if "under 500" in r)
    assert f"{m['spread_below_500m_p50']:.1f}" in below and "13.7" in below


def test_spread_without_a_lake_mask_counts_all_land(made_up):
    from terrain import shares
    g, fields, meta = made_up
    m = check_earth.measure(g, fields, meta)
    land = fields["land_mask"].astype(bool)
    lat = np.asarray(g.lat, dtype=np.float64)
    sp = shares.neighbour_spread_m(fields["elevation"], g.neighbours)
    dry = land & (lat >= -56.0) & (lat <= 60.0)
    assert m["spread_all_p50"] == pytest.approx(np.percentile(sp[dry], 50))
    # Flat land at 100 m has nothing over 1,500 m: a class with no cells is nan.
    empty = dict(fields, elevation=np.where(land, 100.0, -3000.0).astype(np.float32))
    m = check_earth.measure(g, empty, meta)
    assert math.isnan(m["spread_above_1500m_p50"])
    assert "spread" in check_earth.report(m)


# Spec row label -> key in TARGETS. A new row in the spec's table fails the test below
# until it is encoded.
ROWS = {
    "highest peak, m": "peak_m",
    "mean land height, m": "mean_land_m",
    "spread of land heights (SD), m": "sd_land_m",
    "total river flow, km³/yr": "total_flow_km3_yr",
    "largest river, km³/yr": "largest_river_km3_yr",
    "land cells with a river": "river_cell_share",
    "neighbours whose rain differs 2× or more": "rain_jump_share",
    "wettest 1% of land gets at least, mm": "wettest1_mm",
    "dry climates (Köppen B), share of land": "koppen_b_share",
    "starting land more than 100 m below the sea": "sunk_start_land_share",
    "land share, against the small planet's": "land_share_change",
    "floor of rivers draining 1,000 km² or more, share of land": "big_river_floor_share",
    "all valley floor, share of land": "floor_vs_tiles",
    "rainfall check": "rain_anchor_ratio",
    "run time": "run_minutes",
}


def _bounds(text):
    """The spec's wording of a target, as (low, high)."""
    num = r"([\d,.]+)"
    pct = 0.01 if "%" in text else 1.0
    if m := re.fullmatch(num + r"–" + num + r"%?", text):
        return float(m[1].replace(",", "")) * pct, float(m[2].replace(",", "")) * pct
    if m := re.fullmatch(r"at most " + num + r"%?", text):
        return 0.0, float(m[1].replace(",", "")) * pct
    if m := re.fullmatch(r"within (\d+) points", text):
        return -int(m[1]) / 100, int(m[1]) / 100
    if text.startswith("within a quarter"):
        return 0.75, 1.25
    if text == "passes":
        return climate.MIN_ANCHOR_RATIO, math.inf
    if m := re.fullmatch(r"about \d+ min, never over (\d+)", text):
        return 0.0, float(m[1])
    raise AssertionError(f"target not understood: {text!r}")


def test_every_spec_target_is_present():
    text = SPEC.read_text(encoding="utf-8")
    table = text[text.index("| measure | now | target |"):]
    rows = {}
    for line in table.splitlines()[2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows[cells[0]] = cells[2]
    assert set(rows) == set(ROWS)
    assert set(check_earth.TARGETS) == set(ROWS.values())
    for label, target in rows.items():
        assert check_earth.TARGETS[ROWS[label]] == pytest.approx(_bounds(target)), label
    # The spec: peaks, rivers, rain and floor hold; mean height gives way first, then the
    # spread of heights, then the dry share. The 2-hour limit is the owner's.
    assert check_earth.GIVES_WAY == ("mean_land_m", "sd_land_m", "koppen_b_share")
    assert {"peak_m", "total_flow_km3_yr", "largest_river_km3_yr", "river_cell_share",
            "rain_jump_share", "wettest1_mm", "rain_anchor_ratio", "big_river_floor_share",
            "floor_vs_tiles", "run_minutes"} == set(check_earth.MUST_HOLD)


# --------------------------------------------------------------------------------------
# reading a world at its own radius
# --------------------------------------------------------------------------------------


def _save(tmp_path, grid, manifest=True):
    export.save_native(tmp_path / "world.npz", grid,
                       {"land_mask": np.zeros(grid.cell_count, np.uint8)}, seed=1)
    if manifest:
        (tmp_path / "manifest.json").write_text(json.dumps(
            {"grid": {"n": grid.n, "radius_km": float(grid.radius_km)}}))


def test_a_world_is_read_at_the_radius_it_records(tmp_path):
    _save(tmp_path, build_goldberg(16, radius_km=R_EARTH_KM))
    assert recorded_radius_km(tmp_path) == R_EARTH_KM


def test_a_small_world_is_read_on_the_small_grid(tmp_path):
    g = build_goldberg(16)
    assert g.radius_km == pytest.approx(radius_for_cell_km(16))
    _save(tmp_path, g)
    assert recorded_radius_km(tmp_path) is None


def test_without_a_manifest_the_archive_says_the_radius(tmp_path):
    _save(tmp_path, build_goldberg(16, radius_km=R_EARTH_KM), manifest=False)
    assert recorded_radius_km(tmp_path) == R_EARTH_KM


def test_the_archive_outranks_a_stale_manifest(tmp_path):
    """A manifest copied in from another world must not change the radius a world is read at:
    the archive records the one it was made at."""
    export.save_native(tmp_path / "world.npz", build_goldberg(16, radius_km=R_EARTH_KM),
                       {"land_mask": np.zeros(10 * 16 ** 2 + 2, np.uint8)}, seed=1)
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"grid": {"n": 16, "radius_km": radius_for_cell_km(16)}}))
    assert recorded_radius_km(tmp_path) == R_EARTH_KM


def test_a_world_is_not_loaded_on_a_grid_of_another_radius(tmp_path):
    earth, small = build_goldberg(16, radius_km=R_EARTH_KM), build_goldberg(16)
    land = {"land_mask": np.zeros(earth.cell_count, np.uint8)}
    path = export.save_native(tmp_path / "world.npz", earth, land, seed=1)
    with pytest.raises(ValueError, match="radius"):
        export.load_native(path, grid=small)
    assert export.load_native(path, grid=earth)[0] is earth
    # An archive that records no radius loads on whatever grid it is given, as before.
    with np.load(path) as d:
        old = {k: d[k] for k in d.files if k != "_radius_km"}
    np.savez_compressed(tmp_path / "old.npz", **old)
    assert export.load_native(tmp_path / "old.npz", grid=small)[0] is small


def test_the_mineral_tuner_refuses_a_world_of_another_size(tmp_path):
    """Each size has its own weights; a world measured on the other size's grid, under its
    settings, would give wrong weights without a word."""
    import tune_mineral_weights

    from terrain import scale

    _save(tmp_path, build_goldberg(16, radius_km=R_EARTH_KM))
    with pytest.raises(SystemExit, match="not at size 'small'"):
        tune_mineral_weights.type_mass(tmp_path, scale.small())
    small = tmp_path / "small"
    _save(small, build_goldberg(16))
    with pytest.raises(SystemExit, match="not at size 'earth'"):
        tune_mineral_weights.type_mass(small, scale.earth())


# --------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------


def test_generate_then_check_an_earth_world(tmp_path):
    out = tmp_path / "w"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_world.py"), "--n", "16",
                    "--seed", "1", "--steps", "4", "--passes", "2", "--out", str(out)],
                   check=True, capture_output=True, text=True)
    erosion = json.loads((out / "manifest.json").read_text())["params"]["erosion"]
    assert erosion["max_passes"] == 6 and erosion["settle_m"] == 40.0
    assert 2 <= erosion["passes_run"] <= 6
    assert erosion["passes_run"] == 6 or erosion["last_pass_mean_dz_m"] <= 40.0
    assert 0.0 <= erosion["sunk_start_land_share"] <= 1.0
    text = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_earth.py"),
                           str(out)], check=True, capture_output=True, text=True).stdout
    assert "highest peak" in text and "not yet" not in text
    row = next(line for line in text.splitlines() if "1,000 km" in line)
    assert re.search(r"\d\.\d%", row), row
    assert "mountain cells" in text


def test_the_check_makes_the_shares_of_a_world_saved_without_them(tmp_path):
    """A world saved before the shares shipped: `--compute-shares` makes them from its
    fields, and the floor rows read as they do on the world that ships them."""
    out = tmp_path / "w"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_world.py"), "--n", "16",
                    "--seed", "1", "--steps", "2", "--passes", "1", "--out", str(out)],
                   check=True, capture_output=True, text=True)
    check = [sys.executable, str(ROOT / "scripts" / "check_earth.py")]
    shipped = subprocess.run(check + [str(out), "--json", str(tmp_path / "a.json")],
                             check=True, capture_output=True, text=True).stdout
    old = tmp_path / "old"
    old.mkdir()
    (old / "manifest.json").write_text((out / "manifest.json").read_text())
    with np.load(out / "world.npz") as d:
        keep = {k: d[k] for k in d.files
                if not k.startswith(("field_share_", "field_floor_", "field_band_",
                                     "field_zone_"))}
    keep["_format"] = np.int64(2)
    np.savez_compressed(old / "world.npz", **keep)
    text = subprocess.run(check + [str(old)], check=True, capture_output=True, text=True).stdout
    assert "not yet" in text
    made = subprocess.run(check + [str(old), "--compute-shares", "--json",
                                   str(tmp_path / "b.json")],
                          check=True, capture_output=True, text=True).stdout
    assert "computed the shares" in made
    a = json.loads((tmp_path / "a.json").read_text())
    b = json.loads((tmp_path / "b.json").read_text())
    for key in ("big_river_floor_share", "floor_share", "floor_watered_share",
                "floor_vs_tiles", "mountain_some_floor"):
        assert b[key] == a[key] or (math.isnan(a[key]) and math.isnan(b[key])), key


def test_the_process_peak_memory_can_be_read():
    assert 0.0 < check_earth._process_peak_gb() < 1e4
