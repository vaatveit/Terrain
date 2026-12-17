"""Stage 9: export.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import biomes, coupled, export, flow, fossil, hydrology, plates, stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    g = build_goldberg(96)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    res = coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask,
                      passes=2, steps_per_pass=150)
    fr = flow.route(res.elevation, g.neighbours, g.arc_dist, g.area, ~crust.land_mask)
    b = biomes.classify(res.climate.temperature_c, res.climate.precipitation_mm,
                        crust.land_mask, res.elevation, g.lat)
    # This fixture tests the EXPORT PLUMBING and needs a lake to exist to test it with,
    # so one is carved rather than hoped for. At Earth radius the hope was safe: the
    # 400 km^2 minimum was under a single cell at n=96, so any one-cell dimple counted.
    # At 100 m cells the minimum is ~5 real cells, closed basins are rare (0.03% of land),
    # and hillslope diffusion now actively fills the shallow ones -- so a 792 km^2 fixture
    # world often has none at all. Lake GENESIS is covered in tests/test_hydrology.py.
    z = res.elevation.copy()
    interior = crust.land_mask.copy()
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        interior &= (j >= 0) & crust.land_mask[np.maximum(j, 0)]
    pit = int(np.flatnonzero(interior)[0])
    z[pit] = z[g.neighbours[pit][g.neighbours[pit] >= 0]].min() - 60.0

    hyd = hydrology.analyse(g, z, ~crust.land_mask,
                            res.climate.precipitation_mm, res.climate.temperature_c,
                            params=hydrology.HydrologyParams(min_lake_area_km2=0.0))
    out = tmp_path_factory.mktemp("world")
    ex = export.export_world(
        out, g, res.elevation, crust.land_mask, seed=1, slope=fr.slope,
        drainage_km2=fr.acc, temperature_c=res.climate.temperature_c,
        precipitation_mm=res.climate.precipitation_mm, biome=b,
        flow_receiver=fr.rec, discharge=hyd.discharge,
        river_width_m=hyd.river_width_m, lake_mask=hyd.lake_mask,
        lake_level_m=hyd.lake_level_m, lake_depth_m=hyd.lake_depth_m,
        lake_id=hyd.lake_id, endorheic=hyd.endorheic, lakes=hyd.lakes,
        params={"note": "test"}, metrics_summary={"theta": 0.45})
    return g, crust, res, b, ex, hyd


# --------------------------------------------------------------------------------------
# Native archive
# --------------------------------------------------------------------------------------


def test_the_archive_is_the_only_artifact(world):
    """The export writes the mesh and its provenance, and nothing else.

    It used to also write three equirectangular GeoTIFFs. Nothing consumed them: the
    renderer now samples the mesh directly, and the metrics that judge the world run on the
    mesh graph. The one claim that justified them -- one metrics implementation for
    generated and real terrain -- was already conceded in `verify_roundtrip`'s own
    docstring, which had to state that its numbers were not SRTM-comparable.
    """
    g, crust, res, b, ex, hyd = world
    assert set(ex.files) == {"native", "manifest"}
    assert not list(pathlib.Path(ex.directory).glob("*.tif"))


def test_native_archive_round_trips_exactly(world, tmp_path):
    g, crust, res, b, ex, hyd = world
    grid2, fields, meta = export.load_native(ex.files["native"])
    assert meta["n"] == g.n and meta["seed"] == 1
    assert grid2.cell_count == g.cell_count
    assert np.array_equal(fields["elevation"], res.elevation)
    assert np.array_equal(fields["biome"], b)


def test_hydrology_reaches_the_archive(world):
    """Stage 6 used to be computed, printed, and thrown away -- the rivers never left the
    process that made them. Discharge is not recoverable from drainage area alone: the two
    differ by the precipitation field, which is the whole point of the coupled stage."""
    g, crust, res, b, ex, hyd = world
    _, fields, _ = export.load_native(ex.files["native"])

    assert np.array_equal(fields["discharge_km3_per_yr"], hyd.discharge)
    assert np.array_equal(fields["river_width_m"], hyd.river_width_m)

    # Width in metres is the whole encoding: zero means no river, and there is no boolean
    # companion that could drift out of step with it.
    assert "river_mask" not in fields
    rivers = fields["river_width_m"] > 0
    assert rivers.any(), "no rivers survived the export"
    assert (fields["river_width_m"][rivers] > 0.29).all(), "channel threshold not respected"


def test_the_flow_tree_survives_as_cell_ids_and_stays_edge_derivable(world):
    """The archive carries the receiver as a CELL id, and the exit EDGE is derived from it.
    That only works if every receiver is a neighbour -- so it is asserted rather than
    assumed, since a consumer drawing rivers has no way to recover from it being false."""
    g, crust, res, b, ex, hyd = world
    _, fields, _ = export.load_native(ex.files["native"])
    rec = fields["flow_receiver"]

    assert rec.dtype == np.int32
    terminal = rec == np.arange(rec.size)
    assert terminal.any(), "nothing terminates the tree"

    # Exactly one exit slot per flowing cell, none at a terminator. This is the derivation
    # README documents; if it stops holding, the documented recipe silently returns nothing.
    hit = (g.neighbours == rec[:, None]) & (g.neighbours >= 0)
    assert (hit.sum(axis=1) == ~terminal).all(), "a receiver is not a neighbour"

    # And the tree terminates: follow the ids down and you reach a sink, never a cycle.
    walk = np.flatnonzero(~terminal)[::97]
    for start in walk:
        i, steps = int(start), 0
        while rec[i] != i:
            i, steps = int(rec[i]), steps + 1
            assert steps < rec.size, f"flow from {start} does not terminate"


def test_lakes_reach_the_archive(world):
    g, crust, res, b, ex, hyd = world
    _, fields, _ = export.load_native(ex.files["native"])

    assert np.array_equal(fields["lake_mask"].astype(bool), hyd.lake_mask)
    assert np.array_equal(fields["lake_depth_m"], hyd.lake_depth_m)
    assert np.array_equal(fields["lake_id"], hyd.lake_id)
    assert np.array_equal(fields["endorheic"].astype(bool), hyd.endorheic)
    # lake_level_m is NaN off-lake by design, so compare it where it means something.
    wet = hyd.lake_mask
    assert np.array_equal(fields["lake_level_m"][wet], hyd.lake_level_m[wet])
    assert np.isnan(fields["lake_level_m"][~wet]).all()

    assert wet.any(), "no lakes survived the export"
    assert (fields["lake_depth_m"][wet] > 0).all()
    assert (fields["lake_depth_m"][~wet] == 0).all()


def test_lake_ids_index_the_manifest_table(world):
    """field_lake_id is a foreign key. If the table it points into is not written, the
    per-lake quantities -- spill point, inflow, whether it is terminal -- are gone."""
    g, crust, res, b, ex, hyd = world
    manifest = json.loads(pathlib.Path(ex.files["manifest"]).read_text())
    _, fields, _ = export.load_native(ex.files["native"])

    table = manifest["lakes"]
    assert len(table) == len(hyd.lakes)
    ids = fields["lake_id"]
    assert set(np.unique(ids).tolist()) - {-1} == set(range(len(table)))
    assert (ids[~fields["lake_mask"].astype(bool)] == -1).all()

    for row in table:
        cells = ids == row["id"]
        assert cells.sum() == row["cells"]
        assert row["endorheic"] == bool(fields["endorheic"][cells].all())


def _with_seasons(world, out, **kw):
    g, crust, res, b, ex, hyd = world
    c = res.climate
    return export.export_world(out, g, res.elevation, crust.land_mask, seed=1,
                               temperature_c=c.temperature_c,
                               precipitation_mm=c.precipitation_mm,
                               temperature_season_c=c.temperature_season,
                               precipitation_season_mm=c.precipitation_season, **kw)


def _months(climate):
    from terrain import koppen
    return (koppen.monthly_from_seasons(climate.temperature_season),
            koppen.monthly_precipitation(climate.precipitation_season,
                                         climate.precipitation_mm))


def test_the_seasonal_cycle_reaches_the_archive(world, tmp_path):
    """The annual mean alone throws away the year, and the four seasons ARE the year: the
    months are an interpolation of them with no free parameter, so twelve rows of each field
    were the same numbers stored three times over.

    Exported separately from the fixture: float32 rows per season do not compress, and
    would push the fixture past the bytes-per-cell bound that guards against storing
    geometry."""
    g, crust, res, b, ex, hyd = world
    months = {"year_fraction": (np.arange(12) / 12).tolist()}
    ex2 = _with_seasons(world, tmp_path, months=months)
    with np.load(ex2.files["native"]) as d:
        assert "field_temperature_monthly_c" not in d.files
        assert d["field_temperature_season_c"].shape == (4, g.cell_count)
        assert d["field_temperature_season_c"].dtype == np.float32
        assert np.array_equal(d["field_precipitation_season_mm"],
                              res.climate.precipitation_season.astype(np.float32))
    manifest = json.loads(pathlib.Path(ex2.files["manifest"]).read_text())
    assert manifest["months"] == months


def test_months_rebuilt_on_load_are_the_months_that_used_to_ship(world, tmp_path):
    g, crust, res, b, ex, hyd = world
    c = res.climate
    t_m, p_m = _months(c)
    _, fields, meta = export.load_native(_with_seasons(world, tmp_path).files["native"], grid=g)
    assert meta["format"] == 2
    for key in ("temperature_monthly_c", "precipitation_monthly_mm"):
        assert fields[key].shape == (12, g.cell_count)
        assert fields[key].dtype == np.float32
    assert np.array_equal(fields["temperature_monthly_c"], t_m.astype(np.float32))
    assert np.allclose(fields["precipitation_monthly_mm"], p_m, rtol=1e-5)

    # The months are the year, not a different year: they average back to the annual
    # temperature and sum back to the annual rainfall.
    assert np.allclose(fields["temperature_monthly_c"].mean(axis=0), c.temperature_c,
                       atol=1e-3)
    assert (fields["precipitation_monthly_mm"] >= 0).all()
    wet = c.precipitation_mm > 0
    assert np.allclose(fields["precipitation_monthly_mm"].sum(axis=0)[wet],
                       c.precipitation_mm[wet], rtol=1e-4)

    _, lean, _ = export.load_native(_with_seasons(world, tmp_path).files["native"], grid=g,
                                    monthly=False)
    assert "temperature_monthly_c" not in lean


def test_the_months_can_still_be_stored(world, tmp_path):
    """For a reader outside this repository that opens the archive directly."""
    g, crust, res, b, ex, hyd = world
    ex2 = _with_seasons(world, tmp_path, export_monthly=True)
    with np.load(ex2.files["native"]) as d:
        assert np.array_equal(d["field_temperature_monthly_c"],
                              _months(res.climate)[0].astype(np.float32))
        assert d["field_precipitation_monthly_mm"].shape == (12, g.cell_count)


def test_a_version_1_archive_still_loads(world, tmp_path):
    """Worlds saved before the format changed: months stored, no seasons, no format key."""
    g, crust, res, b, ex, hyd = world
    t_m, p_m = (m.astype(np.float32) for m in _months(res.climate))
    path = tmp_path / "old.npz"
    np.savez_compressed(path, field_elevation=res.elevation,
                        field_temperature_monthly_c=t_m, field_precipitation_monthly_mm=p_m,
                        _n=np.int64(g.n), _radius_km=np.float64(g.radius_km),
                        _seed=np.int64(1), _params_json=np.array("{}"))
    _, fields, meta = export.load_native(path, grid=g)
    assert meta["format"] == 1
    assert np.array_equal(fields["temperature_monthly_c"], t_m)
    assert np.array_equal(fields["precipitation_monthly_mm"], p_m)


def test_the_tectonics_reach_the_archive(world, tmp_path):
    """Stage 1 knows where the plates meet, how they move and which crust is continental,
    and all of it used to stop at the export. Anything scored against plate setting needs
    these, and none is recoverable from the elevation that erosion has since reworked.

    Exported separately from the fixture for the same reason as the monthly fields: the
    bytes-per-cell bound there guards against storing geometry."""
    g, crust, res, b, ex, hyd = world
    pl = crust.plates
    sent = {"plate_id": pl.plate_id, "boundary_type": pl.boundary_type,
            "boundary_stress": pl.boundary_stress, "boundary_speed": pl.boundary_speed,
            "boundary_slip": pl.boundary_slip,
            "boundary_dist_km": pl.boundary_dist_km,
            "nearest_boundary": pl.nearest_boundary,
            "crust_thickness": crust.crust_thickness, "uplift": crust.uplift,
            "is_continental": crust.is_continental,
            "plate_advance": plates.plate_advance(g, pl),
            "fossil_overriding": crust.fossil.overriding,
            "fossil_rift_dist_km": crust.fossil.rift_dist_km}
    ex2 = export.export_world(tmp_path, g, res.elevation, crust.land_mask, seed=1, **sent)
    _, fields, _ = export.load_native(ex2.files["native"])

    for name, arr in sent.items():
        assert np.array_equal(fields[name], arr), f"{name} did not round-trip"
    # Masks travel as uint8, like land_mask.
    assert fields["is_continental"].dtype == np.uint8
    assert fields["fossil_overriding"].dtype == np.uint8
    # The index that carries a boundary's properties inland has to stay an index.
    assert fields["nearest_boundary"].dtype == np.int32


def test_a_generated_world_ships_the_plate_fields_its_seed_gives(tmp_path):
    """The generator itself, at a size that takes seconds. What an older set of plates left
    and how each plate moves can be drawn again from the seed, so a world made before these
    fields shipped can still be scored with them."""
    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "generate_world.py"
    subprocess.run([sys.executable, str(script), "--n", "32", "--seed", "3", "--steps", "2",
                    "--passes", "1", "--size", "small", "--out", str(tmp_path)],
                   check=True, capture_output=True)
    g, fields, meta = export.load_native(tmp_path / "world.npz")
    pp = plates.PlateParams(**meta["params"]["plates"])
    pl = plates.build_plates(g, pp, meta["seed"])
    old = fossil.fossil_epoch(g, fields["is_continental"], pl, pp, meta["seed"])
    for name, again in (("plate_advance", plates.plate_advance(g, pl, pp)),
                        ("fossil_belt_dist_km", old.belt_dist_km),
                        ("fossil_subduction", old.subduction),
                        ("fossil_overriding", old.overriding),
                        ("fossil_rift_dist_km", old.rift_dist_km)):
        assert np.array_equal(fields[name], again), name
        assert np.ptp(fields[name]) > 0, f"{name} is the same everywhere"
    resources = json.loads((tmp_path / "manifest.json").read_text())["resources"]
    assert len(resources) == 10
    for name, entry in resources.items():
        assert fields[f"resource_{name}"].dtype == np.uint16, name
        assert (entry["amount"] is None) == (name in ("flint", "nitrate")), name


def test_native_archive_rebuilds_the_grid_rather_than_storing_it(world):
    """Geometry is regenerable from n, so it must not be paying to store it: the cached
    grid at n=785 alone is 650 MB."""
    g, crust, res, b, ex, hyd = world
    size = pathlib.Path(ex.files["native"]).stat().st_size
    per_cell = size / g.cell_count
    assert per_cell < 40, f"{per_cell:.0f} bytes/cell suggests geometry is being stored"
    grid2, _, _ = export.load_native(ex.files["native"])
    assert np.allclose(grid2.xyz, g.xyz)


def test_manifest_records_provenance(world):
    g, crust, res, b, ex, hyd = world
    m = json.loads(pathlib.Path(ex.files["manifest"]).read_text())
    assert m["seed"] == 1
    assert m["grid"]["n"] == g.n
    assert m["params"]["note"] == "test"
    assert m["metrics"]["theta"] == 0.45
    assert 0.0 < m["land_fraction"] < 1.0


def test_the_renderer_can_rebuild_its_raster_from_the_archive(world):
    """render_world.py is now the only consumer, and it samples the mesh itself. If the
    archive cannot produce a raster, the world cannot be looked at."""
    from terrain import amplify
    g, crust, res, b, ex, hyd = world
    _, fields, _ = export.load_native(ex.files["native"], grid=g)

    pts, shape = amplify.equirect_points(256)
    nearest, _ = amplify.neighbour_weights(g, pts, k=1)
    z = np.asarray(fields["elevation"])[nearest].reshape(shape)
    codes = set(np.unique(np.asarray(fields["biome"])[nearest]).tolist())

    assert z.shape == (128, 256)
    assert np.isfinite(z).all()
    # Nearest sampling manufactures nothing: every pixel is some cell's own value.
    assert set(np.unique(z).tolist()).issubset(set(np.unique(res.elevation).tolist()))
    assert codes.issubset(set(biomes.NAMES)), f"invented biome codes: {codes}"


def test_the_ice_reaches_the_archive(world, tmp_path):
    g, crust, res, b, ex, hyd = world
    ice = crust.land_mask & (np.abs(g.lat) > 70)
    flux = np.where(ice, 1e-3, 0.0).astype(np.float32)
    ex2 = export.export_world(tmp_path, g, res.elevation, crust.land_mask, seed=1,
                              glacier=ice, ice_flux=flux)
    _, fields, _ = export.load_native(ex2.files["native"], grid=g)
    assert fields["glacier"].dtype == np.uint8
    assert np.array_equal(fields["glacier"].astype(bool), ice)
    assert np.array_equal(fields["ice_flux_km3_per_yr"], flux)


# --------------------------------------------------------------------------------------
# Land shares: Earth-size worlds are format 3
# --------------------------------------------------------------------------------------

GENERATE = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "generate_world.py"
# The design's Part 5: name -> (dtype, rows; 0 for one row per cell).
SHARE_FIELDS = {"share_floor": (np.uint16, 0), "share_gentle": (np.uint16, 0),
                "share_steep": (np.uint16, 0), "share_cold": (np.uint16, 0),
                "share_floor_watered": (np.uint16, 0),
                "floor_width_m": (np.float32, 0), "floor_height_m": (np.float32, 0),
                "floor_river": (np.int32, 0), "band_height_m": (np.float32, 4),
                "zone_code": (np.int8, 3), "zone_share": (np.uint8, 3)}


def _generate(out, *extra):
    """Make a world and read it back on the grid it was made on, as check_earth.py does."""
    sys.path.insert(0, str(GENERATE.parent))
    from generate_world import load_world_grid

    subprocess.run([sys.executable, str(GENERATE), "--n", "16", "--seed", "1", "--steps", "2",
                    "--passes", "1", "--out", str(out), *extra],
                   check=True, capture_output=True)
    return export.load_native(pathlib.Path(out) / "world.npz", grid=load_world_grid(out),
                              monthly=False)


# Seed 8 at n=16 has cold, steep cells outside any earlier soil rule, which seed 1 lacks.
EARTH = ("--size", "earth", "--seed", "8")


@pytest.fixture(scope="module")
def earth_world(tmp_path_factory):
    out = tmp_path_factory.mktemp("earth")
    g, fields, meta = _generate(out, *EARTH)
    return out, g, fields, meta


def test_the_shares_reach_the_archive(earth_world):
    from terrain import shares

    out, g, fields, meta = earth_world
    assert meta["format"] == 3
    for name, (dtype, rows) in SHARE_FIELDS.items():
        assert fields[name].dtype == dtype, name
        assert fields[name].shape == ((g.cell_count,) if rows == 0 else (rows, g.cell_count)), name
    assert not {k for k in fields if k.startswith("share_")} - set(SHARE_FIELDS)
    dry = fields["land_mask"].astype(bool) & ~fields["lake_mask"].astype(bool)
    # Part of the floor, so never more than it, and none off dry land.
    assert (fields["share_floor_watered"] <= fields["share_floor"]).all()
    assert fields["share_floor_watered"].any() and not fields["share_floor_watered"][~dry].any()
    kinds = np.stack([fields[f"share_{k}"] for k in shares.KINDS]).astype(np.int64)
    assert (kinds[:, dry].sum(axis=0) == 65535).all()
    assert (fields["zone_share"][:, dry].astype(np.int64).sum(axis=0) == 255).all()

    # The manifest: the rules, the tiles they were fitted on, the share of land in each kind.
    m = json.loads((out / "manifest.json").read_text())["shares"]
    rules = json.loads(shares.FITTED_RULES_PATH.read_text())
    assert m["rules"] == rules["rules"]
    assert m["fit_tiles"] == [t["name"] for t in rules["fit_tiles"]]
    a = g.area.astype(np.float64)[dry]
    for k in shares.KINDS:
        want = float((a * fields[f"share_{k}"][dry] / 65535.0).sum() / a.sum())
        assert m["land_share"][k] == pytest.approx(want, rel=1e-9), k
    assert sum(m["land_share"].values()) == pytest.approx(1.0)


def test_an_earth_world_uses_its_floor_for_riparian_and_its_steep_ground_for_thin_soil(
        earth_world):
    """Both ways: riparian is exactly dry country with floor on half the cell or more, and
    THIN is exactly the cells no earlier soil rule took whose ground outside the floor is
    half or more steep, cold ground included (`shares.steep_fraction`)."""
    from terrain import shares, soil

    out, g, fields, meta = earth_world
    land, lake = fields["land_mask"].astype(bool), fields["lake_mask"].astype(bool)
    dry = land & ~lake
    big_floor = dry & (fields["share_floor"] >= 0.5 * 65535)
    riparian = fields["biome"] == biomes.RIPARIAN
    assert not (riparian & ~big_floor).any()
    assert not np.isin(fields["biome"][big_floor & ~riparian], biomes._DRY).any()

    z = fields["elevation"]
    steep = shares.steep_fraction(z, shares.neighbour_spread_m(z, g.neighbours),
                                  shares.ShareRules.fitted())
    wet = fields["wetland"].astype(bool)
    open_ground = (dry & ~fields["glacier"].astype(bool) & ~wet
                   & (fields["sediment_m"] < 2.0))
    thin = fields["soil"] == soil.THIN
    np.testing.assert_array_equal(thin, open_ground & (steep >= soil.THIN_STEEP_SHARE))
    # The world has what the test is about: thin soil on mostly cold ground.
    assert (thin & (fields["share_cold"] >= 0.5 * 65535)).any()


def test_the_shares_are_those_of_the_saved_fields(earth_world):
    """What ships can be made again from the archive alone, as scripts/check_earth.py does
    for a world saved without them."""
    from terrain import shares

    out, g, fields, meta = earth_world
    again = shares.compute(
        g, fields["elevation"], fields["land_mask"].astype(bool),
        fields["lake_mask"].astype(bool), fields["flow_receiver"],
        fields["discharge_km3_per_yr"], fields["temperature_season_c"],
        fields["precipitation_season_mm"], fields["precipitation_mm"],
        shares.ShareRules.fitted(), drainage_km2=fields["drainage_km2"],
        lapse_c_per_km=meta["params"]["climate"]["lapse_rate_c_per_km"])
    for name in SHARE_FIELDS:
        np.testing.assert_array_equal(again[name], fields[name], err_msg=name)


def test_an_earth_world_repeats_exactly(earth_world, tmp_path):
    out, g, fields, meta = earth_world
    _, again, meta2 = _generate(tmp_path, *EARTH)
    assert set(again) == set(fields)
    for name in fields:
        np.testing.assert_array_equal(again[name], fields[name], err_msg=name)


@pytest.fixture(scope="module")
def small_world(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    g, fields, meta = _generate(out, "--size", "small")
    return out, g, fields, meta


def test_a_small_world_is_still_format_2(small_world):
    tmp_path, _, fields, meta = small_world
    assert meta["format"] == 2
    assert not set(fields) & set(SHARE_FIELDS)
    assert "shares" not in json.loads((tmp_path / "manifest.json").read_text())


SMALL_PRINT = pathlib.Path(__file__).with_name("small_world_n16.json")


def _fingerprint(out):
    """What the small planet's archive and manifest hold, in a form that survives a move.

    Every array by a hash of its bytes, so one changed cell shows; float arrays also by their
    NaN count, sum, min and max, which say how large a change was. The manifest less its
    `files` entry, which names the folder.
    """
    import hashlib

    prints = {}
    with np.load(pathlib.Path(out) / "world.npz", allow_pickle=False) as d:
        for k in sorted(d.files):
            a = d[k]
            if k == "_params_json":
                prints[k] = json.loads(str(a))
            else:
                b = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<")))
                prints[k] = {"dtype": str(a.dtype), "shape": list(a.shape),
                             "sha256": hashlib.sha256(b.tobytes()).hexdigest()}
                if a.dtype.kind == "f":
                    x = a.astype(np.float64).ravel()
                    ok = np.isfinite(x)
                    prints[k].update(
                        nan=int((~ok).sum()), sum=float(x[ok].sum()),
                        min=float(x[ok].min()) if ok.any() else None,
                        max=float(x[ok].max()) if ok.any() else None)
    manifest = json.loads((pathlib.Path(out) / "manifest.json").read_text())
    manifest.pop("files", None)
    prints["manifest"] = manifest
    return prints


def test_the_small_planet_makes_the_world_it_always_has(small_world):
    """A guard on `--size small`: every array and the manifest of an n=16 world against the
    values committed in tests/small_world_n16.json. Earth-size work must leave the small
    planet as it was. To record a deliberate change, run with TERRAIN_RECORD_SMALL=1 and
    commit the file with the change that explains it. Arrays are compared bit for bit: a
    machine or library whose last floating-point bits differ fails with the same sums, and
    then has to record its own."""
    import os

    out = small_world[0]
    got = json.loads(json.dumps(_fingerprint(out)))
    if os.environ.get("TERRAIN_RECORD_SMALL") == "1":
        SMALL_PRINT.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(SMALL_PRINT.read_text())
    assert sorted(got) == sorted(want)
    for k in want:
        if k == "manifest":
            assert json.dumps(got[k], sort_keys=True) == json.dumps(want[k], sort_keys=True) \
                or _close(got[k], want[k]), k
        else:
            assert got[k] == want[k], k


def test_the_guard_notices_one_changed_cell(small_world, tmp_path):
    """Including the two distances to old boundaries, whose far cells hold a huge number that
    once hid any change in the rest."""
    import shutil

    out = small_world[0]
    with np.load(out / "world.npz", allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    shutil.copy(out / "manifest.json", tmp_path / "manifest.json")
    for k in ("field_elevation", "field_fossil_belt_dist_km", "field_fossil_rift_dist_km"):
        a = arrays[k].copy()
        a[7] = np.nextafter(a[7], np.float32(0.0))
        np.savez_compressed(tmp_path / "world.npz", **{**arrays, k: a})
        was, now = _fingerprint(out), _fingerprint(tmp_path)
        assert [name for name in was if was[name] != now[name]] == [k]


def _close(a, b):
    """Manifests equal up to a part in a million in their numbers."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_close, a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return b == pytest.approx(a, rel=1e-6, abs=1e-6)
    return a == b


def test_a_format_2_file_still_loads(world, tmp_path):
    g, crust, res, b, ex, hyd = world
    path = export.save_native(tmp_path / "world.npz", g, {"elevation": res.elevation}, seed=1)
    _, fields, meta = export.load_native(path, grid=g)
    assert meta["format"] == 2
    assert not any(k.startswith("share_") for k in fields)
    assert np.array_equal(fields["elevation"], res.elevation)


def test_save_native_writes_format_3_only_with_shares(world, tmp_path):
    g, crust, res, b, ex, hyd = world
    n = g.cell_count
    sh = {"share_floor": np.full(n, 65535, np.uint16), "zone_code": np.full((3, n), -1, np.int8)}
    path = export.save_native(tmp_path / "w.npz", g, {"elevation": res.elevation}, seed=1,
                              shares=sh)
    _, fields, meta = export.load_native(path, grid=g)
    assert meta["format"] == 3
    for k, v in sh.items():
        assert fields[k].dtype == v.dtype and np.array_equal(fields[k], v), k


def test_exporting_shares_leaves_the_masks_passed_in_unchanged(world, tmp_path):
    """The manifest's dry land is land less lake; working it out must not clear the lake
    cells out of the caller's own land mask."""
    g, crust, res, b, ex, hyd = world
    n = g.cell_count
    land = crust.land_mask.astype(bool).copy()
    lake = np.zeros(n, dtype=bool)
    lake[np.flatnonzero(land)[:5]] = True
    land_before, lake_before = land.copy(), lake.copy()
    sh = {f"share_{k}": np.where(land & ~lake, 65535 if k == "gentle" else 0, 0).astype(
        np.uint16) for k in ("floor", "gentle", "steep", "cold")}
    export.export_world(tmp_path, g, res.elevation, land, seed=1, lake_mask=lake, shares=sh)
    assert np.array_equal(land, land_before), "the land mask passed in was changed"
    assert np.array_equal(lake, lake_before)
