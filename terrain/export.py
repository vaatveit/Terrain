"""Stage 9: export.

ONE artifact. The per-cell field arrays plus the grid frequency and the seed. The grid is
fully regenerable from n alone, so there is no reason to store 650 MB of geometry alongside
the fields. This is the format to reload, to render, and to continue simulating from.

There used to be a second: equirectangular GeoTIFFs, justified on the grounds that real
DEMs arrive as GeoTIFF, so one metrics implementation would serve generated and real
terrain alike. That justification did not survive contact. `verify_roundtrip` -- which
existed to exercise the claim -- had to document that its numbers were NOT comparable to
the SRTM references, because a window wide enough to span three decades of drainage area
also spans tens of degrees of latitude, where equirectangular cells are badly distorted.
The world is judged by the mesh metrics, `terrain/metrics.py` run on the mesh graph. Real
DEMs still arrive as GeoTIFF and `terrain/dem.py` still reads them; nothing about that
needed the export to be one too.

The manifest records the parameters and the measured metrics next to the data. A world
whose provenance is lost is not reproducible even when the generator is deterministic.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np

# 1: twelve monthly rows of temperature and rainfall, and no `_format` key.
# 2: the four seasons they were interpolated from. `load_native` rebuilds the months.
# 3: format 2 plus the land shares inside each cell (`shares.compute`); Earth-size worlds.
FORMAT = 2
FORMAT_SHARES = 3


def save_native(path, grid, fields: dict, seed: int, params: dict = None, shares: dict = None):
    """Field arrays plus the little that is needed to rebuild the grid.

    `shares`, the fields of `shares.compute`, are stored as fields too and make the file
    format 3; without them it is format 2, as before they existed.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"field_{k}": np.asarray(v) for k, v in fields.items()}
    for k, v in (shares or {}).items():
        payload[f"field_{k}"] = np.asarray(v)
    payload["_format"] = np.int64(FORMAT_SHARES if shares else FORMAT)
    payload["_n"] = np.int64(grid.n)
    payload["_radius_km"] = np.float64(grid.radius_km)
    payload["_seed"] = np.int64(seed)
    payload["_params_json"] = np.array(json.dumps(params or {}, default=str))
    np.savez_compressed(path, **payload)
    return path


def _rebuild_months(fields):
    """The monthly rows from the seasonal ones: the months Koppen classified on."""
    from terrain import koppen

    if "temperature_monthly_c" not in fields and "temperature_season_c" in fields:
        fields["temperature_monthly_c"] = koppen.monthly_from_seasons(
            fields["temperature_season_c"]).astype(np.float32)
    if "precipitation_monthly_mm" not in fields and "precipitation_season_mm" in fields:
        fields["precipitation_monthly_mm"] = koppen.monthly_precipitation(
            fields["precipitation_season_mm"],
            fields.get("precipitation_mm")).astype(np.float32)


def load_native(path, grid=None, monthly=True):
    """Reload field arrays and rebuild the grid from n. Returns (grid, fields, meta).

    Pass `grid` to supply one already in hand -- rebuilding at n=785 is minutes of work,
    and a caller with the cached grid on disk should not pay it twice. A grid whose radius
    is not the one the archive records is refused: every area and distance would be in the
    wrong kilometres. An archive that records no radius takes the grid it is given.
    `monthly=False` skips rebuilding the twelve monthly rows, 600 MB at n=785, for a caller
    that reads neither.
    """
    from terrain.flow import crossing_ease
    from terrain.grid import build_goldberg

    d = np.load(path, allow_pickle=False)
    if grid is None:
        grid = build_goldberg(int(d["_n"]), radius_km=float(d["_radius_km"]))
    elif "_radius_km" in d.files and not np.isclose(grid.radius_km, float(d["_radius_km"]),
                                                    rtol=1e-9):
        raise ValueError(f"{path}: the grid given has radius {grid.radius_km:,.3f} km, but the "
                         f"world was made at {float(d['_radius_km']):,.3f} km")
    fields = {k[len("field_"):]: d[k] for k in d.files if k.startswith("field_")}
    if monthly:
        _rebuild_months(fields)
    params = json.loads(str(d["_params_json"]))
    # The world's own ease of crossing, so a routing of the loaded world follows the rivers
    # it shipped with.
    spread = ((params or {}).get("lem") or {}).get("crossing_spread", 0.0)
    if spread or grid.ease is not None:
        grid = dataclasses.replace(grid, ease=crossing_ease(
            grid.neighbours, int(d["_seed"]), spread) if spread else None)
    meta = {"format": int(d["_format"]) if "_format" in d.files else 1, "n": int(d["_n"]),
            "seed": int(d["_seed"]),
            "params": params}
    return grid, fields, meta


@dataclasses.dataclass
class ExportResult:
    directory: pathlib.Path
    files: dict
    manifest: dict


def export_world(out_dir, grid, elevation, land_mask, seed, *, slope=None,
                 drainage_km2=None, temperature_c=None, precipitation_mm=None,
                 biome=None, koppen=None, flow_receiver=None, discharge=None,
                 river_width_m=None, margin_class=None,
                 flow_peak_month=None, flow_peak_ratio=None, flow_low_ratio=None,
                 wetness_index=None, wetland=None, salt_flat=None,
                 lake_mask=None, lake_level_m=None, lake_depth_m=None, lake_id=None,
                 endorheic=None, lakes=None, glacier=None, ice_flux=None,
                 temperature_season_c=None, precipitation_season_mm=None, months=None,
                 export_monthly=False,
                 plate_id=None, boundary_type=None, boundary_stress=None,
                 boundary_speed=None, boundary_slip=None,
                 boundary_dist_km=None, nearest_boundary=None,
                 subduction=None, overriding_plate=None, plate_advance=None, foreland=None,
                 fossil_belt_dist_km=None, fossil_subduction=None, fossil_overriding=None,
                 fossil_rift_dist_km=None, craton=None, fossil_collision=None,
                 fossil_arc=None,
                 rock=None, sediment_m=None, soil=None, paleolatitude_100myr_deg=None,
                 crust_thickness=None, uplift=None, is_continental=None,
                 resources=None, resource_amounts=None, shares=None, share_rules=None,
                 params=None, metrics_summary=None) -> ExportResult:
    """Write the native archive and the manifest.

    `shares` is the dict of `shares.compute` and `share_rules` the `ShareRules` it was made
    with. Given, the archive is format 3 and the manifest records them under "shares".
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}

    def as_flag(arr):
        # Masks travel as uint8, matching land_mask, so the archive carries one boolean
        # convention rather than two.
        return None if arr is None else np.asarray(arr).astype(np.uint8)

    def as_u16(score):
        # A 0..1 score at 1/65535. A byte was too coarse: the weakest deposit types peak at
        # a step or less of 255 once tuned. Ten float32 fields would be twice the size.
        return np.round(np.asarray(score) * 65535.0).astype(np.uint16)

    fields = {"elevation": elevation, "land_mask": land_mask.astype(np.uint8)}
    for name, arr in (("temperature_c", temperature_c),
                      ("precipitation_mm", precipitation_mm), ("biome", biome),
                      # Alongside biome, not instead of it: Whittaker is what the renderer
                      # colours by and what every tuned share in the docs is measured
                      # against. Koppen is int8 because ocean is -1, not a code.
                      ("koppen", koppen),
                      ("slope", slope), ("drainage_km2", drainage_km2),
                      # The flow tree, as cell ids rather than edge slots. A slot would need
                      # a sentinel for the terminating case; `rec[i] == i` gets it free, and
                      # cell ids chain -- follow them and you walk downstream to the sea.
                      # The exit EDGE is `nbr[i] == rec[i]`, derived on load, not stored.
                      ("flow_receiver", flow_receiver),
                      ("discharge_km3_per_yr", discharge),
                      # No river_mask: it would be `river_width_m > 0` verbatim.
                      ("river_width_m", river_width_m),
                      # The flow's year. The month is a row of the rebuilt monthly fields.
                      ("flow_peak_month", flow_peak_month),
                      ("flow_peak_ratio", flow_peak_ratio),
                      ("flow_low_ratio", flow_low_ratio),
                      ("wetness_index", wetness_index),
                      ("wetland", as_flag(wetland)),
                      ("salt_flat", as_flag(salt_flat)),
                      # Passive versus active coast. Computed in Stage 1 and, until now,
                      # dropped on the floor -- it never reached the archive, so the one
                      # thing that knows where mountains meet the sea was recomputable only
                      # by regenerating the plates.
                      ("margin_class", margin_class),
                      # The rest of what Stage 1 knew. Erosion reworks the elevation these
                      # produced, so none of it can be read back off the finished world, and
                      # anything scored against plate setting -- arc, collision, rift -- needs
                      # it. `nearest_boundary` is what carries a boundary cell's type, stress
                      # and speed inland: index the three with it.
                      ("plate_id", plate_id),
                      ("boundary_type", boundary_type),
                      ("boundary_stress", boundary_stress),
                      ("boundary_speed", boundary_speed),
                      ("boundary_slip", boundary_slip),
                      ("boundary_dist_km", boundary_dist_km),
                      ("nearest_boundary", nearest_boundary),
                      # Which way the closing goes: `plates.convergence`.
                      ("subduction", subduction),
                      ("overriding_plate", as_flag(overriding_plate)),
                      ("plate_advance", plate_advance),    # `plates.plate_advance`
                      ("foreland", foreland),
                      # What an older set of plates left behind: `fossil.fossil_epoch`.
                      ("fossil_belt_dist_km", fossil_belt_dist_km),
                      ("fossil_subduction", fossil_subduction),
                      ("fossil_overriding", as_flag(fossil_overriding)),
                      ("fossil_rift_dist_km", fossil_rift_dist_km),
                      # Earth size only: the old belt's two weights, averaged along it.
                      ("fossil_collision", fossil_collision),
                      ("fossil_arc", fossil_arc),
                      ("craton", as_flag(craton)),
                      ("rock", rock),                      # `lithology` codes; 0 at sea
                      ("sediment_m", sediment_m),          # laid down and still there
                      ("soil", soil),                      # `soil` codes; 0 on water and ice
                      ("paleolatitude_100myr_deg", paleolatitude_100myr_deg),
                      ("crust_thickness", crust_thickness),
                      ("uplift", uplift),
                      ("is_continental", as_flag(is_continental)),
                      ("lake_mask", as_flag(lake_mask)),
                      ("lake_level_m", lake_level_m),
                      ("lake_depth_m", lake_depth_m),
                      ("lake_id", lake_id),
                      ("endorheic", as_flag(endorheic)),
                      # Standing ice, `glacial.ice_cover`; the ICE biome is this mask.
                      ("glacier", as_flag(glacier)),
                      ("ice_flux_km3_per_yr", ice_flux),
                      # The year, not just its mean: (4, N), one row per solved season.
                      # float32 on purpose -- these do not compress, and at n=785 they are
                      # the bulk of the archive. The months are interpolated from them with
                      # no free parameter, so they are rebuilt on load rather than stored.
                      ("temperature_season_c", None if temperature_season_c is None
                       else np.asarray(temperature_season_c, dtype=np.float32)),
                      ("precipitation_season_mm", None if precipitation_season_mm is None
                       else np.asarray(precipitation_season_mm, dtype=np.float32))):
        if arr is not None:
            fields[name] = arr
    # Where a sim should look for each resource: `minerals.resources`, 0..65535 for 0..1.
    # A score, not a deposit; see terrain/minerals.py.
    for name, score in (resources or {}).items():
        fields[f"resource_{name}"] = as_u16(score)
    if export_monthly:
        _rebuild_months(fields)
    files["native"] = str(save_native(out_dir / "world.npz", grid, fields, seed, params,
                                      shares=shares))

    manifest = {
        "grid": {"n": int(grid.n), "cells": int(grid.cell_count),
                 "radius_km": float(grid.radius_km),
                 "mean_spacing_km": float(np.mean(
                     grid.arc_dist[grid.neighbours >= 0]))},
        "seed": int(seed),
        "land_fraction": float(grid.area[land_mask].sum() / grid.area.sum()),
        "elevation_m": {"min": float(elevation.min()), "max": float(elevation.max())},
        "params": params or {},
        "metrics": metrics_summary or {},
        "files": files,
    }
    if resources:
        # What each resource field holds, and the factor that says how much of it there is
        # against the others: `MineralParams.amount`. None where nothing sets one.
        manifest["resources"] = {
            name: {"field": f"field_resource_{name}", "full_scale": 65535,
                   "amount": (resource_amounts or {}).get(name)} for name in resources}
    if shares:
        manifest["shares"] = _share_manifest(grid, land_mask, lake_mask, shares, share_rules)
    if lakes is not None:
        # field_lake_id indexes this table. Without it the ids are bare labels and the
        # per-lake quantities -- spill point, inflow, whether it is terminal -- are lost.
        manifest["lakes"] = list(lakes)
    if months is not None:
        # Row k of the monthly fields `load_native` rebuilds. Without the dates they are twelve unlabelled numbers,
        # and nothing in them says which hemisphere's summer is which.
        manifest["months"] = months
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    files["manifest"] = str(out_dir / "manifest.json")
    return ExportResult(out_dir, files, manifest)


def _share_manifest(grid, land_mask, lake_mask, shares, rules):
    """The rules the shares were made with, the tiles those were fitted on (None for rules
    that are not the fitted ones), and the share of dry land (land, not lake) in each kind,
    by area."""
    from terrain import shares as shares_mod

    rules = rules or shares_mod.ShareRules()
    fitted = json.loads(shares_mod.FITTED_RULES_PATH.read_text(encoding="utf-8"))
    is_fitted = rules == shares_mod.ShareRules.fitted()
    dry = np.array(land_mask, dtype=bool)          # a copy: the caller's mask stays as it is
    if lake_mask is not None:
        dry &= ~np.asarray(lake_mask, dtype=bool)
    area = grid.area.astype(np.float64)[dry]
    total = area.sum()
    land_share = {k: (float((area * shares[f"share_{k}"][dry].astype(np.float64)).sum()
                            / 65535.0 / total) if total > 0 else 0.0)
                  for k in shares_mod.KINDS}
    return {"rules": dataclasses.asdict(rules),
            "rules_file": "terrain/share_rules.json" if is_fitted else None,
            "fit_tiles": [t["name"] for t in fitted["fit_tiles"]] if is_fitted else None,
            "land_share": land_share,
            "land_share_of": "dry land (land, not lake), by area"}
