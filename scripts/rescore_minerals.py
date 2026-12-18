"""Score a saved world's minerals again under the current settings, terrain unchanged.

For a change to `MineralParams` alone, such as new weights from tune_mineral_weights.py:
the ten resource fields, the manifest's amounts and the recorded mineral settings are
rewritten, and nothing else in the world moves. `--check` instead scores the world under the
settings it records and compares with its fields, which must agree to the last step of the
16-bit scale; it writes nothing.

Run:  .venv\\Scripts\\python.exe scripts\\rescore_minerals.py C:/Projects/Data/world_42_g
"""

import argparse
import dataclasses
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import export, minerals, plates, scale  # noqa: E402

from generate_world import load_or_build, recorded_radius_km  # noqa: E402


def recorded_params(cls, recorded, base):
    """`base` with the fields of `cls` that `recorded` holds put back."""
    known = {f.name for f in dataclasses.fields(cls)}
    return dataclasses.replace(base, **{k: v for k, v in recorded.items() if k in known})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("worlds", nargs="+", help="world directories holding world.npz")
    ap.add_argument("--check", action="store_true",
                    help="score under the recorded settings and compare; write nothing")
    args = ap.parse_args()

    for world in map(pathlib.Path, args.worlds):
        radius = recorded_radius_km(world)
        size = scale.get("small" if radius is None else "earth")
        with np.load(world / "world.npz", allow_pickle=False) as d:
            payload = {k: d[k] for k in d.files}
        params = json.loads(str(payload["_params_json"]))
        if params.get("size", "small") != size.name:
            raise SystemExit(f"{world}: records size {params.get('size')}, radius says "
                             f"{size.name}")
        grid = load_or_build(int(payload["_n"]), size.radius_km)
        _, fields, meta = export.load_native(world / "world.npz", grid=grid, monthly=False)
        plate_params = recorded_params(plates.PlateParams, params["plates"], size.plates)
        mineral_params = (recorded_params(minerals.MineralParams, params["minerals"],
                                          size.minerals) if args.check else size.minerals)
        ore = minerals.resources(minerals.score_world(grid, meta["seed"], fields, plate_params,
                                                      mineral_params), mineral_params)
        new = {f"field_resource_{name}": np.round(np.asarray(score) * 65535.0).astype(np.uint16)
               for name, score in ore.items()}
        if args.check:
            worst = max(int(np.abs(payload[k].astype(np.int64) - v).max())
                        for k, v in new.items())
            print(f"{world}: largest difference from the saved fields {worst} of 65535")
            if worst > 1:
                raise SystemExit(1)
            continue

        payload.update(new)
        params["minerals"] = scale.recorded(size.minerals, size)
        payload["_params_json"] = np.array(json.dumps(params, default=str))   # as save_native
        tmp = world / "world.npz.new"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **payload)
        tmp.replace(world / "world.npz")

        manifest_path = world / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["params"]["minerals"] = params["minerals"]
        for name, entry in manifest.get("resources", {}).items():
            entry["amount"] = size.minerals.amount.get(name)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        land = fields["land_mask"].astype(bool)
        print(f"{world}: rescored; " + ", ".join(
            f"{name} on {grid.area[land & (s > 0.1)].sum() / grid.area[land].sum():.2%}"
            for name, s in ore.items()))


if __name__ == "__main__":
    main()
