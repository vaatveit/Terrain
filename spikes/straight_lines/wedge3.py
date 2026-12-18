"""Old-plate lines split in two: across the old boundary itself (real: the belt) and inside one old
plate (a wedge line, the fault). Rock and minerals, step on each against beside."""
import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
import sys, json, dataclasses, numpy as np
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts")
import generate_world as gw
from terrain import plates, scale, fossil
size = scale.get("earth"); g = gw.load_or_build(785, size.radius_km)
nb = np.where(g.neighbours >= 0, g.neighbours, 0); okn = g.neighbours >= 0
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); seed = int(d["_seed"])
    rec = json.loads(str(d["_params_json"]))["plates"]
    known = {x.name for x in dataclasses.fields(plates.PlateParams)}
    pp = dataclasses.replace(size.plates, **{k: v for k, v in rec.items() if k in known})
    old = plates.build_plates(g, pp, seed + fossil.SEED_OFFSET).plate_id
    land = d["field_land_mask"] > 0; fo = d["field_fossil_overriding"] > 0
    reach = d["field_fossil_belt_dist_km"] < 1e29
    pair = okn & land[:, None] & land[nb] & reach[:, None] & reach[nb]
    flip = pair & (fo[:, None] != fo[nb])
    inside, across = flip & (old[:, None] == old[nb]), flip & (old[:, None] != old[nb])
    calm = pair & (fo[:, None] == fo[nb]) & (old[:, None] == old[nb])
    print(f"== world_{w}: flips inside one old plate {inside.sum()}, across the old boundary {across.sum()}")
    for k in ("rock", "resource_flint", "resource_coal", "resource_tin", "resource_lead", "soil"):
        a = d["field_" + k]; cat = k in ("rock", "soil")
        f = a.astype(float) if cat else np.log10(a.astype(float) + 1)
        dif = (f[:, None] != f[nb]).astype(float) if cat else np.abs(f[:, None] - f[nb])
        c = dif[calm].mean()
        print(f"  {k:16s} inside x{dif[inside].mean()/c:5.2f}   across x{dif[across].mean()/c:5.2f}")
