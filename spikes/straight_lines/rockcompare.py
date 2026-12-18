"""Rock, before and after, on every cube face, with the old plate boundary drawn in white."""
import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
import sys, json, dataclasses, numpy as np
from PIL import Image
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts")
import render
from terrain import lithology, plates, scale, fossil
import generate_world as gw
size = scale.get("earth"); g = gw.load_or_build(785, size.radius_km)
idx = render.nearest_index()
pal = np.zeros((9, 3), np.uint8)
for k, c in lithology.COLOURS.items(): pal[k] = (np.array(c) * 255).astype(np.uint8)
rows = []
for w in sys.argv[1:]:
    d = np.load(f"C:/Projects/Data/world_{w}/world.npz"); seed = int(d["_seed"])
    rec = json.loads(str(d["_params_json"]))["plates"]
    known = {x.name for x in dataclasses.fields(plates.PlateParams)}
    pp = dataclasses.replace(size.plates, **{k: v for k, v in rec.items() if k in known})
    old = plates.build_plates(g, pp, seed + fossil.SEED_OFFSET).plate_id
    img = pal[d["field_rock"]][idx]
    edge = old[idx]; e = np.zeros(edge.shape, bool)
    e[:, 1:, :] |= edge[:, 1:, :] != edge[:, :-1, :]; e[:, :, 1:] |= edge[:, :, 1:] != edge[:, :, :-1]
    land = (d["field_land_mask"] > 0)[idx]
    img[e & land] = 255
    rows.append(img)
for f in range(6):
    Image.fromarray(np.concatenate([r[f] for r in rows], 1)).save(f"rock_face{f}_{'_vs_'.join(sys.argv[1:])}.png")
print("ok")
