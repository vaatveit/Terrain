"""Relief-shade any continuous layer so creases and steps show. crease.py world layer [log] -> img/.../<layer>_relief.png"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
w, k = sys.argv[1], sys.argv[2]; log = len(sys.argv) > 3
raw = np.load(f"img/world_{w}/raw.npz"); a = raw[k].astype(np.float64)
if log: a = np.log10(np.maximum(a, 0) + 1)
faces = []
for f in range(6):
    gy, gx = np.gradient(a[f]); 
    # second derivative magnitude (creases) + directional shade
    s = np.percentile(np.hypot(gx, gy), 90) + 1e-12
    sh = np.clip(0.5 + (gx - gy) / s * 0.25, 0, 1)
    faces.append((sh * 255).astype(np.uint8))
top = np.concatenate(faces[:3], 1); bot = np.concatenate(faces[3:], 1)
Image.fromarray(np.concatenate([top, bot], 0)).convert("RGB").save(f"img/world_{w}/{k}_relief.png"); print("ok", k)
