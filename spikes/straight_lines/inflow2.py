import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
import sys, numpy as np
sys.path.insert(0, ROOT)
from terrain import climate
import seam
G = seam.G; xyz = np.ascontiguousarray(G["xyz"], dtype=np.float64); nbr = np.ascontiguousarray(G["neighbours"]); N = len(xyz)
area = G["area"].astype(float); L = G["edge_len"].astype(float); ad = G["arc_dist"].astype(float)
print("edge_len shape", L.shape, "mean", L[nbr>=0].mean(), "arc", ad[nbr>=0].mean(), "area", area.mean())
on = seam.sets[0][0]
print("on-seam: area ratio", area[on].mean()/area[~on].mean(), "edge_len sd/mean on", (L[on].std()/L[on].mean()), "off", L[~on][nbr[~on]>=0].std()/L[~on][nbr[~on]>=0].mean())
ok = nbr >= 0; j = np.where(ok, nbr, 0)
rev = climate._reverse_slots(nbr, np.empty(nbr.shape, dtype=np.int32)); t = np.where(rev >= 0, rev, 0)
def report(name, f):
    r = [seam.stats(f, np.ones(N, bool), o, s) for o, s in seam.sets]
    s, c = r[0], np.array(r[1:])
    print(f"  {name:28s} seam ridge {s[0]:+.5f} |ridge| {s[1]:.5f}   controls {c[:,0].mean():+.5f} {c[:,1].mean():.5f}")
for ax in ([0.3, 0.5, 0.81], [1, 0.2, 0.1]):
    ax = np.array(ax, float); ax /= np.linalg.norm(ax); wind = np.cross(ax, xyz)
    print("axis", ax)
    # alignment per slot
    d = xyz[j] - (xyz[j] * xyz[:, None, :]).sum(2)[..., None] * xyz[:, None, :]
    d /= np.maximum(np.linalg.norm(d, axis=2), 1e-30)[..., None]
    al = np.maximum((wind[:, None, :] * d).sum(2), 0) * ok
    w0 = al / np.maximum(al.sum(1), 1e-30)[:, None]
    F = al * L
    w1 = F / np.maximum(F.sum(1), 1e-30)[:, None]
    report("now (align)", (w0[j, t] * ok).sum(1))
    report("V1 edge_len x align", (w1[j, t] * ok).sum(1))
    report("V1 as depth (A_j/A_i)", (w1[j, t] * ok * area[j]).sum(1) / area)
    report("V3 F_ji / Fout_i", (F[j, t] * ok).sum(1) / np.maximum(F.sum(1), 1e-30))
    report("now as depth", (w0[j, t] * ok * area[j]).sum(1) / area)
