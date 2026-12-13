"""Shared by the throwaway mineral spikes: command line, grid, flooding and distance helpers.

These three scripts produced the measurements quoted in mineral-plan.md. They are prototypes,
not the implementation: dense, untested, and kept only so the numbers can be re-measured when
the terrain, plates or climate change. Delete them once the plan is built.

    python spikes/minerals/rain_by_latitude.py     is there a dry subtropical belt?
    python spikes/minerals/deposit_rules.py        first rules: land covered, share balance
    python spikes/minerals/gap_additions.py        additions 1-7; reads deposit_rules.json

Each runs on the plan's own worlds unless some are named. Results go to a JSON file beside the
script, which is committed: re-run, then `git diff` shows what moved. Production worlds only
(n=785). The last script takes 15 minutes or so on nine worlds.
"""
import argparse, json, pathlib, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from terrain import plates                    # noqa: E402
from terrain.grid import Grid                 # noqa: E402

SIX = ["world_42_v", "world_1_v", "world_149_v", "world_999_v", "world_99_v", "world_pi_v"]
NINE = SIX + ["world_2067063222_v", "world_5742340278_v", "world_deadbeef_v"]
_ap = argparse.ArgumentParser()
_ap.add_argument("worlds", nargs="*")
_ap.add_argument("--data", default=r"C:\Projects\Data", help="folder holding the saved worlds")
_ap.add_argument("--grid", default=str(ROOT / "data" / "grid_n785_r64927m.npz"),
                 help="grid file; a worktree has none, so point this at the main checkout's")
ARGS = _ap.parse_args()


def world(name):
    return np.load(pathlib.Path(ARGS.data) / name / "world.npz")


def save(name, results):
    """Four significant figures, so that a re-run only differs where something moved."""
    def tidy(v):
        if isinstance(v, dict):
            return {k: tidy(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [tidy(x) for x in v]
        return v if isinstance(v, (str, int)) else float(f"{float(v):.4g}")
    (HERE / name).write_text(json.dumps(tidy(results), indent=1, sort_keys=True) + "\n",
                             encoding="utf8", newline="\n")


g = Grid.load(pathlib.Path(ARGS.grid))
N = g.cell_count; nb = g.neighbours; A = g.area.astype(float)
al = np.abs(np.degrees(np.arcsin(np.clip(g.xyz[:,2],-1,1))))
ii = np.repeat(np.arange(N), nb.shape[1]); jj = nb.ravel(); ok = jj>=0; ii, jj = ii[ok], jj[ok]
def label(m):
    k = m[ii]&m[jj]; G = csr_matrix((np.ones(k.sum(),bool),(ii[k],jj[k])),shape=(N,N))
    _, l = connected_components(G, directed=False); return l
def flood(z, L, h):
    m = z < h; l = label(m); sea = np.bincount(l[~L & m], A[~L & m], minlength=N).argmax(); return m & (l==sea)
def dist(src, cap): 
    d = np.empty(N,np.float32); plates.boundary_distance(src, g.xyz, g.radius_km, d, np.empty(N,np.int32), cap); return d
