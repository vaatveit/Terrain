import pathlib as _p
ROOT = str(_p.Path(__file__).resolve().parents[2]).replace("\\", "/")
import numpy as np, itertools
F=1024
xyz=np.load(ROOT + "/data/grid_n785_r64927m.npz")["xyz"]
V=xyz[:12]
edges=[(i,j) for i,j in itertools.combinations(range(12),2) if abs(V[i]@V[j]-0.4472136)<1e-3]
print(len(edges))
def proj(p):
    # returns face, x, y
    cands=[(p[0],p[1],p[2]),(-p[0],-p[1],p[2]),(p[1],-p[0],p[2]),(-p[1],p[0],p[2]),(p[2],p[1],-p[0]),(-p[2],p[1],p[0])]
    f=int(np.argmax([c[0] for c in cands])); d,u,v=cands[f]; u/=d; v/=d
    return f,(u+1)/2*F-0.5,(1-v)/2*F-0.5
if __name__=="__main__":
    for i,j in edges:
        pts=[proj((V[i]*(1-t)+V[j]*t)/np.linalg.norm(V[i]*(1-t)+V[j]*t)) for t in np.linspace(0,1,9)]
        print(i,j,' '.join(f"f{f}({x:.0f},{y:.0f})" for f,x,y in pts))
