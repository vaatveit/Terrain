"""Throwaway: is there a dry subtropical belt, and where is the driest ground? See common.py."""
from common import ARGS, A, WORLDS, al, save, world
import numpy as np

OUT={}
B=[(0,15),(15,25),(25,35),(35,45),(45,60),(60,90)]
for w in ARGS.worlds or WORLDS:
    d=world(w); F=lambda k:d["field_"+k]; L=F("land_mask")>0; P=F("precipitation_mm"); T=F("temperature_c")
    la=A[L].sum(); m50=[]; me=[]
    for lo,hi in B:
        m=L&(al>=lo)&(al<hi); m50.append(round(float(np.median(P[m]))) if m.any() else -1); me.append(round(float(np.average(P[m],weights=A[m]))) if m.any() else -1)
    n=L&(P<15)&(F("uplift")<10)&(F("glacier")==0)&(F("lake_mask")==0); t=A[n].sum()
    print(w,"median P",m50,"mean",me,"| P<15 by band %",[round(100*A[n&(al>=lo)&(al<hi)].sum()/t) for lo,hi in B],"of land",round(100*t/la,2),"P<15&T>5:",round(100*A[n&(T>5)].sum()/la,2),"T>10:",round(100*A[n&(T>10)].sum()/la,2),"cont dry15-35 P<250 %land",round(100*A[L&(P<250)&(al>15)&(al<35)].sum()/la,1),flush=True)
    OUT[w]={"median_mm":m50,"mean_mm":me,"under_15_mm_pct_by_band":[100*A[n&(al>=lo)&(al<hi)].sum()/t for lo,hi in B],"under_15_mm_pct_land":100*t/la}
print("bands",B); save("rain_by_latitude.json",OUT)
