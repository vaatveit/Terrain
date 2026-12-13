"""Throwaway: the plan's deposit rules before the gap additions. See common.py."""
import dataclasses, json
from common import ARGS, A, N, SIX, al, dist, flood, g, save, world
import numpy as np
from terrain import flow, hydrology, minerals, plates

ck = float(g.arc_dist[g.neighbours>=0].mean()); R=g.radius_km
KS = ("land_mask","is_continental","boundary_stress","boundary_speed","boundary_slip","boundary_dist_km","nearest_boundary","uplift","precipitation_mm","temperature_c","flow_receiver","slope","river_width_m")
ramp = minerals._ramp
for w in ARGS.worlds or SIX:
    d=world(w); F=lambda k:d["field_"+k]; f={k:F(k) for k in KS}
    L=f["land_mask"].astype(bool); la=A[L].sum(); c=f["is_continental"]>0; pr=json.loads(str(d["_params_json"]))["plates"]
    names={x.name for x in dataclasses.fields(plates.PlateParams)}; pp=plates.PlateParams(**{k:v for k,v in pr.items() if k in names})
    cr=minerals.invent_cratons(g,int(d["_seed"]),c)
    s=minerals.deposit_scores(radius_km=R,cell_km=ck,craton_margin_km=cr["craton_margin_km"],iron_formation=cr["iron_formation"],plate_params=pp,**f)
    nb=f["nearest_boundary"]; ok=(nb>=0)&L&c; src=np.maximum(nb,0); sp=f["boundary_speed"][src].astype(float); sl=f["boundary_slip"][src].astype(float); st=f["boundary_stress"][src]
    ss=np.where(sp>0,np.clip(sl/np.where(sp>0,sp,1),0,1)**2,0); rate=np.where(ok,np.clip(sp*np.sqrt(1-ss)/40,0,1),0)
    clo=np.where(st>0,rate,0); opn=np.where(st<0,rate,0); D=f["boundary_dist_km"].astype(float)
    e=np.clip(f["uplift"]/100.,0,1); sh_,mid,deep=(1-e)**2,2*e*(1-e),e**2
    P,T,z=f["precipitation_mm"],f["temperature_c"],F("elevation")
    inl=dist(~c,12.0)[src].astype(float); inl=np.minimum(inl,12.0); coll=ramp(inl,(1.0,4.0))       # how continental the boundary is
    backarc=clo*np.exp(-((D-pp.arc_offset_km-3.06)/pp.arc_width_km)**2)
    q=1-np.abs(2*e-.5).clip(0,1)
    tin=(backarc*(0.5+0.5*ss)*(0.35+0.65*coll))*(mid+0.5*sh_)
    rift=opn*np.exp(-(D/pp.rift_shoulder_km)**2); wide=opn*np.exp(-(D/(2*pp.rift_shoulder_km))**2)
    nm=np.exp(-(cr["craton_margin_km"]/(2*.0157*R))**2); dry=ramp(P,(750,250))
    pas=np.exp(-(dist(L&(F('margin_class')==1),8.)/2.04)**2)*sh_*(L&c); k=(0.15+.85*nm)*(0.5+.5*dry); rl=wide*k; ml=.35*pas*k; sedex=np.maximum(rl,ml)
    vein=np.exp(-((D-1.5*pp.arc_offset_km)/pp.arc_width_km)**2)*clo*(sh_+mid)*0.7
    Q=F("discharge_km3_per_yr"); big=L&(Q>np.percentile(Q[L],99.5)); clear=ramp(dist(big,4.),(0.3,1.5)); warm=ramp(T,(5,18))
    base=sh_*clear*(1-np.clip(clo*np.exp(-D/2),0,1)); lo,hi=0.,120.
    for _ in range(9):
        h=(lo+hi)/2; sea=flood(z,L,h)&L&c; frac=float((A*base*sea).sum()/la)
        lo,hi=(h,hi) if frac<.152 else (lo,h)
    plat=base*sea; print(w,"limestone level m",round(h,1),"score/land",round(frac,3),"flooded %",round(100*A[sea].sum()/la,1))
    fore=clo*np.exp(-((D-(pp.orogen_decay_km))/2.)**2); mvt=plat*np.minimum(1,2*fore)
    flint=plat*np.clip((h-z)/max(h,1.)*2-.5,0,1)
    pet=hydrology.potential_evapotranspiration(T,hydrology.HydrologyParams()); pm=F("precipitation_monthly_mm"); mo=(pm>pet[None]/12).sum(0)
    wet=ramp(mo,(6,10)); flat=ramp(f["slope"],(.02,.005)); basin=np.maximum.reduce([fore,wide,0.6*(sea*sh_)]); ice=F("biome")==np.bincount(F("biome")[L&(T<-15)]).argmax()
    coal=L*wet*flat*basin*(T>-5)
    hot=np.maximum(np.exp(-((D-pp.arc_offset_km)/pp.arc_width_km)**2)*clo*(.3+.7*ss),.5*wide)*sh_**2; tr=F("boundary_type")[src]==3
    fault=np.where(ok,np.exp(-D/pp.transform_decay_km)*np.clip(sp/40,0,1)*ss,0)*sh_; slab=clo*np.exp(-(D/(.5*pp.arc_offset_km))**2)*(1-coll)*sh_; fault_old=fault; fault=slab+.1*fault; merc=.5*hot+.5*fault
    nit=L*ramp(P,(15,3))*sh_*(F('biome')!=1)*(F('biome')!=14); nitw=nit*ramp(T,(0,10)); salt=L*0.
    n=N; rec=np.ascontiguousarray(f["flow_receiver"],np.int32); o=np.empty(n,np.int32); flow.build_order(rec,np.empty(n,np.int32),np.empty(n+1,np.int64),np.empty(n,np.int32),o)
    load=np.stack([np.ones(n),f["slope"].astype(float),tin],1); minerals._carry_downstream(o,rec,np.exp(-ck/(.0157*R*.3)),load)
    ab=load[:,1]/load[:,0]; trap=np.where(ab>0,np.clip(1-f["slope"]/np.where(ab>0,ab,1),0,1),0)*(f["river_width_m"]>0); ptin=trap*load[:,2]/load[:,0]
    bog=L*wet*flat*ramp(T,(-2,3))*ramp(T,(24,18))*(F('biome')!=14)
    S={"bog_iron":bog,"tin_granite":tin,"placer_tin":ptin,"lead_clastic":sedex,"lead_vein":vein,"lead_carbonate":mvt,"platform":plat,"flint":flint,"coal":coal,"mercury":merc,"merc_hot":hot,"merc_fault":fault,"nitrate":nit,"nitrate_warm":nitw,"nit_lt3":L*(P<3)*(F("biome")!=1)*(F("biome")!=14)*1.,"saltpetre":salt,"rift_cu":s["sediment_copper"],"orogenic_gold":s["orogenic_gold"],"coal_shore":L*wet*flat*.6*(sea*sh_)*(T>-5),"merc_slip":fault_old,"merc_slab":slab,"lead_rift":rl,"lead_margin":ml,**s}
    globals().setdefault("RES",{})[w]={k:float((A*v*L).sum()/la) for k,v in S.items()}
    PK=globals().setdefault('PK',{}); PK[w]={k:float(v[L].max()) for k,v in S.items()}
    COV=globals().setdefault('COV',{}); COV[w]={k:[round(float(100*A[L&(v>t)].sum()/la),2) for t in(.05,.1)] for k,v in S.items()}
    0 and print(w,{k:[round(100*A[L&(v>.1)].sum()/la,2),round(1000*float((A*v*L).sum()/la),2),round(float(v[L].max()),2)] for k,v in S.items()},flush=True)
    cc=lambda a,b:round(float((A*a*b)[L].sum()/np.sqrt((A*a*a)[L].sum()*(A*b*b)[L].sum())),2)
    print("   overlap tin~gold",cc(tin,s["orogenic_gold"]),"tin~porphyry",cc(tin,s["porphyry"]),"lead_clastic~rift_cu",cc(sedex,s["sediment_copper"]),"merc~epi_ls",cc(merc,s["epithermal_ls"]),"hot~epi",cc(hot,s["epithermal_ls"]),"sc~epi",cc(fault,s["epithermal_ls"]),flush=True)

save("deposit_rules.json",RES)

ws=list(RES)
def span(f): v=[f(w) for w in ws]; return f"{min(v):.2f}-{max(v):.2f}"
for k in("tin_granite","placer_tin","lead_margin","lead_rift","lead_carbonate","lead_vein","merc_hot","merc_fault","platform","flint","coal","nitrate","nitrate_warm","nit_lt3"):
    print(k,"cov>.1",span(lambda w:COV[w][k][1]),"cov>.05",span(lambda w:COV[w][k][0]))
print("coal outside flooded margin",span(lambda w:1-RES[w]["coal_shore"]/RES[w]["coal"]),"forearc share of silica-carb",span(lambda w:RES[w]["merc_slab"]/RES[w]["merc_fault"]))
print("bog_iron cov>.1",span(lambda w:COV[w]["bog_iron"][1]))
T={"silver":dict(epithermal_ls=48,epithermal_hs=4,tin_granite=10,vein_lead=21,margin=5,rift=5,carb=2,sediment_copper=5),
"lead":dict(vein_lead=40,carb=25,margin=20,rift=15),
"gold":dict(placer_gold=50,orogenic_gold=30,epithermal_ls=12,epithermal_hs=8),
"copper":dict(supergene_copper=40,sediment_copper=35,porphyry=15,iocg=10),
"iron":dict(bog_iron=40,enriched_iron=35,kiruna_iron=10,bif_iron=10,channel_iron=5)}
N2=dict(vein_lead="lead_vein",margin="lead_margin",rift="lead_rift",carb="lead_carbonate")
for x in T: T[x]={N2.get(k,k):v for k,v in T[x].items()}
for res,t in T.items():
    W={k:v/np.mean([RES[w][k] for w in ws]) for k,v in t.items()}
    for _ in range(60):
        sh=[{k:W[k]*RES[w][k] for k in t} for w in ws]; sh=[{k:100*x[k]/sum(x.values()) for k in t} for x in sh]
        for k in t: W[k]*=t[k]/np.mean([x[k] for x in sh])
    print(res,{k:f"{t[k]}: {min(x[k] for x in sh):.0f}-{max(x[k] for x in sh):.0f}" for k in t},"max dev",round(max(abs(x[k]-t[k]) for x in sh for k in t),1))

    tot=sum(W.values()); print("   peak byte",{k:round(255*W[k]/tot*min(PK[w][k] for w in ws)) for k in t})
