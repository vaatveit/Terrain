"""Throwaway: can saved fields support the plan's gap additions? See common.py."""
import dataclasses, json, sys
from common import ARGS, A, HERE, N, NINE, al, dist, flood, g, ii, jj, label, nb, save, world
import numpy as np
from terrain import flow, hydrology, minerals, noise, plates
from terrain.stage1 import area_quantile

KS=("uplift","precipitation_mm","temperature_c","flow_receiver","slope","river_width_m")
R=g.radius_km; ck=float(g.arc_dist[nb>=0].mean()); ramp=minerals._ramp; OUT={}
def side(pid,val,passes,isb):
    "mean over other-plate neighbours of val, smoothed along the boundary"
    s=np.zeros(N); c=np.zeros(N)
    k=pid[ii]!=pid[jj]; np.add.at(s,ii[k],val[jj[k]]); np.add.at(c,ii[k],1)
    v=np.where(c>0,s/np.maximum(c,1),0).astype(np.float32)
    return plates.smooth_along_boundary(isb,v,np.ascontiguousarray(nb),passes,np.empty_like(v))
def rot(x,ax,ang):
    c,s=np.cos(ang)[:,None],np.sin(ang)[:,None]; return x*c+np.cross(ax,x)*s+ax*(ax*x).sum(1)[:,None]*(1-c)
def slat(x): return np.degrees(np.arcsin(np.clip(x[:,2],-1,1)))
for w in ARGS.worlds or NINE:
    d=world(w); F=lambda k:d["field_"+k]; L=F("land_mask")>0; la=A[L].sum(); c=F("is_continental")>0
    sh=lambda m:round(100*float(A[m&L].sum()/la),1); f={k:F(k) for k in KS}; z=F("elevation"); seed=int(d["_seed"]); r=OUT[w]={}
    pr=json.loads(str(d["_params_json"]))["plates"]; nm={x.name for x in dataclasses.fields(plates.PlateParams)}; pp=plates.PlateParams(**{k:v for k,v in pr.items() if k in nm})
    pid=F("plate_id"); ax,rate=plates.assign_motion(int(pid.max())+1,pp,seed,R); vel=plates.plate_velocity(g.xyz,ax,rate,pid,R)
    bs=plates.boundary_speed(nb,np.ascontiguousarray(pid),np.ascontiguousarray(vel)); r["motion rebuilt, max err mm/yr"]=round(float(np.abs(bs-F("boundary_speed")).max()),4)
    # 1 rewind
    P0={}
    for t in (100,300):
        P0[t]=np.abs(slat(rot(g.xyz,ax[pid],-rate[pid]*R/6371*t)))
        r[f"past |lat| {t} Myr: land share 0-15/15-35/35-60/60-90"]=[sh((P0[t]>=x)&(P0[t]<y)) for x,y in((0,15),(15,35),(35,60),(60,91))]
    r["today same bands"]=[sh((al>=x)&(al<y)) for x,y in((0,15),(15,35),(35,60),(60,91))]
    # 2 collision v arc
    isb=np.ascontiguousarray(F("boundary_type")>0); st=F("boundary_stress"); sp=F("boundary_speed"); src=F("nearest_boundary"); ok=(src>=0)&c&L; s=np.maximum(src,0); D=F("boundary_dist_km").astype(float)
    cc=np.clip(side(pid,c.astype(float),8,isb),0,1); clb=(F("boundary_type")==1)&c
    r["closing boundary on continental crust: other side <.25/.25-.75/>.75 continental %"]=[round(100*A[clb&(cc>=x)&(cc<y)].sum()/A[clb].sum()) for x,y in((-1,.25),(.25,.75),(.75,2))]
    inl=np.minimum(dist(~c,12.),12.); r["corr with old ocean-distance proxy"]=round(float(np.corrcoef(cc[clb],ramp(inl[clb],(1.,4.)))[0,1]),2)
    ss=np.where(sp>0,np.clip(F("boundary_slip")/np.where(sp>0,sp,1),0,1)**2,0)
    rt=np.clip(sp*np.sqrt(1-ss)/40,0,1); clo=np.where(ok&(st[s]>0),rt[s],0); col=cc[s]; opn=np.where(ok&(st[s]<0),rt[s],0)
    arc=clo*np.exp(-((D-pp.arc_offset_km)/pp.arc_width_km)**2); r["arc score mass beside ocean %"]=round(100*float((A*arc*(1-col)).sum()/(A*arc).sum()))
    # 3 upper-plate motion
    k=pid[ii]!=pid[jj]; nrm=np.zeros((N,3)); dv=g.xyz[jj[k]]-g.xyz[ii[k]]
    for q in range(3):
        v=np.zeros(N); np.add.at(v,ii[k],dv[:,q]); v=v.astype(np.float32); nrm[:,q]=plates.smooth_along_boundary(isb,v,np.ascontiguousarray(nb),8,np.empty_like(v))
    nrm/=np.maximum(np.linalg.norm(nrm,axis=1),1e-12)[:,None]; adv=(vel*nrm).sum(1)
    oc=clb&(cc<.5); r["ocean-continent closing: upper plate retreats >5 / within 5 / advances >5 mm/yr %"]=[round(100*A[oc&m].sum()/max(A[oc].sum(),1e-9)) for m in(adv<-5,np.abs(adv)<=5,adv>5)]
    stretch=np.clip(-adv/40,0,1)*(1-cc); r["corr stretch,slip share on o-c"]=round(float(np.corrcoef(stretch[oc],ss[oc])[0,1]),2)
    e=np.clip(f["uplift"]/100.,0,1); sw,mid,deep=(1-e)**2,2*e*(1-e),e*e
    o2=1-(1-ss)*(1-stretch); M=lambda x:float((A*x*L).sum()/la*1000)
    r["LS mass now/with stretch/with stretch & arc only beside ocean"]=[round(M(arc*sw*q),1) for q in(ss[s],o2[s],o2[s]*(1-.8*col))]; r["porphyry now/ocean only .8"]=[round(M(arc*(1-ss[s])*mid*q),1) for q in(1,1-.8*col)]
    r["back-arc stretched band cov>.1 %"]=sh(clo*np.exp(-((D-pp.arc_offset_km-3.06)/pp.arc_width_km)**2)*stretch[s]>.1)
    # 4 old belts
    op=plates.build_plates(g,dataclasses.replace(pp),noise.sub_seed("old_plates",seed)%(2**31)); on=op.nearest_boundary; os_=np.maximum(on,0); OD=op.boundary_dist_km.astype(float)
    osl=np.where(op.boundary_speed>0,np.clip(op.boundary_slip/np.where(op.boundary_speed>0,op.boundary_speed,1),0,1)**2,0); ort=np.clip(op.boundary_speed*np.sqrt(1-osl)/40,0,1)
    ocl=np.where((on>=0)&c,np.where(op.boundary_stress[os_]>0,ort[os_],0),0); oax=ocl*np.exp(-OD/pp.orogen_decay_km); nax=clo*np.exp(-D/pp.orogen_decay_km)
    quiet=f["uplift"]<=10; r["continental land in present belt>.3 / old belt>.3 / old & not present / neither %"]=[sh(nax>.3),sh(oax>.3),sh((oax>.3)&(nax<=.3)),sh((oax<=.3)&(nax<=.3))]
    # cratons from old plates
    cr=c&(OD>area_quantile(OD[c],A[c],.70)); lab=label(cr); sz=np.sort(np.bincount(lab[cr],A[cr]))[::-1]; r["cratons: pieces>50km2, largest share, old-belt overlap %"]=[int((sz>50).sum()),round(float(sz[0]/sz.sum()),2),round(100*A[cr&(oax>.3)].sum()/A[cr].sum(),1)]
    nc=minerals.invent_cratons(g,seed,c)["craton"]; lb=label(nc); sn=np.sort(np.bincount(lb[nc],A[nc]))[::-1]; r["noise cratons: same"]=[int((sn>50).sum()),round(float(sn[0]/sn.sum()),2),round(100*A[nc&(oax>.3)].sum()/A[nc].sum(),1)]
    # 5 sediment fill
    n=N; rec=np.ascontiguousarray(f["flow_receiver"],np.int32); o=np.empty(n,np.int32); flow.build_order(rec,np.empty(n,np.int32),np.empty(n+1,np.int64),np.empty(n,np.int32),o)
    ld=np.stack([np.ones(n),np.clip(f["uplift"],0,None).astype(float)*L],1); minerals._carry_downstream(o,rec,np.exp(-ck/(.0157*R*3)),ld); conc=ld[:,1]/ld[:,0]
    Q=F("discharge_km3_per_yr"); riv=L&(Q>np.percentile(Q[L],97)); rd=np.empty(N,np.float32); rs=np.empty(N,np.int32); plates.boundary_distance(riv,g.xyz,R,rd,rs,np.float32(3.))
    fl=ramp(f["slope"],(.02,.005)); fill=L*fl*np.exp(-(np.minimum(rd,9.)/.8)**2)*np.clip(conc[np.maximum(rs,0)]/10,0,1)*(rs>=0)*(f["uplift"]<10)
    r["sediment fill cov>.1/>.5 %"]=[sh(fill>.1),sh(fill>.5)]
    fore=lambda C,X:C*np.exp(-((X-pp.orogen_decay_km)/2.)**2); rift=opn*np.exp(-(D/(2*pp.rift_shoulder_km))**2)
    r["of fill>.5: in present foreland or rift band %"]=round(100*A[L&(fill>.5)&(np.maximum(fore(clo,D),rift)>.3)].sum()/max(A[L&(fill>.5)].sum(),1e-9))
    inb=c&isb&(st>0); dq=dist(~c,40.)[:].astype(float); dq=np.minimum(dq,40.); r["closing boundary: km to ocean crust p10/25/50/75/90"]=[round(float(x),1) for x in np.percentile(dq[inb],[10,25,50,75,90])]
    coll=ramp(dq,(2.,6.)); r["closing boundary length counted ocean-side (coll<.5) %"]=round(100*A[inb&(coll<.5)].sum()/A[inb].sum())
    stretch=np.clip(-adv/40,0,1)*(1-coll); o2=1-(1-ss)*(1-stretch); ar2=arc*(1-.8*coll[s])
    hs=ar2*(1-o2[s])*sw; ls=ar2*o2[s]*sw+clo*np.exp(-((D-pp.arc_offset_km-3.06)/pp.arc_width_km)**2)*stretch[s]*sw*.5; por=ar2*(1-ss[s])*mid
    r["boundary cells stretched>.2 %"]=round(100*A[inb&(stretch>.2)].sum()/A[inb].sum())
    r["porphyry mass kept / LS mass kept %"]=[round(100*M(por)/M(arc*(1-ss[s])*mid)),round(100*M(ls)/M(arc*ss[s]*sw))]
    pet=hydrology.potential_evapotranspiration(f["temperature_c"],hydrology.HydrologyParams()); pm=F("precipitation_monthly_mm"); wet=ramp((pm>pet[None]/12).sum(0),(6,10))
    cb=lambda t:np.maximum(ramp(P0[t],(15,8)),ramp(P0[t],(40,48))*ramp(P0[t],(75,65))); low=L*(f["uplift"]<10)
    ice=F("biome")==1; warm=ramp(P0[100],(50,35))
    Q99=L&(Q>np.percentile(Q[L],99.5)); clear=ramp(np.minimum(dist(Q99,4.),9.),(.3,1.5)); base=sw*clear*(1-np.clip(clo*np.exp(-D/2),0,1))
    for nmx,wt in(("plain",1.),("warm past",.15+.85*warm)):
        lo,hi=0.,160.
        for _ in range(9):
            h=(lo+hi)/2; sea=flood(z,L,h)&L&c; lo,hi=(h,hi) if float((A*base*sea*wt).sum()/la)<.152 else (lo,h)
        pl=base*sea*wt; r["limestone level m, flooded %, "+nmx]=[round(h,1),sh(sea)]
    fo=fore(ocl,OD)*low*(nax<.3); fn=fore(clo,D)
    coal_now=low*fl*np.maximum.reduce([fn,rift,.6*sea*sw])*wet*(f["temperature_c"]>-5)
    coal_new=low*np.maximum(fo*cb(300),fl*np.maximum.reduce([fn,rift,.6*sea*sw,.5*fill])*cb(100))
    r["coal cov>.1/>.3: now"]=[sh(coal_now>.1),sh(coal_now>.3)]; r["coal cov>.1/>.3: rewound"]=[sh(coal_new>.1),sh(coal_new>.3)]
    r["rewound coal: on ground too dry today / in old forelands / on polar cold ground T<-5 %"]=[round(100*M(coal_new*x)/M(coal_new)) for x in(wet==0,(fo*cb(300))>=coal_new-1e-9,f["temperature_c"]<-5)]
    ev=ramp(P0[100],(8,15))*ramp(P0[100],(42,32)); r["evaporite term>.5: today's dryness / past latitude"]=[sh(ramp(f["precipitation_mm"],(750,250))>.5),sh(ev>.5)]
    S={}; em=.35; bk=lambda C,X:C*np.exp(-((X-pp.arc_offset_km-3.06)/pp.arc_width_km)**2)
    S["tin_now"]=bk(clo,D)*(.5+.5*ss[s])*(mid+.5*sw); S["tin_old"]=bk(ocl,OD)*(nax<.3)*em*L; S["vein_old"]=ocl*np.exp(-((OD-1.5*pp.arc_offset_km)/pp.arc_width_km)**2)*(nax<.3)*em*L; S["gold_old"]=oax*(nax<.3)*L*2*np.sqrt(osl[os_]*(1-osl[os_]))*em
    S["sut_now"]=clo*np.exp(-(D/.5)**2)*coll[s]*(1-deep)*L; S["sut_old"]=ocl*np.exp(-(OD/.5)**2)*(nax<.3)*L
    r["cov>.1 %"]={k:sh(v>.1) for k,v in S.items()}; r["mass"]={k:round(M(v),2) for k,v in S.items()}; r["sut mass all"]=M(np.maximum(S["sut_now"],S["sut_old"])); r["peak sut"]=round(float(np.maximum(S["sut_now"],S["sut_old"])[L].max()),2)
    q_=lambda x,m,share:area_quantile(x[m],A[m],max(0.,1-share*la/A[m].sum()))
    lake=F("lake_mask")>0; noice=L&~ice&~lake; li=A[noice].sum()/la; left=noice&~(pl>.5); tot={}; th={}
    for q,(x,share) in dict(seafloor=(np.maximum(S["sut_now"],S["sut_old"]),.01),alluvium=(fill,.155),volcanic=(ar2*(1-deep),.067),granite=(e*(clo>0)+.3*oax*(nax<.3),.074),basement=(np.where(cr,OD,0)/OD.max()*sw,.115),metamorphic=(np.maximum(oax,nax)*left,.041)).items():
        x=x.astype(float); t=q_(x,left,share*li); m=left&(x>t); tot[q]=round(100*A[m].sum()/A[noice].sum(),1); th[q]=round(float(t/max(x[L].max(),1e-9)),2); left&=~m
    r["rock: solved share of ice-free %"]=tot; r["rock: cut as fraction of peak"]=th; r["rock: limestone / other sediment %"]=[round(100*A[noice&(pl>.5)].sum()/A[noice].sum(),1),round(100*A[left].sum()/A[noice].sum(),1)]
    cmd=dist((lambda b:b)(np.bincount(ii[cr[ii]!=cr[jj]],minlength=N)>0),12*.0157*R); near=np.exp(-(cmd/(2*.0157*R))**2); sa=ramp(f["precipitation_mm"],(0,120))*ramp(f["precipitation_mm"],(1000,500))
    r0=opn*np.exp(-(D/pp.rift_shoulder_km)**2); T_=dict(porphyry=por,supergene=por*sa,iocg=ar2*ss[s]*mid,sediment=r0*(.15+.85*near)*(.25+.75*ev),sediment_today=r0*(.15+.85*near)*(.25+.75*ramp(f["precipitation_mm"],(750,250))),seafloor=np.maximum(S["sut_now"],S["sut_old"]),hs=hs,ls=ls,tin_present=S["tin_now"],tin=np.maximum(S["tin_now"],S["tin_old"]),vein_present=.7*clo*np.exp(-((D-1.5*pp.arc_offset_km)/pp.arc_width_km)**2)*(sw+mid),coal_now=coal_now,coal_new=coal_new,porphyry_old=arc*(1-ss[s])*mid)
    T_["vein"]=np.maximum(T_["vein_present"],S["vein_old"]); r["T"]={k:M(v*L) for k,v in T_.items()}
    r["nitrate %land P<15 ok: all / 15-45 deg"]=[sh((ramp(f["precipitation_mm"],(15,3))>.1)&(f["uplift"]<10)&~ice&~lake),sh((ramp(f["precipitation_mm"],(15,3))>.1)&(f["uplift"]<10)&~ice&~lake&(al<45))]
    print(w); [print("  ",k,v) for k,v in r.items() if k!="T"]; sys.stdout.flush()
save("gap_additions.json",OUT)

ws=list(OUT); X={w:OUT[w]["T"] for w in ws}
print("spread of mass across worlds (sd/mean):",{k:round(float(np.std([X[w][k] for w in ws])/np.mean([X[w][k] for w in ws])),2) for k in X[ws[0]]})
P5=json.loads((HERE/"deposit_rules.json").read_text(encoding="utf8"))
def fit(nm,t,R_):
    W={k:v/np.mean([R_[w][k] for w in R_]) for k,v in t.items()}
    for _ in range(80):
        sh=[{k:W[k]*R_[w][k] for k in t} for w in R_]; sh=[{k:100*x[k]/sum(x.values()) for k in t} for x in sh]
        for k in t: W[k]*=t[k]/np.mean([x[k] for x in sh])
    print(nm,{k:f"{t[k]}: {min(x[k] for x in sh):.0f}-{max(x[k] for x in sh):.0f}" for k in t},"max dev",round(max(abs(x[k]-t[k]) for x in sh for k in t),1))
fit("copper new",dict(supergene=35,sediment=30,porphyry=10,iocg=10,seafloor=15),X)
fit("copper, no sea-floor, today dry",dict(supergene=40,sediment_today=35,porphyry=15,iocg=10),X)
Y={w:{**P5[w],**X[w]} for w in ws if w in P5}
if Y: fit("silver new",dict(ls=46,hs=4,tin=10,vein=20,lead_margin=5,lead_rift=5,lead_carbonate=2,sediment=4,seafloor=4),Y)
