"""Seeded draw of 40 one-degree tiles. Land, coasts and rivers come from HydroRIVERS. Downloads nothing.

The record of how scripts/realland_tiles.json was drawn for Task 10b (the Copernicus urls and
sizes in it were added when the tiles were fetched). Run:
    python scripts/draw_tiles.py <folder of extracted HydroRIVERS> <out.json>
30 land tiles are drawn by river catchment area within each side of a continent (west / east
by belt and coast, then interior), 10 river tiles by the length of reaches over 1,000 m3/s;
fit and check alternate. Old Task 10 tiles and anything within 3 degrees of a pick are skipped.
"""
import json, sys, struct
import numpy as np
SEED = 20261216
root, out = sys.argv[1], sys.argv[2]
def dbf(path):
    b = open(path, "rb").read(32); n, hl, rl = struct.unpack("<IHH", b[4:12])
    h = open(path, "rb").read(hl); names=["_d"]; fm=["S1"]
    for i in range(32, hl-1, 32):
        if h[i] == 13: break
        names.append(h[i:i+11].split(b"\0")[0].decode()); fm.append(f"S{h[i+16]}")
    dt = np.dtype(list(zip(names, fm))); assert dt.itemsize == rl
    return np.memmap(path, dt, "r", hl, (n,))
cols = {k: [] for k in "lon lat catch q len coast main reg".split()}
for ri, r in enumerate(("na","eu","as","af","sa","au")):
    p = f"{root}/HydroRIVERS_v10_{r}_shp/HydroRIVERS_v10_{r}"
    d = dbf(p+".dbf"); n = len(d)
    sx = np.fromfile(p+".shx", ">i4", offset=100).reshape(-1, 2)[:, 0].astype(np.int64)*2
    raw = np.memmap(p+".shp", np.uint8, "r")
    bb = np.empty((n, 4))
    for s in range(0, n, 200000):
        o = sx[s:s+200000]
        bb[s:s+200000] = raw[o[:, None]+12+np.arange(32)].copy().view("<f8")
    f = lambda c: np.array(d[c]).astype(float)
    cols["lon"].append((bb[:,0]+bb[:,2])/2); cols["lat"].append((bb[:,1]+bb[:,3])/2)
    cols["catch"].append(f("CATCH_SKM")); cols["q"].append(f("DIS_AV_CMS")); cols["len"].append(f("LENGTH_KM"))
    cols["coast"].append((f("NEXT_DOWN")==0)&(f("ENDORHEIC")==0)); cols["main"].append(f("MAIN_RIV")); cols["reg"].append(np.full(n, ri))
c = {k: np.concatenate(v) for k, v in cols.items()}
i = np.floor(c["lat"]).astype(int)+90; j = np.floor(c["lon"]).astype(int)+180
ok = (j>=0)&(j<360); key = i*360+j
def tot(w): return np.bincount(key[ok], weights=w[ok], minlength=180*360).reshape(180,360)
area = tot(c["catch"]); coast = tot(c["coast"].astype(float))>0
lat0 = np.arange(180)-90; full = (111.2**2)*np.cos(np.radians(lat0+.5))
frac = area/full[:,None]
reg = np.full((180,360),-1); reg.flat[key[ok]] = c["reg"][ok]
land = frac > .05
mask = land.copy(); mask[49+90:, 58+180:140+180] = True        # Siberia is not in our files, but it is land
# Seas and missing land inside one continent, filled so a row of tiles runs from its true west coast to its true east coast.
for s0,s1,w0,w1 in ((50,60,-128,-95),(51,60,-95,-77),(30,46,-5,36),(30,46,122,142),(46,55,135,143)): # Arctic Canada, Hudson Bay, Mediterranean, Japan, Sakhalin
    mask[s0+90:s1+90, w0+180:w1+180] = True
side = np.full((180,360), "", object)
for a in range(34, 150):
    w = np.flatnonzero(mask[a])
    if not len(w): continue
    for run in np.split(w, np.flatnonzero(np.diff(w) > 4)+1):    # sea gaps of up to 3 degrees do not split a continent
        km = 111.2*np.cos(np.radians(lat0[a]+.5)); wide = (run[-1]-run[0]+1)*km
        if wide < 600: side[a,run] = "island"; continue
        lim = min(wide/3, 1200)
        for b in run:
            side[a,b] = "west" if (b-run[0]+.5)*km < lim else "east" if (run[-1]-b+.5)*km <= lim else "interior"
good = land & (frac > .3); good[:34] = False; good[150:] = False
old = ["N40W098","N49E009","N46E007","N27E086","N24E010","S04W061","N31W092","N37W119","N51E039","S33W070","N24E089","S24E133"]
def nm(a,b):
    la,lo=a-90,b-180; return f"{'N' if la>=0 else 'S'}{abs(la):02d}{'E' if lo>=0 else 'W'}{abs(lo):03d}"
def ij(s): return ((1 if s[0]=="N" else -1)*int(s[1:3])+90, (1 if s[3]=="E" else -1)*int(s[4:])+180)
taken = [ij(s) for s in old]; rng = np.random.default_rng(SEED); rows = []
def far(a,b): return all(max(abs(a-x), abs(b-y)) >= 3 for x,y in taken)
LA = np.broadcast_to(lat0[:,None], (180,360)); trades = (LA>=-30)&(LA<30)
def add(a,b,group,use,extra=""):
    taken.append((a,b)); wind = "weather" if (side[a,b]=="east")==bool(trades[a,b]) else "lee"
    rows.append(dict(tile=nm(a,b), group=group, use=use, side=side[a,b], coastal=bool(coast[a,b]), belt="trades" if trades[a,b] else "westerlies",
      wind=wind if side[a,b] in ("west","east") else "-", land=round(float(min(frac[a,b],1)),2), region=("na","eu","as","af","sa","au")[int(reg[a,b])], note=extra))
def draw(m, uses, group):
    for u in uses:
        while True:
            x = rng.choice(180*360, p=(area*m).ravel()/(area*m).sum()); a,b = divmod(int(x),360)
            if far(a,b): break
        add(a,b,group,u)
flip = 0
for s in ("west","east"):
    for t in (trades, ~trades):
        m = good&(side==s)&t
        draw(m&coast, ("fit","check"), "land")
        draw(m&~coast, (("fit","check","fit"),("check","fit","check"))[flip%2], "land"); flip += 1
    flip += 1
draw(good&(side=="interior"), ("fit","check")*5, "land")
big = ok&(c["q"]>1000); big &= good.flat[np.where(ok,key,0)]; idx = np.flatnonzero(big); seen=set(); k=0
while k < 10:
    x = rng.choice(idx, p=c["len"][idx]/c["len"][idx].sum()); a,b = divmod(int(key[x]),360)
    if c["main"][x] in seen or not far(a,b): continue
    seen.add(c["main"][x]); add(a,b,"river",("fit","check")[k%2],f"{c['q'][x]:,.0f} m3/s"); k+=1
open(out, "w", newline="\n").write(f'{{\n "seed": {SEED},\n "rows": [\n' + ",\n".join("  " + json.dumps(r) for r in rows) + "\n ]\n}\n")
for r in rows: print(*r.values(), sep=" | ")
print("land area by side:", {s: round(float((area*good*(side==s)).sum()/(area*good).sum()),2) for s in ("west","interior","east","island")})
print("old:", [(s, side[ij(s)], bool(coast[ij(s)])) for s in old])
