import sys, json, re
w = sys.argv[1]
s = open(f"seam_{w}_g.log").read()
print("seam flags:", [l.split()[0] for l in s.splitlines() if "<<<" in l] or "none")
for l in s.splitlines():
    if l.startswith("precipitation_mm "): print("  rain", l[:110])
r = open(f"wedge_{w}_g.log").read().splitlines()
print("wedge flags (not raw plate inputs):", [l.split()[0] + " " + l.split()[1] + " " + l.split()[-2] for l in r if "<" in l and not l.startswith("==") and l.split()[0] not in ("subduction", "overriding_plate", "plate_advance")] or "none")
print("minerals:", " ".join(l.split()[0].replace("resource_", "") + l.split()[-2] for l in r if l.startswith("resource_")))
print(open(f"wedge3_{w}.log").read())
a = json.load(open(f"earth_{w}_f.json")); b = json.load(open(f"earth_{w}_g.json"))
for k in ("peak_m", "mean_land_m", "sd_land_m", "total_flow_km3_yr", "largest_river_km3_yr", "river_cell_share", "koppen_b_share", "big_river_floor_share", "floor_vs_tiles", "river_keeps_direction", "river_straight_10", "polar_share", "mineral_copper", "mineral_iron", "mineral_gold", "mineral_silver", "mineral_tin", "mineral_lead", "mineral_mercury", "mineral_flint", "mineral_coal"):
    print(f"  {k:24s} {a[k]:10.4g} -> {b[k]:10.4g}")
