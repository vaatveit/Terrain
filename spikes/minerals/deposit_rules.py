"""Throwaway: every rule in mineral-plan.md, on the fields the model now exports. See common.py."""
import dataclasses, json  # what the generator has built comes from terrain/minerals.py
from common import ARGS, A, N, WORLDS, dist, flood, g, label, save, world
import numpy as np
from terrain import fossil, hydrology, lithology as li, minerals, plates

R = g.radius_km
KS = ("land_mask", "is_continental", "boundary_stress", "boundary_speed", "boundary_slip", "boundary_dist_km",
      "nearest_boundary", "uplift", "precipitation_mm", "temperature_c", "flow_receiver", "slope", "river_width_m")
ramp = minerals._ramp


def salt_belt(lat):         # where salts formed: Ziegler et al. 2003
    return ramp(lat, (8, 15)) * ramp(lat, (42, 32))


def coal_belt(lat):         # wet belts: Bao et al. 2023, as latitudes by judgement
    return np.maximum(ramp(lat, (15, 8)), ramp(lat, (40, 48)) * ramp(lat, (75, 65)))


RES, COV, PEAK, FACTS = {}, {}, {}, {}
for w in ARGS.worlds or WORLDS:
    d = world(w); F = lambda k: d["field_" + k]
    f = {k: F(k) for k in KS}; seed = int(d["_seed"])
    land = f["land_mask"] > 0; cont = f["is_continental"] > 0; on = land & cont; la = A[land].sum()
    share = lambda m: 100 * float(A[m & land].sum() / la)
    mass = lambda x: float((A * x * land).sum() / la * 1000)
    known = {x.name for x in dataclasses.fields(plates.PlateParams)}
    pp = plates.PlateParams(**{k: v for k, v in json.loads(str(d["_params_json"]))["plates"].items() if k in known})
    facts = FACTS[w] = {}

    # What is not exported: plate motion, the old belts' upper side, the old rifts.
    pl = plates.build_plates(g, pp, seed)
    old = fossil.fossil_epoch(g, cont, pl, pp, seed)
    assert (pl.plate_id == F("plate_id")).all() and np.allclose(old.belt_dist_km, F("fossil_belt_dist_km"))
    was = {t: np.abs(plates.paleolatitude(g.xyz, pl, t)) for t in (100., 300.)}

    # Present boundaries.
    src = f["nearest_boundary"]; s = np.maximum(src, 0); near = (src >= 0) & on
    D = f["boundary_dist_km"].astype(float); speed = f["boundary_speed"][s].astype(float)
    slip = np.where(speed > 0, np.clip(f["boundary_slip"][s] / np.where(speed > 0, speed, 1), 0, 1) ** 2, 0)
    rate = np.where(near, np.clip(speed * np.sqrt(1 - slip) / 40, 0, 1), 0); stress = f["boundary_stress"][s]
    closing = np.where(stress > 0, rate, 0); opening = np.where(stress < 0, rate, 0)
    sub, upper = F("subduction").astype(float), F("overriding_plate") > 0
    coll_w, arc_w = plates.Convergence(sub, upper).weights()
    e = np.clip(f["uplift"] / 100., 0, 1); shallow, mid, deep = (1 - e) ** 2, 2 * e * (1 - e), e * e
    bump = lambda x, at, wide: np.exp(-((x - at) / wide) ** 2)
    ao, aw, od = pp.arc_offset_km, pp.arc_width_km, pp.orogen_decay_km

    # Addition 4: the upper plate drawing back from the trench stretches the ground behind the arc.
    stretch = np.clip(-plates.plate_advance(g, pl, pp) / 40., 0, 1) * sub * upper
    pull = 1 - (1 - slip) * (1 - stretch)
    facts["upper-plate arc ground stretched > 0.2, %"] = 100 * float(
        A[near & (closing > 0) & (arc_w > .5) & (stretch > .2)].sum() / A[near & (closing > 0) & (arc_w > .5)].sum())

    # Old belts and rifts.
    OD, RD = old.belt_dist_km.astype(float).clip(0, 1e6), old.rift_dist_km.astype(float).clip(0, 1e6)
    ocoll, oarc = plates.Convergence(old.subduction, old.overriding).weights()
    worn = on * (f["uplift"] < 30); reach = OD < 1e5

    # What the generator scores already. Again with the old belts out of reach, to see their part.
    saved = {k[6:]: d[k] for k in d.files if k.startswith("field_") and "season" not in k}
    inputs = minerals.score_inputs(g, seed, saved, pp)
    cr = minerals.invent_cratons(g, seed, cont, craton=F("craton") > 0)
    tin = minerals.deposit_scores(**inputs)["tin_granite"]; keep = minerals.invent_tin_provinces(g, seed, tin)
    built = lambda **kw: minerals.deposit_scores(**{**inputs, **kw}, tin_provinces=lambda _: keep)
    T, NEW = built(), built(fossil_belt_dist_km=np.full(N, 1e30, np.float32))
    S = {k: v.astype(float) for k, v in T.items() if k != "sediment_copper"}
    l = label(keep == 1); ids = np.unique(l[keep == 1]); t = T["tin_granite"] * A
    held = np.sort([100 * t[l == i].sum() / t[land].sum() for i in ids])[::-1]
    mid4 = np.array([(g.xyz[l == i] * t[l == i, None]).sum(0) for i in ids]); mid4 /= np.linalg.norm(mid4, axis=1)[:, None]
    apart = R * np.arccos(np.clip(mid4 @ mid4.T, -1, 1))[np.triu_indices(len(ids), 1)]
    facts.update({"tin provinces": float(len(ids)), "  hold, % of tin": held.sum(), "  richest": held[0], "  poorest": held[-1],
                  "  land inside, %": share(keep == 1), "  strength of tin elsewhere, %": 100 * keep.min(),
                  "  nearest two centres, km": apart.min(), "  farthest two, km": apart.max()})
    rock, P, C, z = F("rock"), f["precipitation_mm"], f["temperature_c"], F("elevation")
    ice, lake = F("glacier") > 0, F("lake_mask") > 0
    craton_edge = .15 + .85 * np.exp(-(cr["craton_margin_km"] / (2 * .0157 * R)) ** 2)
    salty = .25 + .75 * salt_belt(was[100.])

    # Rift copper and lead, in present and old rifts.
    rift = np.maximum(opening * np.exp(-(D / pp.rift_shoulder_km) ** 2), worn * np.exp(-(RD / pp.rift_shoulder_km) ** 2))
    wide = np.maximum(opening * np.exp(-(D / (2 * pp.rift_shoulder_km)) ** 2), worn * np.exp(-(RD / (2 * pp.rift_shoulder_km)) ** 2))
    S["sediment_copper_present"] = T["sediment_copper"]
    S["sediment_copper"] = rift * craton_edge * salty
    S["rift_lead"] = wide * craton_edge * (.5 + .5 * salt_belt(was[100.]))
    coast = np.exp(-(dist(land & (F("margin_class") == 1), 8.) / 2.04) ** 2)
    S["margin_lead"] = .35 * coast * shallow * on * craton_edge * (.5 + .5 * salt_belt(was[100.]))

    rocky = np.isin(rock, (li.GRANITE, li.METAMORPHIC))
    facts["tin on granite or metamorphic rock, %"] = 100 * mass(S["tin_granite"] * rocky) / mass(S["tin_granite"])

    # Facts the plan quotes about belts.
    b = (pl.boundary_type == plates.CONVERGENT) & cont
    facts["closing boundary on continent, subducting > 0.5, %"] = 100 * float(A[b & (sub > .5)].sum() / A[b].sum())
    facts["old belts within one decay length, % of land"] = share(on & (OD < od))

    # Limestone types: the rock class times a setting.
    lime = land & (rock == li.CARBONATE)
    trough = np.maximum(np.clip(F("foreland"), 0, 1), worn * reach * np.maximum(ocoll, oarc) * bump(OD, 2.5 * od, .6 * od))
    S["carbonate_lead"] = lime * trough
    cut = np.percentile(z[lime], (30, 90)); S["flint"] = lime * ramp(z, (cut[1], cut[0]))

    # Coal: sediment laid in sinking ground under a wet sky.
    beds = land & np.isin(rock, (li.CLASTIC, li.BASIN_FILL))
    facts["sea level that floods a fifth of the land, m"] = level = next(h for h in range(2, 80) if share(flood(z, land, h)) > 20)
    plain = flood(z, land, level) & land & (f["uplift"] < 10)
    present = np.maximum.reduce([np.clip(F("foreland"), 0, 1), wide * (f["uplift"] < 10), .6 * plain])
    otrough = worn * reach * np.maximum(ocoll, oarc) * bump(OD, 2.5 * od, .6 * od)
    S["coal_old"] = beds * otrough * coal_belt(was[300.]); S["coal"] = np.maximum(S["coal_old"], beds * present * coal_belt(was[100.]))

    facts["coal on ground under 500 mm today, %"] = 100 * mass(S["coal"] * (P < 500)) / mass(S["coal"])

    by_ophiolite = dist(land & (rock == li.OPHIOLITE), 2.) < 1
    facts["silica-carbonate mercury within 1 km of ophiolite, %"] = 100 * mass(
        S["silica_carbonate_mercury"] * by_ophiolite) / mass(S["silica_carbonate_mercury"])

    # Nitrate, bog iron.
    open_ground = land & ~ice & ~lake; dry = open_ground * ramp(P, (15, 3)) * shallow
    S["nitrate"] = dry * np.where(C < 5, .3, 1.)
    facts["nitrate score on ground at or above 5 C, %"] = 100 * mass(S["nitrate"] * (C >= 5)) / mass(S["nitrate"])
    hp = hydrology.HydrologyParams()
    salt = hydrology.salt_flat(g, f["flow_receiver"], F("discharge_km3_per_yr"), land, lake, ice, F("sediment_m"), f["slope"], P, C, hp)
    facts["salt flat, % of land"] = share(salt); facts["salt flat with rain under 15 mm, % of land"] = share(salt & (P < 15))
    facts["rain under 15 mm, % of land"] = share(open_ground & (P < 15)); facts["  of it at or above 5 C, %"] = 100 * share(open_ground & (P < 15) & (C >= 5)) / share(open_ground & (P < 15))
    facts["nitrate ground within 1 km of a salt flat, %"] = 100 * mass(S["nitrate"] * (dist(salt, 2.) < 1)) / mass(S["nitrate"])
    S["bog_iron"] = (F("wetland") > 0) * ramp(C, (-2, 3)) * ramp(C, (24, 18))
    facts["wetland, % of land"] = share(F("wetland") > 0); facts["peat, % of land"] = share(F("soil") == 1)
    facts["laterite soil, % of land"] = share(F("soil") == 7)

    for k, name in li.NAMES.items():
        if k: facts[f"rock: {name}, % of land"] = share(rock == k)
    S = {k: np.where(land, v, 0.) for k, v in S.items()}
    RES[w] = {k: mass(v) for k, v in S.items()}; PEAK[w] = {k: float(v.max()) for k, v in S.items()}
    COV[w] = {k: share(v > .1) for k, v in S.items()}
    facts["old share: tin, %"] = 100 * (1 - mass(NEW["tin_granite"]) / mass(S["tin_granite"])); facts["old share: lead veins, %"] = 100 * (1 - mass(NEW["vein_lead"]) / mass(S["vein_lead"]))
    facts["old share: orogenic gold, %"] = 100 * (1 - mass(NEW["orogenic_gold"]) / mass(S["orogenic_gold"])); facts["old share: coal, %"] = 100 * mass(S["coal_old"]) / mass(S["coal"])
    cc = lambda a, b: float((A * S[a] * S[b]).sum() / np.sqrt((A * S[a] ** 2).sum() * (A * S[b] ** 2).sum()))
    facts["overlap tin ~ porphyry"] = cc("tin_granite", "porphyry"); facts["overlap hot-spring mercury ~ epithermal_ls"] = cc("hot_spring_mercury", "epithermal_ls")
    print(w, "done", flush=True)

ws = list(RES); rng = lambda t, k, n=1: f"{min(t[w][k] for w in ws):.{n}f}-{max(t[w][k] for w in ws):.{n}f}"
print("\nland scoring above 0.1, % | score mass per 1000 | peak")
for k in RES[ws[0]]: print(f"  {k:26s} {rng(COV, k, 2):>13s} | {rng(RES, k, 2):>15s} | {rng(PEAK, k, 2)}")
print()
for k in FACTS[ws[0]]: print(f"  {k}: " + " / ".join(f"{FACTS[w][k]:.2f}" for w in ws))

# The plan's shares. One set of weights has to hold them on every world.
SHARES = {
    "copper": dict(supergene_copper=35, sediment_copper=30, seafloor_copper=15, porphyry=10, iocg=10),
    "gold": dict(placer_gold=50, orogenic_gold=30, epithermal_ls=12, epithermal_hs=8),
    "iron": dict(bog_iron=40, enriched_iron=35, kiruna_iron=10, bif_iron=10, channel_iron=5),
    "tin": dict(tin_granite=50, placer_tin=50),
    "silver": dict(epithermal_ls=46, epithermal_hs=4, vein_lead=20, tin_granite=10, margin_lead=5, rift_lead=5,
                   carbonate_lead=2, sediment_copper=4, seafloor_copper=4),
    "lead": dict(vein_lead=40, carbonate_lead=25, margin_lead=20, rift_lead=15),
    "mercury": dict(hot_spring_mercury=40, silica_carbonate_mercury=60)}
SPLIT = {}
for res, t in SHARES.items():
    W = {k: v / np.mean([RES[w][k] for w in ws]) for k, v in t.items()}
    for _ in range(80):
        got = [{k: W[k] * RES[w][k] for k in t} for w in ws]; got = [{k: 100 * x[k] / sum(x.values()) for k in t} for x in got]
        for k in t: W[k] *= t[k] / np.mean([x[k] for x in got])
    tot = sum(W.values())
    SPLIT[res] = {k: dict(target=t[k], got=[x[k] for x in got], weight=W[k] / tot, peak_of_255=255 * W[k] / tot * min(PEAK[w][k] for w in ws)) for k in t}
    print(res, {k: f"{t[k]}: " + "/".join(f"{x[k]:.0f}" for x in got) for k in t}, "worst", round(max(abs(x[k] - t[k]) for x in got for k in t), 1),
          "lowest peak of 255", round(min(v["peak_of_255"] for v in SPLIT[res].values()), 1))
save("deposit_rules.json", dict(mass_per_1000=RES, over_0_1_pct=COV, facts=FACTS, split=SPLIT))
