"""Tune the mineral weights so each deposit type carries its intended share of a resource.

A sim samples a resource field in proportion to score times AREA, so a weight is not a
share: a type that covers whole provinces outweighs one confined to a few river reaches
whatever the two are weighted. This measures how much ground each type covers on generated
worlds and prints the weights under which each carries the share in SHARES below. The
weights in `minerals.MineralParams` are this script's output.

Give it PRODUCTION worlds at n=785, all of one size. Small-planet worlds (`--size small`) tune
`MineralParams`' defaults. Earth-size worlds tune `scale.earth().minerals`, whose belts are
averaged over the boundaries near a cell (`minerals.nearby`) and so cover different ground;
pass `--size earth` for those. The routed types cannot be measured on anything smaller -- the reach of a river is a world-scale length and a river is a cell-scale
thing, so placer gold covers 20x less ground per unit of land at n=128 -- and neither can the
climatic ones, which came out 2x off between n=128 and n=785 on the same seed.

Run:  .venv\\Scripts\\python.exe scripts\\tune_mineral_weights.py data/world_a data/world_b
"""

import argparse
import dataclasses
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import export, minerals, plates, scale  # noqa: E402

from generate_world import load_or_build, recorded_radius_km  # noqa: E402

# What each deposit type should carry, before industry: what hand miners worked, not what
# is mined now. Why each is what it is, and which are sourced, is in mineral-plan.md.
#   copper  supergene and sediment ore first; porphyry only where enriched near the top.
#   gold    55 / 35 / 8 / 2, from placer against lode output to 1873 and California to 1965.
#   iron    bog ore was the commonest smelted ore in temperate lands.
#   silver  past output by deposit type (Arribas et al. 2020, Fig. 2), less the giants
#           opened after about 1880, with sea-floor sulfides cut to 4 and limestone lead 2.
#   tin     half from stream tin, as in Cornwall and Malaya.
#   mercury Almaden, Idrija and Huancavelica are hot-spring and silica-carbonate ores.
SHARES = {
    "copper": {"supergene_copper": 0.35, "sediment_copper": 0.30, "seafloor_copper": 0.15,
               "porphyry": 0.10, "iocg": 0.10},
    "gold": {"placer_gold": 0.55, "orogenic_gold": 0.35, "epithermal_ls": 0.08,
             "epithermal_hs": 0.02},
    "iron": {"bog_iron": 0.40, "enriched_iron": 0.35, "kiruna_iron": 0.10, "bif_iron": 0.10,
             "channel_iron": 0.05},
    "silver": {"epithermal_ls": 0.46, "epithermal_hs": 0.04, "vein_lead": 0.20,
               "tin_granite": 0.10, "margin_lead": 0.05, "rift_lead": 0.05,
               "carbonate_lead": 0.02, "sediment_copper": 0.04, "seafloor_copper": 0.04},
    "tin": {"tin_granite": 0.50, "placer_tin": 0.50},
    "lead": {"vein_lead": 0.40, "carbonate_lead": 0.25, "margin_lead": 0.20, "rift_lead": 0.15},
    # Its weights are then set by hand: see `MineralParams.mercury`.
    "mercury": {"hot_spring_mercury": 0.40, "silica_carbonate_mercury": 0.60},
    "flint": {"flint": 1.0},
    "nitrate": {"nitrate": 1.0},
    "coal": {"coal": 1.0},
}

# Each mineral's output c. 1800, tonnes a year: what `MineralParams.amount` makes each field
# stand for. Amounts mined, not what is in the ground. From mineral-plan.md, where the
# sources are; iron and coal are judgement within what was found.
OUTPUT = {
    "gold": 18.0,          # c. 1800
    "silver": 880.0,       # c. 1800; about 32 times gold over 1493-1850 (Soetbeer)
    "mercury": 1150.0,     # 1751-1800 (Hylander & Meili 2003, Table 1)
    "tin": 4000.0,         # c. 1800, a weak secondary source
    "copper": 10000.0,     # start of the Industrial Revolution (Hong et al. 1996)
    "lead": 100000.0,      # c. 1680 (Settle & Patterson 1980)
    "iron": 500000.0,      # "several hundred thousand", c. 1800: JUDGEMENT within that
    "coal": 15000000.0,    # Britain's upper figure; it mined most of the world's
}


def type_mass(world_dir, size):
    """Each deposit type's score summed over area, per unit of the world's land area, and
    the scores themselves.

    `size` is the `scale.Scale` the world was made at; a world of another size is refused,
    since it would be read on the wrong grid and scored with the wrong settings.
    """
    radius = recorded_radius_km(world_dir)
    if (radius is None) != (size.radius_km is None) or (
            radius is not None and not np.isclose(radius, size.radius_km)):
        raise SystemExit(f"{world_dir}: made at radius "
                         f"{'of 100 m cells' if radius is None else f'{radius:,.0f} km'}, not "
                         f"at size '{size.name}'; give --size the size it was made at.")
    d = np.load(pathlib.Path(world_dir) / "world.npz", allow_pickle=False)
    grid = load_or_build(int(d["_n"]), size.radius_km)
    _, fields, meta = export.load_native(pathlib.Path(world_dir) / "world.npz", grid=grid,
                                         monthly=False)
    # The belts this world was built with; a world may lack the newest parameters.
    known = {f.name for f in dataclasses.fields(plates.PlateParams)}
    plate_params = dataclasses.replace(size.plates, **{
        k: v for k, v in meta["params"]["plates"].items() if k in known})
    scores = minerals.score_world(grid, meta["seed"], fields, plate_params, size.minerals)
    land_mask = fields["land_mask"].astype(bool)
    land = grid.area[land_mask].sum()
    mass = {t: float((grid.area * s).sum() / land) for t, s in scores.items()}
    return meta, mass, (scores, grid.area, land_mask)


def coverage(scores, area, land_mask, weights):
    """Share of land on which a field made with `weights` reaches 0.1, as
    `scripts/check_earth.py` counts it."""
    field = sum(w * scores[t] for t, w in weights.items())
    return float(area[land_mask & (field >= 0.1)].sum() / area[land_mask].sum())


def carried(mass, weights):
    total = sum(weights[t] * mass[t] for t in weights)
    return {t: weights[t] * mass[t] / total for t in weights}


def current_cover(kept, weights):
    return "  ".join(f"{coverage(*k, weights):6.2%}" for k in kept)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("worlds", nargs="+", help="world directories holding world.npz")
    ap.add_argument("--size", choices=sorted(scale.SIZES), default="small",
                    help="the size the worlds were made at (default %(default)s)")
    args = ap.parse_args()
    size = scale.get(args.size)

    runs, kept = [], []
    for world in args.worlds:
        meta, mass, scored = type_mass(world, size)
        runs.append((f"n={meta['n']} s={meta['seed']}", mass))
        kept.append(scored)
        print(f"measured {world}  ({runs[-1][0]})")
    mean = {t: float(np.mean([m[t] for _, m in runs])) for t in runs[0][1]}

    now = size.minerals
    labels = "  ".join(f"{name:>12s}" for name, _ in runs)
    amounts = {}
    for resource, shares in SHARES.items():
        tuned = minerals.weights_for_shares({t: mean[t] for t in shares}, shares)
        # Floored, so the printed weights still sum to at most 1.
        tuned = {t: math.floor(w * 1e4) / 1e4 for t, w in tuned.items()}
        current = getattr(now, resource)
        print(f"\n{resource}: share carried by each type, per world")
        print(f"  {'type':18s} {'target':>6s}   {'weight':>6s}  {labels}   ->   "
              f"{'weight':>6s}  {labels}")
        before = [carried(m, current) for _, m in runs]
        after = [carried(m, tuned) for _, m in runs]
        for t in shares:
            print(f"  {t:18s} {shares[t]:6.0%}   {current.get(t, 0.0):6.3f}  "
                  + "  ".join(f"{b.get(t, 0.0):12.1%}" for b in before)
                  + f"   ->   {tuned[t]:6.4f}  " + "  ".join(f"{a[t]:12.1%}" for a in after))
        print(f"  land at 0.1 or more:  {current_cover(kept, current)}   ->   "
              f"{current_cover(kept, tuned)}")
        print(f"  {resource}: dict = dataclasses.field(default_factory=lambda: {tuned})")
        if resource in OUTPUT:
            # The field's own mass, on the average world: it is fixed across worlds.
            field = float(np.mean([sum(w * m[t] for t, w in tuned.items()) for _, m in runs]))
            amounts[resource] = minerals.amounts_for_output({resource: field},
                                                            {resource: OUTPUT[resource]})[resource]
    print(f"\n  amount: dict = dataclasses.field(default_factory=lambda: "
          + "{" + ", ".join(f'"{k}": {v:.4g}' for k, v in amounts.items()) + "})")


if __name__ == "__main__":
    main()
