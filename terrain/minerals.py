"""Mineral prospectivity: where ore could plausibly be.

A post-process. It reads fields the archive already carries and changes nothing upstream,
so a saved world can be re-scored without regenerating it. The research behind every choice
here, and the choices that were measured and dropped, are in mineral-distribution.md.

The output is a SCORE, not a deposit. Each resource field is 0 to 1 per cell and marks a
belt or a district; a single deposit is far smaller than one cell at this world's scale. The
sim that consumes the world samples cells in proportion to field times cell area.

Scores are absolute, not rank-normalised per world: a world with no continental rift has no
sediment-hosted copper. Worlds are meant to differ in what they are rich in.

How a belt is scored. Three things are read off the nearest plate boundary, and they are
the only three, because they are what this model's tectonics actually contain:

  where      an ARC BAND offset inland, and the belt AXIS on the boundary itself. Following
             `plates.derive_uplift`, every convergent boundary in continental crust carries
             both. Splitting arc from collision by the crust on each side was the plan and
             was measured away: only ~5% of convergent boundary cells have ocean against
             continent, because crust type is noise laid down independently of the plates.
  how        OBLIQUITY, slip/speed from `plates.boundary_slip`. Its square is the share of
             the motion that is slip, so 1 - o^2 and o^2 split a belt into a head-on part
             and an oblique part that sum to one.
  how deep   EROSION, as uplift over its ceiling. At steady state erosion equals uplift, so
             where uplift is high the shallow levels of the crust are gone and the deep
             ones are at the surface. (1-e)^2, 2e(1-e) and e^2 are shallow, mid and deep
             windows that sum to one. This is a rank, not metres: the world's relief is
             compressed and Earth's depth figures do not transfer.

The arc band then sorts into six deposit types with no further parameters:

                 head-on                  oblique
    shallow      epithermal_hs            epithermal_ls
    mid          porphyry                 iocg
    deep         (stripped; nothing)      kiruna_iron

`epithermal_ls` also takes arcs that stretch, where the upper plate draws back from its
trench, and the ground behind them.

Orogenic gold takes the belt axis, deep erosion, and motion that both closes and slips.
Sediment-hosted copper takes continental rifts.

Tin, lead and mercury stand at other distances from the same boundaries, all drawn by `belts`:

    trench to arc          silica_carbonate_mercury, best beside sea-floor rock
    arc                    hot_spring_mercury, shallowest of all; also in rifts
    just outside the arc   vein_lead, in collisions too
    behind the arc         tin_granite, best in collisions and on granite

`seafloor_copper` is the ophiolites of the rock map. These types and the sedimentary ones
below, all but rift copper, are scored and tested but feed no resource field yet: that, and the types still missing, is mineral-plan.md.

OLD BELTS KEEP WHAT FORMED DEEP. `terrain/fossil.py` draws the belts of an older set of
plates, worn flat. They hold tin, lead veins and some orogenic gold, weaker than a present
belt's, and nothing that forms near the surface. Nothing in the terrain marks them, and
nothing is known of them but where they ran, so on distance alone a short one scored as a
smooth oval ringed by veins. `invent_old_belt_noise` bends them and makes them patchy.

TIN PROVINCES ARE INVENTED, as iron formation is: see `invent_tin_provinces`.

CRATONS ARE INFERRED AND IRON FORMATION IS INVENTED. Most of the world's iron, and a
quarter of its copper, follow the edges and interiors of cratons: old continental crust with
a thick, cold root. A craton is defined by its age and by the lithosphere under it, and this
model has neither. `fossil.fossil_epoch` takes the continental ground that no boundary,
present or fossil, came near. The share of it that holds iron formation is drawn from noise
by `invent_cratons`, because nothing here says where the old seas stood. Two things rest on
this: `bif_iron`, and the share of `sediment_copper` that a rift only earns near a margin.

A third was built and removed. The giant iron oxide copper-gold bodies sit within ~100 km
of craton margins, so a ring was scored along every margin. A sim samples in proportion to
score times AREA, and a ring has no selectivity along its length or with depth, so at a
weight of 0.07 it carried 67-72% of all the copper, measured at n=128 over three seeds. A
weight is not a share. The belt types multiply three factors that each cut the ground down;
anything that does not will swamp them, whatever weight it is given.

CLIMATE UPGRADES AND THROTTLES; IT MAKES NOTHING. Two metals read the shipped climate,
and each only scales a type the plates or the cratons already put there:
`supergene_copper` is a porphyry where there is rain enough to leach it and not enough to
erode it away, and `enriched_iron` is iron formation weathered to ore where it is warm and
wet. `bog_iron` is the exception: it forms today, in wetland where it is cool.

ORE LAID DOWN LONG AGO ANSWERS TO THE LATITUDE OF ITS DAY, not to today's rain. Each plate is
run back 100 million years, or 300 for an old belt, by `plates.paleolatitude`. Rift copper
and the lead of rifts and margins are better where salts formed then, and coal lies only
where it was wet. Plates keep their outlines and never turn, so this is a plausible latitude
and not a history.

Those and the rest of the sedimentary types take their ground from the rock map and the
basins:

    rift_lead        rifts, present and old, twice as far out as their copper
    margin_lead      sediment by a passive coast, near a craton edge
    carbonate_lead   limestone in a foreland, present or old
    flint            the lowest of the limestone, for the deepest water
    coal             sediment in a foreland or rift, or on the plain a higher sea drowned

`nitrate` reads today's climate alone: ground almost without rain, off ice, lakes and rivers,
and not rising fast enough to wash it away.

RIVERS CARRY THREE TYPES DOWNSTREAM. `placer_gold` is orogenic gold, `channel_iron` is
enriched iron formation and `placer_tin`, which travels least, is tin. Each is picked up by
the river below it and dropped where the river slackens. Each cell passes its load to its receiver and loses a little per cell, so what
arrives is a mean of the sources upstream that favours the near ones; the drop is how much
gentler this reach is than the river above it. Only river cells score. The placer in a
lode's own cell is not a separate thing at this scale -- coarse gold travels ~5 km on
Earth, which is half a cell here -- so this is the distal, fine-gold class only.

The reach is a WORLD-SCALE length and a river is a CELL-SCALE thing, so the routed types
cannot be judged on a small fixture: at n=128 the reach is 1.7 cells and at n=785 it is
10. Like anything that reads elevation in metres, they are measured at production size.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit

from terrain import flow, fossil, lithology, noise, plates
from terrain.stage1 import area_quantile, label_components


# The resource fields `resources` makes, in the order they are exported.
RESOURCES = ("copper", "iron", "gold", "silver", "tin", "lead", "mercury", "flint", "nitrate",
             "coal")


@dataclasses.dataclass
class MineralParams:
    # Closing or opening rate at which a boundary counts as fully active, mm/yr. Below it
    # the score falls linearly to zero: no motion, no arc and no rift.
    full_rate_mm_per_yr: float = 40.0
    # Weight of each deposit type in each resource field. THESE ARE NOT SHARES. A sim
    # samples in proportion to score times area, so a type that covers provinces outweighs
    # one confined to river reaches whatever the two are weighted. They are the output of
    # scripts/tune_mineral_weights.py, which sets each weight to the type's intended share
    # over the ground it covers; the shares, and which of them are sourced, are in that
    # script. Each dict sums to at most 1, so a field cannot exceed 1.
    #
    # The shares are pre-industrial: what hand miners worked, not what is mined now. Tuned
    # on three production worlds, n=785, seeds 42 / 1 / 149, where each type then carries:
    #
    #   copper  supergene  35%  34 / 27 / 42   gold    placer     55%  54 / 59 / 50
    #           sediment   30%  30 / 37 / 24           orogenic   35%  36 / 34 / 36
    #           sea floor  15%  17 / 16 / 13           epi. ls     8%   8 /  6 / 11
    #           porphyry   10%   9 /  9 / 11           epi. hs     2%   2 /  1 /  3
    #           iocg       10%  10 / 11 / 10   tin     granite    50%  55 / 44 / 52
    #   iron    bog        40%  38 / 35 / 46           placer     50%  45 / 56 / 48
    #           enriched   35%  36 / 37 / 33   lead    veins      40%  39 / 43 / 39
    #           kiruna     10%   9 / 13 /  8           limestone  25%  26 / 21 / 28
    #           formation  10%  12 / 10 /  8           margin     20%  22 / 18 / 20
    #           channel     5%   4 /  5 /  6           rift       15%  14 / 19 / 13
    #   mercury hot spring 40%  36 / 48 / 32   silver: see the script; none strays over 3
    #           silica-c.  60%  64 / 52 / 68
    #
    # No type strays more than 8.3 points. What moved most is what covers least ground:
    # placer gold needs 0.91 to be picked 55% of the time, and porphyry gold and iron oxide
    # gold are gone, since hand miners could not work ore that poor.
    #
    # Do not re-tune on a small world. The routed and the climatic types do not transfer:
    # see the script.
    copper: dict = dataclasses.field(default_factory=lambda: {
        "supergene_copper": 0.3581, "sediment_copper": 0.4797, "seafloor_copper": 0.0572,
        "porphyry": 0.0323, "iocg": 0.0726})
    gold: dict = dataclasses.field(default_factory=lambda: {
        "placer_gold": 0.9095, "orogenic_gold": 0.0540, "epithermal_ls": 0.0315,
        "epithermal_hs": 0.0047})
    iron: dict = dataclasses.field(default_factory=lambda: {
        "bog_iron": 0.2546, "enriched_iron": 0.1874, "kiruna_iron": 0.2033,
        "bif_iron": 0.0194, "channel_iron": 0.3351})
    silver: dict = dataclasses.field(default_factory=lambda: {
        "epithermal_ls": 0.4796, "epithermal_hs": 0.0251, "vein_lead": 0.0293,
        "tin_granite": 0.2367, "margin_lead": 0.0308, "rift_lead": 0.0496,
        "carbonate_lead": 0.0113, "sediment_copper": 0.1108, "seafloor_copper": 0.0264})
    tin: dict = dataclasses.field(default_factory=lambda: {
        "tin_granite": 0.0734, "placer_tin": 0.9265})
    lead: dict = dataclasses.field(default_factory=lambda: {
        "vein_lead": 0.1242, "carbonate_lead": 0.2997, "margin_lead": 0.2608,
        "rift_lead": 0.3151})
    # Set by hand below the script's 0.0790, which left world 1 ten points over. This one
    # weight balances the worst world on each side instead of the average.
    mercury: dict = dataclasses.field(default_factory=lambda: {
        "hot_spring_mercury": 0.0742, "silica_carbonate_mercury": 0.9258})
    flint: dict = dataclasses.field(default_factory=lambda: {"flint": 1.0})
    nitrate: dict = dataclasses.field(default_factory=lambda: {"nitrate": 1.0})
    coal: dict = dataclasses.field(default_factory=lambda: {"coal": 1.0})
    # How much of each mineral there is against the others. Each field is scaled on its own,
    # to say where a mineral is; a sim multiplies it by this to say how much. Summed over a
    # world's land, as field times the fraction of land each cell is, field times amount is
    # the mineral's output c. 1800 in tonnes a year, on the average tuning world. One world
    # can be richer than that in one mineral and poorer in another: the factor is fixed and
    # never set per world. The outputs and their sources are in the tuning script. There is
    # none for flint or nitrate.
    #
    # On the three worlds the outputs then come to, in tonnes a year:
    #
    #     gold      15 / 23 / 15            copper   9,000 / 9,500 / 11,500
    #     silver   810 / 860 / 970          lead    97,000 / 98,000 / 105,000
    #     mercury 1,010 / 1,150 / 1,290     iron   405,000 / 490,000 / 605,000
    #     tin     3,380 / 4,470 / 4,150     coal   14.1 / 15.4 / 15.6 million
    amount: dict = dataclasses.field(default_factory=lambda: {
        "copper": 2.674e6, "iron": 6.415e7, "gold": 7338.0, "silver": 1.358e5,
        "tin": 9.946e6, "lead": 7.292e6, "mercury": 3.591e5, "coal": 2.347e8})

    # How far a river carries what it picks up, as a fraction of the sphere's radius:
    # 100 km on Earth, the distance fine gold is known to travel. The load a cell passes
    # to its receiver falls by 1/e over this length.
    placer_reach_r: float = 100.0 / 6371.0

    # Climate. Each pair is a ramp from 0 at the first value to 1 at the second, in mm/yr
    # of rain or degrees C of mean annual temperature. Only the 120 mm is sourced; the rest
    # are judgement, and they cut a rainfall field the README records as over-dispersed.
    #
    # Supergene copper wants enough rain to leach and not enough to erode: it rises to
    # full by 120 mm, the published minimum, and fades out between 500 and 1000.
    supergene_rain_mm: tuple = (0.0, 120.0)
    supergene_too_wet_mm: tuple = (1000.0, 500.0)
    # Iron formation is enriched to ore by deep weathering where it is warm and wet.
    enrichment_rain_mm: tuple = (500.0, 1000.0)
    enrichment_warmth_c: tuple = (15.0, 20.0)
    # Where salts formed and where peat did, as ramps on absolute latitude, degrees. Salts
    # have kept to about 10 to 40 for 300 million years, whatever the climate. The coal
    # limits are JUDGEMENT, from the rain and warmth ancient coals record.
    salt_latitude: tuple = ((8.0, 15.0), (42.0, 32.0))
    coal_low_latitude: tuple = (15.0, 8.0)
    coal_high_latitude: tuple = ((40.0, 48.0), (75.0, 65.0))
    # How long ago, in millions of years: for anything present, and for the old belts.
    past_myr: float = 100.0
    old_myr: float = 300.0
    # What a rift keeps of its copper without salts. Not zero: one giant deposit has none.
    # Clastic lead minds less: JUDGEMENT.
    rift_share_without_evaporites: float = 0.25
    lead_share_without_evaporites: float = 0.5

    # Margin lead is broad and poor, and lies within 200 km of a passive coast. JUDGEMENT.
    # Unlike rift lead it needs the craton edge outright and keeps little without salts:
    # every giant sediment-hosted deposit is within 200 km of thick lithosphere, and over
    # 85% of the younger clastic ores formed where evaporation is high (Leach). With rift
    # lead's softer terms it outlined every passive coast, on half the land.
    margin_lead_peak: float = 0.35
    margin_lead_reach_r: float = 200.0 / 6371.0
    margin_lead_share_without_evaporites: float = 0.15
    # Flint is full on the lowest of the limestone, by area, and gone above the second
    # share: JUDGEMENT, low ground standing for what was laid down in deep water.
    flint_heights: tuple = (0.3, 0.9)
    # The share of the land a higher sea once covered, and what coal there scores against
    # coal in a foreland. Coal in a rift or on that plain is gone once the ground rises
    # faster than the last, m/Myr. JUDGEMENT, all three.
    drowned_share: float = 0.2
    drowned_coal_share: float = 0.6
    coal_max_uplift: float = 10.0
    # Bog iron needs wetland that is neither frozen nor warm enough to rot its peat, C.
    bog_thaw_c: tuple = (-2.0, 3.0)
    bog_warm_c: tuple = (24.0, 18.0)
    # Nitrate fell from the air onto ground that then stayed rainless. The signature is lost
    # above about 15 mm a year and the mined districts get under 3 (Reich & Bao 2018). Ground
    # below 5 C keeps a share: cold deserts hold as much, but the ore that was mined is in a
    # warm one. JUDGEMENT, both of the last.
    nitrate_rain_mm: tuple = (15.0, 3.0)
    nitrate_cold_c: float = 5.0
    nitrate_cold_share: float = 0.3

    # The bands of `belts` that uplift has no use for. Behind the arc, as a fraction of the
    # sphere's radius: 300 km on Earth, between the copper and the tin of the Andes (Lehmann
    # 2021). Lead veins ring the arc outside its copper, in a band half as wide: JUDGEMENT,
    # in arc offsets and arc widths.
    back_arc_r: float = 300.0 / 6371.0
    vein_offset_arcs: float = 1.5
    vein_width_arcs: float = 0.5
    # What ore in an old belt scores against a present belt's, and gold again as a share of
    # that. JUDGEMENT, both.
    old_belt_share: float = 0.35
    old_gold_share: float = 0.5
    # What a type that prefers one rock keeps on any other. Not zero: the rock map shows
    # only what is at the surface. JUDGEMENT.
    off_host_share: float = 0.3
    # How near sea-floor rock counts as beside it, 100 km on Earth. JUDGEMENT.
    ophiolite_reach_r: float = 100.0 / 6371.0
    # Placer tin's reach as a share of `placer_reach_r`. Its placers lie within a few
    # kilometres of the lode (Lehmann 2021), which is less than a cell. JUDGEMENT.
    placer_tin_reach: float = 0.3

    # Tin provinces, invented: see `invent_tin_provinces`. Four regions gave about 85% of all
    # the tin mined on Earth (Lehmann 2021). The patches they are picked from hold a quarter
    # of the tin, at a size that gives them 4 to 5% of the land: JUDGEMENT.
    tin_province_count: int = 4
    tin_province_share: float = 0.85
    tin_patch_share: float = 0.25
    tin_province_frequency: float = 3.0

    # Old belts are distances alone, so a short one scored as a perfect oval ringed by
    # veins. Each cell reads them from a point up to about `old_belt_bend_r` away, 100 km on
    # Earth, along one smooth octave of noise, and their ore is dimmed along strike to half
    # on average, as rate does to a present belt: see `invent_old_belt_noise`. JUDGEMENT,
    # all three; frequencies in the unit-sphere units of the crust noise.
    old_belt_bend_r: float = 100.0 / 6371.0
    old_belt_bend_frequency: float = 3.0
    old_belt_patch_frequency: float = 4.0

    # Ground rising faster than this, m/Myr, has lost what an old belt left near its
    # surface. JUDGEMENT, at 0.3 of the ceiling.
    old_belt_max_uplift: float = 30.0

    # Invented cratons; see the module docstring. Both shares are of AREA, and both
    # frequencies are in the unit-sphere units the crust noise uses, where continents are
    # drawn at 0.7. Cratons at 2.5 come out a few to a continent; iron-formation provinces
    # at 8 come out a few to a craton.
    craton_fraction: float = 0.30          # of continental crust
    craton_frequency: float = 2.5
    iron_formation_fraction: float = 0.15  # of craton
    iron_formation_frequency: float = 8.0
    # How far a craton margin reaches, as a fraction of the sphere's radius: 100 km on
    # Earth, the distance within which most craton-margin deposit types are found.
    # Sediment-hosted copper, the one type scored against it, fades over twice that, the
    # 200 km of its own source.
    craton_margin_r: float = 100.0 / 6371.0
    # 85% of sediment-hosted base metal lies within that 200 km; a rift with no craton
    # margin in range keeps the rest.
    rift_share_off_craton: float = 0.15


def invent_cratons(grid, seed, is_continental, params: MineralParams = None, craton=None):
    """Draw iron-formation provinces inside cratons. See the module docstring.

    `craton` is `fossil.FossilEpoch`'s mask. Without one the cratons are drawn from noise
    too, which is all a world saved before there was a fossil epoch can have.

    Returns `craton` and `iron_formation`, both (N,) bool, and `craton_margin_km`, (N,)
    float32: great-circle distance to the nearest craton margin from either side, with the
    1e30 sentinel of `plates.boundary_distance` beyond twelve margin lengths. Deterministic
    in `seed`, on sub-seeds of their own, so a saved world's cratons can be drawn again.
    """
    p = params or MineralParams()
    n = grid.cell_count
    xyz = np.ascontiguousarray(grid.xyz)

    def province(name, frequency, within, fraction):
        if not within.any():
            return np.zeros(n, dtype=bool)
        field = np.empty(n, dtype=np.float64)
        noise.fbm(xyz, noise.permutation(noise.sub_seed(name, seed)), noise.GRAD3, 3,
                  frequency, 2.0, 0.5, field)
        return within & (field > area_quantile(field[within], grid.area[within],
                                               1.0 - fraction))

    if craton is None:
        craton = province("craton", p.craton_frequency,
                          np.asarray(is_continental, dtype=bool), p.craton_fraction)
    craton = np.asarray(craton, dtype=bool)
    iron = province("iron_formation", p.iron_formation_frequency, craton,
                    p.iron_formation_fraction)

    on_margin = np.zeros(n, dtype=bool)
    for s in range(grid.neighbours.shape[1]):
        j = grid.neighbours[:, s]
        ok = j >= 0
        on_margin[ok] |= craton[ok] != craton[j[ok]]
    dist = np.empty(n, dtype=np.float32)
    plates.boundary_distance(on_margin, grid.xyz, grid.radius_km, dist,
                             np.empty(n, dtype=np.int32),
                             12.0 * p.craton_margin_r * grid.radius_km)
    return {"craton": craton, "iron_formation": iron, "craton_margin_km": dist}


def invent_old_belt_noise(grid, seed, params: MineralParams = None):
    """Where each cell reads its old belts from, and how strong their ore is there.

    Returns `source`, (N,) int, the cell whose old-belt fields stand for this one's, and
    `strength`, (N,) float in 0..1. Both are invented, on sub-seeds of their own: nothing
    is known of an old belt but where it ran. The bend is a single smooth octave, so
    neighbouring cells read from neighbouring places and a belt bends without shattering;
    more detail than that shredded the old rifts, which are narrower than the bend.
    """
    p = params or MineralParams()
    xyz = np.ascontiguousarray(grid.xyz, dtype=np.float64)

    def smooth(name, frequency, octaves):
        field = np.empty(grid.cell_count, dtype=np.float64)
        noise.fbm(xyz, noise.permutation(noise.sub_seed(name, seed)), noise.GRAD3, octaves,
                  frequency, 2.0, 0.5, field)
        return (field - field.mean()) / max(field.std(), 1e-12)

    push = p.old_belt_bend_r * np.stack(
        [smooth(f"old_belt_bend_{axis}", p.old_belt_bend_frequency, 1) for axis in "xyz"], 1)
    push -= np.einsum("ij,ij->i", push, xyz)[:, None] * xyz      # along the surface
    moved = xyz + push
    moved /= np.linalg.norm(moved, axis=1)[:, None]
    from scipy.spatial import cKDTree
    _, source = cKDTree(xyz).query(moved, workers=-1)
    strength = np.clip(0.5 + 0.5 * smooth("old_belt_strength", p.old_belt_patch_frequency, 3),
                       0.0, 1.0)
    return source, strength


def invent_tin_provinces(grid, seed, tin, params: MineralParams = None):
    """(N,) factor on a tin score that gathers most of it into a few rich provinces.

    Tin is the patchiest of the metals here and nothing in the model says why: the likely
    reasons, the source rock and how far its granites evolved, are not in it. So smooth noise
    cuts the tin belts into patches, the richest few keep their strength, and the rest is
    dimmed by one factor until those few hold `tin_province_share` of the tin. Letting the
    noise set their number instead gave 8 to 24 on three production worlds.

    Deterministic in `seed`, on a sub-seed of its own. 1 everywhere where there is no tin.
    """
    p = params or MineralParams()
    n = grid.cell_count
    mass = np.asarray(tin, dtype=np.float64) * grid.area
    total = mass.sum()
    if total <= 0.0:
        return np.ones(n)
    field = np.empty(n, dtype=np.float64)
    noise.fbm(np.ascontiguousarray(grid.xyz),
              noise.permutation(noise.sub_seed("tin_province", seed)), noise.GRAD3, 2,
              p.tin_province_frequency, 2.0, 0.5, field)
    # The highest ground of the noise that holds the patches' share of the tin.
    order = np.argsort(-field)
    reached = np.searchsorted(np.cumsum(mass[order]), p.tin_patch_share * total)
    patch = field > field[order[min(reached, n - 1)]]

    label = np.empty(n, dtype=np.int32)
    count = label_components(patch, np.ascontiguousarray(grid.neighbours), label,
                             np.empty(n, dtype=np.int32))
    held = np.bincount(label[patch], weights=mass[patch], minlength=max(count, 1)) / total
    richest = np.argsort(-held, kind="stable")[:p.tin_province_count]
    inside = held[richest].sum()
    if not 0.0 < inside < 1.0:
        return np.ones(n)
    dim = min(1.0, inside / (1.0 - inside) * (1.0 - p.tin_province_share)
              / p.tin_province_share)
    return np.where(patch & np.isin(label, richest), 1.0, dim)


def low_limestone(grid, elevation, rock, params: MineralParams = None):
    """(N,) 1 on the lowest limestone of the world, falling with height to 0; 0 off it."""
    p = params or MineralParams()
    on = np.asarray(rock) == lithology.CARBONATE
    out = np.zeros(grid.cell_count)
    if on.any():
        z = np.asarray(elevation)[on]
        full, gone = (area_quantile(z, grid.area[on], q) for q in p.flint_heights)
        out[on] = _ramp(z, (gone, full)) if gone > full else 1.0
    return out


def drowned_plain(grid, elevation, land_mask, params: MineralParams = None):
    """(N,) bool: the `drowned_share` of the land that a rising sea would reach first.

    Filling every hollow to its brim from the sea inward gives the level at which the sea
    would get to each cell, so low ground behind a ridge waits until the ridge is topped.
    """
    p = params or MineralParams()
    land = np.asarray(land_mask, dtype=bool)
    if land.all() or not land.any():
        return np.zeros(grid.cell_count, dtype=bool)
    n = grid.cell_count
    level = flow.priority_flood(np.ascontiguousarray(elevation, dtype=np.float32),
                                np.ascontiguousarray(grid.neighbours), ~land,
                                np.empty(n, np.float32), np.empty(n, np.bool_),
                                np.empty(n, np.float32), np.empty(n, np.int32))
    return land & (level <= area_quantile(level[land], grid.area[land], p.drowned_share))


@njit(cache=True)
def _carry_downstream(order, rec, keep, load):
    """Pass each cell's load, scaled by `keep`, to its receiver, donors before receivers.

    `load` is (N, K) and is accumulated in place, so K quantities ride one traversal.
    `order` is `flow.build_order`'s, receivers first, so it is walked backwards.
    """
    for k in range(order.shape[0] - 1, -1, -1):
        c = order[k]
        r = rec[c]
        if r != c:
            for q in range(load.shape[1]):
                load[r, q] += keep * load[c, q]
    return load


def _ramp(x, lo_hi):
    """0 at `lo`, 1 at `hi`, linear between; `lo` may be the larger, for a falling ramp."""
    lo, hi = lo_hi
    return np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)


@dataclasses.dataclass
class Belts:
    """Where each cell stands against the plate boundaries, present and old: `belts`.

    Every layer is (N,) float64 in 0..1, and 0 off continental land. Those of a present
    boundary carry its rate. An old one's rate is unknown, so its layers are distance alone,
    and what its ore is worth against a present belt's is the deposit type's business.
    A layer whose fields were not given is None.
    """
    slip_share: np.ndarray      # of the motion, the part along the boundary
    arc: np.ndarray             # closing: the volcanic arc, on the upper plate
    axis: np.ndarray            # closing: the boundary itself, where plates collide
    rift: np.ndarray            # opening
    wide_rift: np.ndarray       # opening: twice as far out
    fore_arc: np.ndarray        # closing: from the trench to the arc, on the upper plate
    back_arc: np.ndarray        # closing: inland of the arc, on both plates, unweighted
    vein: np.ndarray            # closing: just outside the arc, in arcs and collisions
    collision: np.ndarray       # weight: 1 in a collision, 0.4 over a subducting plate, 0 on it
    fault: np.ndarray = None    # sliding: along a transform boundary
    stretch: np.ndarray = None  # how far the upper plate draws back from its trench
    old_axis: np.ndarray = None
    old_back_arc: np.ndarray = None
    old_vein: np.ndarray = None
    old_rift: np.ndarray = None
    old_wide_rift: np.ndarray = None
    old_foreland: np.ndarray = None   # the trough beside an old belt, as `plates.foreland`
    old_collision: np.ndarray = None


def _band(dist, at, width):
    return np.exp(-((dist - at) / width) ** 2)


def _back_arc(dist, radius_km, pp, p):
    return _band(dist, pp.arc_offset_km + p.back_arc_r * radius_km, pp.arc_width_km)


def _vein(dist, pp, p):
    return _band(dist, p.vein_offset_arcs * pp.arc_offset_km, p.vein_width_arcs * pp.arc_width_km)


def _old_belts(out, ground, uplift, radius_km, pp, fossil_belt_dist_km, fossil_subduction,
               fossil_overriding, fossil_rift_dist_km, fossil_collision, fossil_arc,
               old_strength, p):
    """The layers of `Belts` that come from the old plates, set on `out`."""
    worn = ground & (np.asarray(uplift) < p.old_belt_max_uplift)
    if old_strength is not None:
        worn = worn * np.asarray(old_strength, dtype=np.float64)
    if fossil_belt_dist_km is not None and fossil_overriding is not None:
        od = np.asarray(fossil_belt_dist_km, dtype=np.float64)
        if fossil_collision is not None:
            old_collision, old_arc = (np.asarray(fossil_collision, dtype=np.float64),
                                      np.asarray(fossil_arc, dtype=np.float64))
        else:
            old_collision, old_arc = plates.Convergence(
                np.asarray(fossil_subduction), np.asarray(fossil_overriding, dtype=bool)).weights()
        out.old_collision = old_collision
        out.old_axis = worn * old_collision * np.exp(-od / pp.orogen_decay_km)
        out.old_back_arc = worn * _back_arc(od, radius_km, pp, p)
        out.old_vein = worn * np.maximum(old_collision, old_arc) * _vein(od, pp, p)
        out.old_foreland = worn * np.maximum(old_collision, old_arc) * _band(
            od, 2.5 * pp.orogen_decay_km, 0.6 * pp.orogen_decay_km)
    if fossil_rift_dist_km is not None:
        rd = np.asarray(fossil_rift_dist_km, dtype=np.float64)
        out.old_rift = worn * _band(rd, 0.0, pp.rift_shoulder_km)
        out.old_wide_rift = worn * _band(rd, 0.0, 2.0 * pp.rift_shoulder_km)
    return out


def _belts_nearby(near: Nearby, land_mask, is_continental, nearest_boundary, uplift, radius_km,
                  pp, fossil_belt_dist_km, fossil_subduction, fossil_overriding,
                  fossil_rift_dist_km, fossil_collision, fossil_arc, old_strength, p):
    """`belts` from the averages of `Nearby`: the same layers, term for term."""
    ground = np.asarray(land_mask, dtype=bool) & np.asarray(is_continental, dtype=bool)
    ok = (np.asarray(nearest_boundary) >= 0) & ground

    def there(v):
        return np.where(ok, np.asarray(v, dtype=np.float64), 0.0)

    speed, slip, d = there(near.speed), there(near.slip), np.asarray(near.dist_km, np.float64)
    moving = speed > 0.0
    slip_share = np.where(moving, np.clip(slip / np.where(moving, speed, 1.0), 0.0, 1.0) ** 2, 0.0)
    closing, opening = there(near.closing), there(near.opening)
    collision, arc = there(near.collision), there(near.arc)
    out = Belts(
        slip_share=slip_share,
        arc=arc * _band(d, pp.arc_offset_km, pp.arc_width_km),
        axis=collision * np.exp(-d / pp.orogen_decay_km),
        rift=opening * np.exp(-(d / pp.rift_shoulder_km) ** 2),
        wide_rift=opening * np.exp(-(d / (2.0 * pp.rift_shoulder_km)) ** 2),
        fore_arc=arc * np.exp(-(d / (0.5 * pp.arc_offset_km)) ** 2),
        # The weight alone: 1 where nothing closes, as a lone boundary cell gives it.
        collision=np.where(closing > 0.0, collision / np.where(closing > 0.0, closing, 1.0), 1.0),
        back_arc=closing * _back_arc(d, radius_km, pp, p),
        vein=there(near.either) * _vein(d, pp, p),
        fault=there(near.fault) * np.exp(-d / pp.transform_decay_km),
        stretch=there(near.stretch))
    return _old_belts(out, ground, uplift, radius_km, pp, fossil_belt_dist_km,
                      fossil_subduction, fossil_overriding, fossil_rift_dist_km,
                      fossil_collision, fossil_arc, old_strength, p)


@dataclasses.dataclass
class Nearby:
    """What the boundaries near each cell are doing, averaged over them: `nearby`.

    Each (N,) f32. It stands in for what `belts` otherwise copies from the one nearest
    boundary cell, which jumps along a straight line wherever which cell that is changes:
    on three Earth-size worlds mercury stepped 27 times as far across those lines as beside
    them, copper 11 to 14 times, silver 6 to 8.
    """
    speed: np.ndarray       # relative plate speed, mm/yr
    slip: np.ndarray        # the part of it along the boundary
    closing: np.ndarray     # the closing rate over `full_rate_mm_per_yr`, 0..1
    opening: np.ndarray
    collision: np.ndarray   # closing, times the collision weight of `Convergence.weights`
    arc: np.ndarray         # closing, times the arc weight
    either: np.ndarray      # closing, times the larger of the two
    fault: np.ndarray       # sliding along a transform boundary, 0..1
    stretch: np.ndarray     # how far the upper plate draws back from its trench, 0..1
    dist_km: np.ndarray     # distance to the nearest boundary from where the cell reads


def nearby(grid, drawn: plates.Plates, subduction, overriding,
           plate_params: plates.PlateParams, seed, cells=None,
           params: MineralParams = None) -> Nearby:
    """`Nearby` for a world, read from the places `plates.influence` reads uplift from.

    `subduction` and `overriding` are `plates.convergence`'s. `cells` limits the work to a
    mask; the rest get 0.
    """
    p = params or MineralParams()
    pl = drawn
    radius = float(pl.radius_km or grid.radius_km)
    conv = plates.Convergence(np.asarray(subduction), np.asarray(overriding, dtype=bool))
    b = np.flatnonzero(pl.boundary_type != plates.NONE)
    upper = plates.upper_plate(grid, pl, conv, b)
    speed = np.asarray(pl.boundary_speed, dtype=np.float64)[b]
    slip = np.asarray(pl.boundary_slip, dtype=np.float64)[b]
    stress = np.asarray(pl.boundary_stress)[b]
    moving = speed > 0.0
    slip_share = np.where(moving, np.clip(slip / np.where(moving, speed, 1.0), 0.0, 1.0) ** 2, 0.0)
    rate = np.clip(speed * np.sqrt(1.0 - slip_share) / p.full_rate_mm_per_yr, 0.0, 1.0)
    closing, opening = np.where(stress > 0.0, rate, 0.0), np.where(stress < 0.0, rate, 0.0)
    down = closing * conv.subduction[b]
    fault = ((pl.boundary_type[b] == plates.TRANSFORM)
             * np.clip(speed / p.full_rate_mm_per_yr, 0.0, 1.0) * slip_share)
    retreat = np.clip(-plates.upper_advance(grid, pl, upper, b, plate_params)
                      / p.full_rate_mm_per_yr, 0.0, 1.0)

    todo = np.arange(grid.cell_count) if cells is None else np.flatnonzero(cells)
    q, near = plates.reading_points(grid, pl, plate_params, seed, todo)
    dist = pl.boundary_dist_km.astype(np.float32).copy()
    dist[todo] = near
    # `Convergence.weights`: collision 1 - 0.6 s on the upper plate and 1 - s on the lower,
    # arc s on the upper plate alone. So each is a part every cell gets and a part only the
    # upper plate's cells do.
    v = plates.blend_boundary(
        grid, pl.plate_id, b, upper, [speed, slip, closing, opening, down, fault],
        [down, down * retreat, np.maximum(closing - 0.6 * down, down) - (closing - down)],
        plate_params, radius, cells=cells, q=q)
    v[:, pl.nearest_boundary < 0] = 0.0
    speed, slip, closing, opening, down, fault, arc, drawn_back, more = v
    return Nearby(speed=speed, slip=slip, closing=closing, opening=opening,
                  collision=closing - down + 0.4 * arc, arc=arc,
                  either=closing - down + more, fault=fault,
                  stretch=np.where(closing > 0.0, drawn_back / np.where(closing > 0.0, closing, 1.0),
                                   0.0).astype(np.float32), dist_km=dist)


def belts(*, land_mask, is_continental, boundary_stress, boundary_speed, boundary_slip,
          boundary_dist_km, nearest_boundary, uplift, radius_km,
          plate_params: plates.PlateParams, boundary_type=None, subduction=None,
          overriding=None, plate_advance=None, fossil_belt_dist_km=None,
          fossil_subduction=None, fossil_overriding=None, fossil_rift_dist_km=None,
          fossil_collision=None, fossil_arc=None, nearby=None,
          old_strength=None, params: MineralParams = None) -> Belts:
    """The layers every boundary deposit type is built from.

    The array arguments are the archive's fields under the same names, but for `overriding`,
    which is `overriding_plate` there. The optional ones reached the archive later than the
    rest; a world without them can have them drawn again from its seed, by
    `plates.build_plates`, `plates.plate_advance` and `fossil.fossil_epoch`.

    `nearby` is a `Nearby`, and with it nothing is copied from the nearest boundary cell;
    `fossil_collision` and `fossil_arc` are `fossil.FossilEpoch`'s, and do the same for the
    old belts. Earth-size worlds have both.
    """
    p = params or MineralParams()
    pp = plate_params.for_radius(radius_km)
    if nearby is not None:
        return _belts_nearby(nearby, land_mask, is_continental, nearest_boundary, uplift,
                             radius_km, pp, fossil_belt_dist_km, fossil_subduction,
                             fossil_overriding, fossil_rift_dist_km, fossil_collision,
                             fossil_arc, old_strength, p)

    near = np.asarray(nearest_boundary)
    ground = np.asarray(land_mask, dtype=bool) & np.asarray(is_continental, dtype=bool)
    ok = (near >= 0) & ground
    src = np.maximum(near, 0)
    speed = np.asarray(boundary_speed, dtype=np.float64)[src]
    slip = np.asarray(boundary_slip, dtype=np.float64)[src]
    stress = np.asarray(boundary_stress)[src]
    d = np.asarray(boundary_dist_km, dtype=np.float64)

    moving = speed > 0.0
    slip_share = np.where(moving, np.clip(slip / np.where(moving, speed, 1.0), 0.0, 1.0) ** 2, 0.0)
    rate = np.clip(speed * np.sqrt(1.0 - slip_share) / p.full_rate_mm_per_yr, 0.0, 1.0)
    rate = np.where(ok, rate, 0.0)
    # The sign of the normal motion is the one thing still taken from `boundary_stress`.
    # It is unreliable only where the normal component is near zero, and `rate` is too.
    closing = np.where(stress > 0.0, rate, 0.0)
    opening = np.where(stress < 0.0, rate, 0.0)

    def band(dist, at, width):
        return np.exp(-((dist - at) / width) ** 2)

    def back_arc(dist):
        return band(dist, pp.arc_offset_km + p.back_arc_r * radius_km, pp.arc_width_km)

    def vein(dist):
        return band(dist, p.vein_offset_arcs * pp.arc_offset_km,
                    p.vein_width_arcs * pp.arc_width_km)

    def weights(sub, over):
        return plates.Convergence(np.asarray(sub), np.asarray(over, dtype=bool)).weights()

    collision_weight, arc_weight = ((1.0, 1.0) if subduction is None
                                    else weights(subduction, overriding))
    out = Belts(
        slip_share=slip_share,
        arc=closing * arc_weight * band(d, pp.arc_offset_km, pp.arc_width_km),
        axis=closing * collision_weight * np.exp(-d / pp.orogen_decay_km),
        rift=opening * np.exp(-(d / pp.rift_shoulder_km) ** 2),
        wide_rift=opening * np.exp(-(d / (2.0 * pp.rift_shoulder_km)) ** 2),
        fore_arc=closing * arc_weight * np.exp(-(d / (0.5 * pp.arc_offset_km)) ** 2),
        collision=collision_weight,
        back_arc=closing * back_arc(d),
        vein=closing * np.maximum(collision_weight, arc_weight) * vein(d))

    if boundary_type is not None:
        sliding = ok & (np.asarray(boundary_type)[src] == plates.TRANSFORM)
        out.fault = (sliding * np.clip(speed / p.full_rate_mm_per_yr, 0.0, 1.0) * slip_share
                     * np.exp(-d / pp.transform_decay_km))
    if plate_advance is not None:
        retreat = np.clip(-np.asarray(plate_advance, dtype=np.float64)
                          / p.full_rate_mm_per_yr, 0.0, 1.0)
        out.stretch = np.where(closing > 0.0, retreat * arc_weight, 0.0)

    return _old_belts(out, ground, uplift, radius_km, pp, fossil_belt_dist_km,
                      fossil_subduction, fossil_overriding, fossil_rift_dist_km,
                      fossil_collision, fossil_arc, old_strength, p)


def deposit_scores(*, land_mask, is_continental, boundary_stress, boundary_speed,
                   boundary_slip, boundary_dist_km, nearest_boundary, uplift,
                   precipitation_mm, temperature_c, flow_receiver, slope, river_width_m,
                   craton_margin_km, iron_formation, boundary_type, plate_advance,
                   fossil_belt_dist_km, fossil_subduction, fossil_overriding,
                   fossil_rift_dist_km, rock, foreland, wetland, ophiolite_km,
                   passive_coast_km, low_limestone, drowned, past_latitude, old_latitude,
                   glacier, lake_mask,
                   cell_km, radius_km,
                   plate_params: plates.PlateParams, subduction=None, overriding=None,
                   tin_provinces=None, old_strength=None, fossil_collision=None,
                   fossil_arc=None, nearby=None, params: MineralParams = None):
    """Score per deposit type, each (N,) float32 in 0..1. See the module docstring.

    `score_world` gathers all of this for a whole world, and is the one to call. The array
    arguments are the archive's fields under the same names, with `craton_margin_km` and
    `iron_formation` from `invent_cratons`, and `ophiolite_km` the distance to the nearest
    sea-floor rock and `passive_coast_km` to the nearest passive margin. `low_limestone` and
    `drowned` come from the functions of those names, and the two latitudes, in degrees of
    either sign, from `plates.paleolatitude`. `tin_provinces` is a function from the even tin score to a factor on it,
    as `invent_tin_provinces` is; without one tin is spread evenly along its belts.
    `old_strength` is `invent_old_belt_noise`'s; without it old belts are as strong all along.
    `plate_params` are the ones the world was built with: they set how
    wide its belts are. `subduction` and `overriding` are `plates.convergence`'s; without
    them every closing boundary carries both an arc and a collision belt, on both sides.
    """
    p = params or MineralParams()
    ground = np.asarray(land_mask, dtype=bool) & np.asarray(is_continental, dtype=bool)
    b = belts(land_mask=land_mask, is_continental=is_continental,
              boundary_stress=boundary_stress, boundary_speed=boundary_speed,
              boundary_slip=boundary_slip, boundary_dist_km=boundary_dist_km,
              nearest_boundary=nearest_boundary, uplift=uplift, radius_km=radius_km,
              plate_params=plate_params, subduction=subduction, overriding=overriding,
              boundary_type=boundary_type, plate_advance=plate_advance,
              fossil_belt_dist_km=fossil_belt_dist_km, fossil_subduction=fossil_subduction,
              fossil_overriding=fossil_overriding, fossil_rift_dist_km=fossil_rift_dist_km,
              fossil_collision=fossil_collision, fossil_arc=fossil_arc, nearby=nearby,
              old_strength=old_strength, params=p)
    arc, axis, slip_share = b.arc, b.axis, b.slip_share
    # An arc stretches where its plates slide and where the upper one draws back.
    pull = 1.0 - (1.0 - slip_share) * (1.0 - b.stretch)

    e = np.clip(np.asarray(uplift, dtype=np.float64) / plate_params.u_max_m_per_myr, 0.0, 1.0)
    shallow, mid, deep = (1.0 - e) ** 2, 2.0 * e * (1.0 - e), e ** 2
    head_on = 1.0 - slip_share
    # sin(2 theta) for motion at angle theta to the boundary normal: zero when the plates
    # only close or only slide, one when they do both equally.
    both = 2.0 * np.sqrt(slip_share * head_on)

    # The craton terms. Quiet ground is the shallow window again: a craton that has since
    # been thrown up into an orogen is no longer one.
    to_margin = np.asarray(craton_margin_km, dtype=np.float64)
    near_margin = np.exp(-(to_margin / (2.0 * p.craton_margin_r * radius_km)) ** 2)
    quiet = np.where(ground, shallow, 0.0)

    # Climate. It upgrades or throttles a type that is already there and makes none.
    semi_arid = _ramp(precipitation_mm, p.supergene_rain_mm) * _ramp(
        precipitation_mm, p.supergene_too_wet_mm)
    warm_wet = _ramp(precipitation_mm, p.enrichment_rain_mm) * _ramp(
        temperature_c, p.enrichment_warmth_c)

    def share(off, term):
        return off + (1.0 - off) * term

    rock = np.asarray(rock)
    on_granite = np.where(np.isin(rock, (lithology.GRANITE, lithology.METAMORPHIC)), 1.0,
                          p.off_host_share)
    by_ophiolite = np.where(np.asarray(ophiolite_km) < p.ophiolite_reach_r * radius_km, 1.0,
                            p.off_host_share)
    # Deepest at mid level, and richer where the plates slide past each other as they close.
    tin = on_granite * np.maximum(
        b.back_arc * b.collision * share(0.5, slip_share) * (mid + 0.5 * shallow),
        p.old_belt_share * b.old_back_arc * b.old_collision)
    if tin_provinces is not None:
        tin = tin * tin_provinces(tin)

    # What the latitude of its day allowed.
    then, long_ago = (np.abs(np.asarray(x, dtype=np.float64))
                      for x in (past_latitude, old_latitude))
    salty = _ramp(then, p.salt_latitude[0]) * _ramp(then, p.salt_latitude[1])
    wet_then, wet_long_ago = (
        np.maximum(_ramp(x, p.coal_low_latitude),
                   _ramp(x, p.coal_high_latitude[0]) * _ramp(x, p.coal_high_latitude[1]))
        for x in (then, long_ago))

    near_craton = share(p.rift_share_off_craton, near_margin)
    clastic_lead = near_craton * share(p.lead_share_without_evaporites, salty)
    rift, wide_rift = np.maximum(b.rift, b.old_rift), np.maximum(b.wide_rift, b.old_wide_rift)
    trough = np.where(ground, np.clip(np.asarray(foreland, dtype=np.float64), 0.0, 1.0), 0.0)
    by_coast = np.exp(-(np.asarray(passive_coast_km, dtype=np.float64)
                        / (p.margin_lead_reach_r * radius_km)) ** 2)
    sunk = np.where(np.asarray(uplift) < p.coal_max_uplift, 1.0, 0.0) * np.maximum(
        wide_rift, p.drowned_coal_share * (ground & np.asarray(drowned, dtype=bool)))
    on_sediment = np.isin(rock, (lithology.CLASTIC, lithology.BASIN_FILL))
    bog = ground & np.asarray(wetland, dtype=bool)
    open_ground = ground & ~np.asarray(glacier, dtype=bool) & ~np.asarray(lake_mask, dtype=bool) \
        & ~(np.asarray(river_width_m) > 0.0)

    porphyry = arc * head_on * mid
    bif_iron = quiet * np.asarray(iron_formation, dtype=bool)
    scores = {
        "porphyry": porphyry,
        "supergene_copper": porphyry * semi_arid,
        "epithermal_hs": arc * (1.0 - pull) * shallow,
        "epithermal_ls": np.maximum(arc * pull, 0.5 * b.back_arc * b.stretch) * shallow,
        "iocg": arc * slip_share * mid,
        "kiruna_iron": arc * slip_share * deep,
        "orogenic_gold": np.maximum(axis * both * deep,
                                    p.old_belt_share * p.old_gold_share * b.old_axis),
        "sediment_copper": rift * near_craton * share(p.rift_share_without_evaporites, salty),
        "bif_iron": bif_iron,
        "enriched_iron": bif_iron * warm_wet,
        "tin_granite": tin,
        "vein_lead": np.maximum(0.7 * b.vein * (shallow + mid),
                                p.old_belt_share * b.old_vein),
        # Formed at the old water table, so only the shallowest ground still has it.
        "hot_spring_mercury": np.maximum(arc * share(0.3, pull), 0.5 * b.wide_rift)
                              * shallow ** 2,
        "silica_carbonate_mercury": np.maximum(b.fore_arc, 0.1 * b.fault) * shallow
                                    * by_ophiolite,
        "seafloor_copper": ground & (rock == lithology.OPHIOLITE),
        "rift_lead": wide_rift * clastic_lead,
        "margin_lead": p.margin_lead_peak * quiet * by_coast * on_sediment * near_margin
                       * share(p.margin_lead_share_without_evaporites, salty),
        "carbonate_lead": (rock == lithology.CARBONATE) * np.maximum(trough, b.old_foreland),
        "flint": np.where(ground, low_limestone, 0.0),
        "coal": np.isin(rock, (lithology.CLASTIC, lithology.BASIN_FILL)) * np.maximum(
            b.old_foreland * wet_long_ago, np.maximum(trough, sunk) * wet_then),
        "bog_iron": bog * _ramp(temperature_c, p.bog_thaw_c) * _ramp(temperature_c,
                                                                     p.bog_warm_c),
        # Rain dissolves it, so it is the shallowest ground off ice, lakes and rivers.
        "nitrate": open_ground * _ramp(precipitation_mm, p.nitrate_rain_mm) * shallow
                   * np.where(np.asarray(temperature_c) < p.nitrate_cold_c,
                              p.nitrate_cold_share, 1.0),
    }

    # Routed types: what a river carries off a source and drops where it slackens. Each
    # cell passes its load to its receiver, losing a little per cell, so what reaches a
    # cell is a mean of the sources upstream that favours the near ones. Carrying a 1 the
    # same way gives the weight to divide by, and carrying the slope gives the gradient of
    # the river above, against which this reach is slack or not.
    n = ground.shape[0]
    rec = np.ascontiguousarray(flow_receiver, dtype=np.int32)
    order = np.empty(n, dtype=np.int32)
    flow.build_order(rec, np.empty(n, dtype=np.int32), np.empty(n + 1, dtype=np.int64),
                     np.empty(n, dtype=np.int32), order)
    here = np.asarray(slope, dtype=np.float64)

    def washed(reach_r, *sources):
        load = np.stack([np.ones(n), here, *sources], axis=1)
        _carry_downstream(order, rec, np.exp(-cell_km / (reach_r * radius_km)), load)
        weight, above = load[:, 0], load[:, 1] / load[:, 0]
        slack = np.where(above > 0.0, np.clip(1.0 - here / np.where(above > 0.0, above, 1.0),
                                              0.0, 1.0), 0.0)
        trap = slack * (np.asarray(river_width_m) > 0.0)
        return [trap * load[:, 2 + k] / weight for k in range(len(sources))]

    scores["placer_gold"], scores["channel_iron"] = washed(
        p.placer_reach_r, scores["orogenic_gold"], scores["enriched_iron"])
    scores["placer_tin"], = washed(p.placer_reach_r * p.placer_tin_reach, scores["tin_granite"])
    return {name: s.astype(np.float32) for name, s in scores.items()}


_AS_ARCHIVED = ("land_mask", "is_continental", "boundary_type", "boundary_stress",
                "boundary_speed", "boundary_slip", "boundary_dist_km", "nearest_boundary",
                "uplift", "precipitation_mm", "temperature_c", "flow_receiver", "slope",
                "river_width_m", "rock", "subduction", "fossil_belt_dist_km",
                "fossil_subduction", "foreland", "wetland", "glacier", "lake_mask")
_REDRAWN = ("plate_advance", "fossil_overriding", "fossil_rift_dist_km")


def score_inputs(grid, seed, fields, plate_params: plates.PlateParams,
                 params: MineralParams = None, drawn: plates.Plates = None):
    """The arguments of `deposit_scores` for a whole world, but for `tin_provinces`.

    `fields` is the archive's, as `export.load_native` returns it. The poles its plates turn
    about are not in it, so the plates are drawn again from the seed, unless `drawn` hands
    over the ones it was made with. So are the newest fields, where a world was saved before
    them. A seed that no longer gives the plates the world was saved with is refused.
    """
    p = params or MineralParams()
    cratons = invent_cratons(grid, seed, fields["is_continental"], p,
                             craton=fields.get("craton"))
    pl = drawn or plates.build_plates(grid, plate_params, seed)
    if not np.array_equal(pl.plate_id, fields["plate_id"]):
        raise ValueError("these are not the plates the world was saved with, so where its "
                         "ground once stood cannot be known: has the generator changed?")
    late = {name: fields.get(name) for name in _REDRAWN}
    if any(v is None for v in late.values()):
        old = fossil.fossil_epoch(grid, fields["is_continental"], pl, plate_params, seed)
        late = {"plate_advance": plates.plate_advance(grid, pl, plate_params),
                "fossil_overriding": old.overriding, "fossil_rift_dist_km": old.rift_dist_km}

    def km_from(source, reach_r):
        """Distance to the nearest of `source`, unknown beyond four reaches."""
        km = np.empty(grid.cell_count, dtype=np.float32)
        plates.boundary_distance(source, grid.xyz, grid.radius_km, km,
                                 np.empty(grid.cell_count, dtype=np.int32),
                                 4.0 * reach_r * grid.radius_km)
        return km

    rock, elevation = fields["rock"], fields["elevation"]
    # The old belts, bent and patchy.
    source, old_strength = invent_old_belt_noise(grid, seed, p)
    archived = {name: fields[name] for name in _AS_ARCHIVED}
    archived.update(late)
    # Earth size: averages over the boundaries near a cell, in place of its nearest one.
    near = None
    if plate_params.blend_km > 0.0:
        near = nearby(grid, pl, fields["subduction"], fields["overriding_plate"], plate_params,
                      seed, cells=np.asarray(fields["land_mask"], dtype=bool)
                      & np.asarray(fields["is_continental"], dtype=bool), params=p)
        if fields.get("fossil_collision") is None:
            old = fossil.fossil_epoch(grid, fields["is_continental"], pl, plate_params, seed)
            archived.update(fossil_collision=old.collision, fossil_arc=old.arc)
        else:
            archived.update(fossil_collision=fields["fossil_collision"],
                            fossil_arc=fields["fossil_arc"])
    archived.update({name: np.asarray(v)[source] for name, v in archived.items()
                     if name.startswith("fossil_")})
    return dict(
        archived, old_strength=old_strength, nearby=near,
        overriding=fields["overriding_plate"],
        ophiolite_km=km_from(np.asarray(rock) == lithology.OPHIOLITE, p.ophiolite_reach_r),
        passive_coast_km=km_from(np.asarray(fields["margin_class"]) == plates.PASSIVE,
                                 p.margin_lead_reach_r),
        low_limestone=low_limestone(grid, elevation, rock, p),
        drowned=drowned_plain(grid, elevation, fields["land_mask"], p),
        past_latitude=plates.paleolatitude(grid.xyz, pl, p.past_myr),
        old_latitude=plates.paleolatitude(grid.xyz, pl, p.old_myr),
        craton_margin_km=cratons["craton_margin_km"],
        iron_formation=cratons["iron_formation"], plate_params=plate_params,
        cell_km=float(np.mean(grid.arc_dist[grid.neighbours >= 0])),
        radius_km=grid.radius_km, params=p)


def score_world(grid, seed, fields, plate_params: plates.PlateParams,
                params: MineralParams = None, drawn: plates.Plates = None):
    """Every deposit type's score over a world, from its archive's fields.

    What `deposit_scores` returns, with the cratons and tin provinces this seed draws.
    `drawn` is for a caller that still holds the plates; see `score_inputs`.
    """
    return deposit_scores(
        tin_provinces=lambda tin: invent_tin_provinces(grid, seed, tin, params),
        **score_inputs(grid, seed, fields, plate_params, params, drawn))


def amounts_for_output(mass, output):
    """The factor on each resource field that turns it into its output.

    `mass` is each field summed over a world's land, each cell counted as the fraction of
    land it is, and `output` the tonnes a year it should stand for. Used by
    scripts/tune_mineral_weights.py, which is where `MineralParams.amount` comes from.
    """
    return {name: output[name] / mass[name] for name in output}


def weights_for_shares(mass, shares):
    """Weights under which each deposit type carries its share of a resource, by area.

    `mass` is each type's score summed over area, and `shares` is what each should carry.
    A sim samples in proportion to score times area, so a type's weight has to be its share
    divided by the ground it covers: a type confined to a few river reaches needs a far
    larger weight than one spread over whole provinces to be picked as often. The result
    sums to 1, so the field built from it cannot exceed 1.

    Used by scripts/tune_mineral_weights.py, which is where `MineralParams`' weights come
    from.
    """
    raw = {t: shares[t] / mass[t] for t in shares}
    total = sum(raw.values())
    return {t: w / total for t, w in raw.items()}


def resources(scores, params: MineralParams = None):
    """The ten resource fields, each (N,) float32 in 0..1, by name: see `RESOURCES`.

    Each is the weighted sum of the deposit types in `scores` that yield it; see
    `MineralParams`. How much of each there is against the others is `MineralParams.amount`.
    """
    p = params or MineralParams()
    return {name: sum(w * scores[t] for t, w in getattr(p, name).items()).astype(np.float32)
            for name in RESOURCES}
