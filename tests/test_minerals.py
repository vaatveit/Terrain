"""Mineral prospectivity: deposit-type scores and the three resource fields.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import export, flow, lithology, minerals, plates, stage1  # noqa: E402
from terrain.grid import R_WORLD_KM, build_goldberg  # noqa: E402

# The authored lengths, which is what a production-radius world sees.
ARC_KM = plates.PlateParams().arc_offset_km
FAR_KM = 6.0  # several arc widths and decay lengths out


def belt(dist_km, *, speed=40.0, slip=0.0, closing=True, uplift=50.0,
         continental=True, land=True, reached=True, craton_margin_km=1e3,
         iron_formation=False, precipitation_mm=200.0, temperature_c=25.0,
         downstream=False, slope=0.1, river=False, plate_params=plates.PlateParams(),
         kind=None, rock=lithology.GRANITE, ophiolite_km=0.0, plate_advance=0.0,
         fossil_belt_dist_km=1e30, fossil_subduction=0.0, fossil_overriding=False,
         fossil_rift_dist_km=1e30, foreland=0.0, wetland=False, drowned=False,
         low_limestone=0.0, passive_coast_km=1e30, past_latitude=25.0, old_latitude=25.0,
         glacier=False, lake=False):
    """Cells at the given distances from ONE boundary cell, which is cell 0.

    Every cell takes its plate motion from that boundary cell, exactly as a world's cells
    take theirs through `nearest_boundary`. Defaults: closing head-on at 40 mm/yr, which is
    full rate, with uplift at half its ceiling, far from any craton, in a hot dry climate,
    with no water flowing between the cells, on granite beside an ophiolite, with no old
    belt, coast, foreland, wetland, ice or lake within reach, and always at 25 degrees of latitude,
    where salts form and coal does not. `downstream=True` strings them into one river
    course, each cell draining to the next and the last to nowhere.
    """
    d = np.asarray(dist_km, dtype=np.float32)
    n = d.size
    on_boundary = np.zeros(n, dtype=np.float32)
    on_boundary[0] = 1.0
    each = lambda v, dtype: np.broadcast_to(np.asarray(v, dtype=dtype), (n,)).copy()
    boundary_type = np.zeros(n, dtype=np.uint8)
    boundary_type[0] = kind or (plates.CONVERGENT if closing else plates.DIVERGENT)
    return dict(
        boundary_type=boundary_type, rock=each(rock, np.uint8),
        ophiolite_km=each(ophiolite_km, np.float32),
        plate_advance=each(plate_advance, np.float32),
        fossil_belt_dist_km=each(fossil_belt_dist_km, np.float32),
        fossil_subduction=each(fossil_subduction, np.float32),
        fossil_overriding=each(fossil_overriding, bool),
        fossil_rift_dist_km=each(fossil_rift_dist_km, np.float32),
        foreland=each(foreland, np.float32), wetland=each(wetland, bool),
        drowned=each(drowned, bool), low_limestone=each(low_limestone, np.float32),
        glacier=each(glacier, bool), lake_mask=each(lake, bool),
        passive_coast_km=each(passive_coast_km, np.float32),
        past_latitude=each(past_latitude, np.float64),
        old_latitude=each(old_latitude, np.float64),
        land_mask=np.full(n, land), is_continental=np.full(n, continental),
        boundary_stress=on_boundary * (1.0 if closing else -1.0),
        boundary_speed=on_boundary * speed, boundary_slip=on_boundary * slip,
        boundary_dist_km=d,
        nearest_boundary=np.full(n, 0 if reached else -1, dtype=np.int32),
        uplift=np.broadcast_to(np.float32(uplift), (n,)).copy(),
        craton_margin_km=np.broadcast_to(np.float32(craton_margin_km), (n,)).copy(),
        iron_formation=np.full(n, iron_formation),
        precipitation_mm=np.full(n, precipitation_mm, dtype=np.float32),
        temperature_c=np.full(n, temperature_c, dtype=np.float32),
        flow_receiver=(np.minimum(np.arange(n) + 1, n - 1) if downstream
                       else np.arange(n)).astype(np.int32),
        slope=np.broadcast_to(np.float32(slope), (n,)).copy(),
        river_width_m=np.broadcast_to(np.float32(river), (n,)) * np.float32(5.0),
        cell_km=0.1, radius_km=R_WORLD_KM, plate_params=plate_params)


# A lode at the head of a river: orogenic gold on a transpressive, deeply eroded belt axis,
# and nothing in the country downstream of it, which lies well clear of the belt.
LODE = dict(uplift=95.0, speed=60.0, slip=60.0 * np.sqrt(0.5), downstream=True, river=True)
# What one cell passes to the next: the routed load fades over 100 km on Earth.
KEEP = np.exp(-0.1 / (100.0 / (6371.0 / R_WORLD_KM)))
COUNTRY_KM = 20.0


def test_a_placer_forms_where_the_river_below_a_lode_slackens():
    s = minerals.deposit_scores(**belt([0.0, COUNTRY_KM], slope=[0.2, 0.0], **LODE))
    lode = s["orogenic_gold"][0]
    assert lode > 0.9 and s["orogenic_gold"][1] < 1e-3
    # The flat cell holds its own barren ground and what the lode cell passed down.
    assert s["placer_gold"][1] == pytest.approx(KEEP * lode / (1.0 + KEEP), rel=1e-3)
    # Not at the head: nothing upstream is steeper than the lode's own reach.
    assert s["placer_gold"][0] == 0.0


def test_no_placer_on_a_reach_as_steep_as_the_river_above_it():
    """A river that keeps its gradient keeps its load. The gold has to be dropped."""
    s = minerals.deposit_scores(**belt([0.0, COUNTRY_KM, COUNTRY_KM], slope=0.2, **LODE))
    assert np.all(s["placer_gold"] == pytest.approx(0.0, abs=1e-6))


def test_placer_gold_fades_with_distance_below_the_lode():
    """Fine gold travels about 100 km on Earth, which is ten cells here."""
    near = [0.0] + [COUNTRY_KM] * 2
    far = [0.0] + [COUNTRY_KM] * 31
    flat_at_the_end = lambda n: [0.2] * (n - 1) + [0.0]
    just_below = minerals.deposit_scores(**belt(near, slope=flat_at_the_end(3), **LODE))
    far_below = minerals.deposit_scores(**belt(far, slope=flat_at_the_end(32), **LODE))
    assert just_below["placer_gold"][-1] > 0.1
    assert far_below["placer_gold"][-1] < 0.1 * just_below["placer_gold"][-1]


def test_no_placer_without_a_river_or_without_a_lode_upstream():
    off_river = minerals.deposit_scores(
        **belt([0.0, COUNTRY_KM], slope=[0.2, 0.0], **{**LODE, "river": False}))
    barren = minerals.deposit_scores(
        **belt([COUNTRY_KM, COUNTRY_KM], slope=[0.2, 0.0], **LODE))
    assert np.all(off_river["placer_gold"] == 0.0)
    assert np.all(barren["placer_gold"] < 1e-3)


def test_channel_iron_is_washed_off_enriched_iron_formation_into_a_slack_valley():
    """The detritus comes off a lateritised surface, so it needs the enrichment upstream:
    iron formation that the climate never weathered sheds none."""
    province = dict(uplift=2.0, reached=False, downstream=True, river=True,
                    slope=[0.2, 0.0], iron_formation=[True, False])
    tropical = minerals.deposit_scores(
        **belt([0.0, 0.0], precipitation_mm=1500.0, temperature_c=25.0, **province))
    arid = minerals.deposit_scores(
        **belt([0.0, 0.0], precipitation_mm=200.0, temperature_c=25.0, **province))
    source = tropical["enriched_iron"][0]
    assert source > 0.9
    assert tropical["channel_iron"][1] == pytest.approx(KEEP * source / (1.0 + KEEP), rel=1e-3)
    assert np.all(arid["channel_iron"] == 0.0)



def test_porphyry_sits_in_the_arc_band_not_on_the_boundary():
    s = minerals.deposit_scores(**belt([0.0, ARC_KM, FAR_KM]))
    on_boundary, in_arc, far = s["porphyry"]
    assert in_arc > on_boundary > far
    # Full closing rate, head-on, erosion at mid depth: the mid window peaks at one half.
    assert in_arc == pytest.approx(0.5)
    assert far < 0.01


def test_wider_belts_score_a_wider_arc():
    """The score used to read the default arc whatever the world was built with."""
    narrow, wide = (minerals.deposit_scores(**belt([0.0, ARC_KM, 3 * ARC_KM], plate_params=q))
                    ["porphyry"] for q in (plates.PlateParams(),
                                           plates.PlateParams(arc_width_km=3.06)))
    assert wide[2] > narrow[2]


# --------------------------------------------------------------------------------------
# Shared layers
# --------------------------------------------------------------------------------------

OUT_KM = np.linspace(0.0, 12.0, 1201)
BACK_ARC_KM = ARC_KM + 300.0 / 6371.0 * R_WORLD_KM     # 300 km behind the arc, on Earth


def layers(dist_km=OUT_KM, *, subduction=1.0, overriding=True, kind=plates.CONVERGENT, **kw):
    """`minerals.belts` beside one boundary, on the upper plate of a subduction zone."""
    extra = {k: kw.pop(k) for k in list(kw) if k.startswith("fossil_") or k in ("plate_advance", "old_strength")}
    f = belt(dist_km, **kw)
    n = f["land_mask"].size
    full = lambda v: np.broadcast_to(np.asarray(v), (n,)).copy()
    boundary_type = np.zeros(n, dtype=np.uint8)
    boundary_type[0] = kind
    keep = ("land_mask", "is_continental", "boundary_stress", "boundary_speed",
            "boundary_slip", "boundary_dist_km", "nearest_boundary", "uplift", "radius_km",
            "plate_params")
    return minerals.belts(**{k: f[k] for k in keep}, boundary_type=boundary_type,
                          subduction=full(np.float32(subduction)), overriding=full(overriding),
                          **{k: full(v) for k, v in extra.items()})


@pytest.mark.parametrize("name, km", [("arc", ARC_KM), ("back_arc", BACK_ARC_KM),
                                      ("vein", 1.5 * ARC_KM)])
def test_each_band_stands_at_its_own_distance_inland(name, km):
    band = getattr(layers(), name)
    assert band.max() == pytest.approx(1.0, abs=1e-3)
    assert OUT_KM[band.argmax()] == pytest.approx(km, abs=0.011)


def test_the_vein_band_is_half_as_wide_as_the_arc():
    width = lambda band: (band > 0.5).sum()
    b = layers()
    assert width(b.vein) == pytest.approx(0.5 * width(b.arc), rel=0.02)


def test_veins_follow_collisions_and_arcs_but_not_the_plate_going_down():
    arc, collision, lower = (layers(subduction=s, overriding=o).vein.max()
                             for s, o in ((1.0, True), (0.0, True), (1.0, False)))
    assert arc == pytest.approx(1.0, abs=1e-3) and collision == pytest.approx(1.0, abs=1e-3)
    assert lower == 0.0


def test_faults_run_along_boundaries_that_slide():
    sliding = layers(kind=plates.TRANSFORM, speed=40.0, slip=40.0).fault
    assert sliding[0] == pytest.approx(1.0)
    assert (np.diff(sliding) < 0).all() and sliding[-1] < 1e-4
    assert layers().fault.max() == 0.0
    assert layers(kind=plates.TRANSFORM, speed=20.0, slip=20.0).fault[0] == pytest.approx(0.5)


def test_an_arc_stretches_where_its_plate_draws_back_from_the_trench():
    stretch = lambda **kw: layers(**kw).stretch.max()
    assert stretch(plate_advance=-40.0) == pytest.approx(1.0)
    assert stretch(plate_advance=-20.0) == pytest.approx(0.5)
    assert stretch(plate_advance=20.0) == 0.0
    assert stretch(plate_advance=-40.0, overriding=False) == 0.0
    assert stretch(plate_advance=-40.0, subduction=0.0) == 0.0
    assert stretch(plate_advance=-40.0, closing=False) == 0.0


def old(**kw):
    """Quiet ground far from any present boundary, at `OUT_KM` from an old belt and rift."""
    given = dict(fossil_belt_dist_km=OUT_KM.astype(np.float32), fossil_subduction=1.0,
                 fossil_overriding=True, fossil_rift_dist_km=OUT_KM.astype(np.float32),
                 uplift=2.0, reached=False)
    return layers(np.full(OUT_KM.size, 100.0), **{**given, **kw})


@pytest.mark.parametrize("name, km", [("old_back_arc", BACK_ARC_KM),
                                      ("old_vein", 1.5 * ARC_KM), ("old_rift", 0.0)])
def test_old_belts_carry_the_same_bands(name, km):
    band = getattr(old(), name)
    assert band.max() == pytest.approx(1.0, abs=1e-3)
    assert OUT_KM[band.argmax()] == pytest.approx(km, abs=0.011)


def test_the_axis_of_an_old_belt_is_where_it_collided():
    assert old(fossil_subduction=0.0).old_axis[0] == pytest.approx(1.0)
    assert old(fossil_overriding=False).old_axis[0] == 0.0
    assert old(fossil_overriding=False).old_vein.max() == 0.0


@pytest.mark.parametrize("off", [
    dict(uplift=40.0), dict(land=False), dict(continental=False),
    dict(fossil_belt_dist_km=np.float32(1e30), fossil_rift_dist_km=np.float32(1e30))])
def test_old_belts_show_only_on_quiet_continent_within_reach(off):
    """Ground thrown up since has lost what an old belt left near its surface."""
    b = old(**off)
    for name in ("old_axis", "old_back_arc", "old_vein", "old_rift"):
        assert getattr(b, name).max() == 0.0, name


def test_old_belts_are_dimmed_by_their_own_strength_and_present_ones_are_not():
    strength = np.linspace(0.0, 1.0, OUT_KM.size)
    full, patchy = old(), old(old_strength=strength)
    for name in ("old_axis", "old_back_arc", "old_vein", "old_rift", "old_wide_rift",
                 "old_foreland"):
        assert np.allclose(getattr(patchy, name), getattr(full, name) * strength), name
    here = layers(old_strength=np.zeros(OUT_KM.size))
    assert np.array_equal(here.arc, layers().arc)


def test_a_layer_whose_fields_are_missing_is_none():
    """So that a type scored against it fails on an older world instead of finding nothing."""
    b = layers()
    assert b.stretch is None and b.old_vein is None and b.old_rift is None


# --------------------------------------------------------------------------------------
# Tin, mercury, lead veins and sea-floor copper
# --------------------------------------------------------------------------------------


def on_plate(dist_km, *, subduction=1.0, overriding=True, **kw):
    f = belt(dist_km, **kw)
    n = f["land_mask"].size
    return minerals.deposit_scores(**f, subduction=np.full(n, subduction, np.float32),
                                   overriding=np.full(n, overriding))


OLD_BELT = dict(fossil_belt_dist_km=OUT_KM, uplift=2.0, reached=False)
QUIET_KM = np.full(OUT_KM.size, 100.0)


def test_tin_stands_300_km_behind_the_copper():
    """The distance between the two belts in the Andes, which is 3.1 km here."""
    s = on_plate(OUT_KM)
    copper, tin = (OUT_KM[s[t].argmax()] for t in ("porphyry", "tin_granite"))
    assert copper == pytest.approx(ARC_KM, abs=0.011)
    assert tin - copper == pytest.approx(3.06, abs=0.02)


def test_tin_is_richest_where_continents_collide_and_absent_from_the_plate_going_down():
    collision, arc, lower = (on_plate([0.0, BACK_ARC_KM], subduction=s, overriding=o)
                             ["tin_granite"][1]
                             for s, o in ((0.0, True), (1.0, True), (1.0, False)))
    assert collision > arc > 0.0 and lower == 0.0


def test_tin_keeps_to_granite_and_metamorphic_rock():
    tin = lambda rock: on_plate([0.0, BACK_ARC_KM], rock=rock)["tin_granite"][1]
    assert tin(lithology.METAMORPHIC) == tin(lithology.GRANITE) > 0
    assert tin(lithology.CLASTIC) == pytest.approx(0.3 * tin(lithology.GRANITE))


def test_old_belts_keep_tin_lead_and_a_little_gold():
    """Worn deep, they hold what formed deep. What forms near the surface is gone."""
    s = minerals.deposit_scores(**belt(QUIET_KM, **OLD_BELT))
    assert s["tin_granite"].max() == pytest.approx(0.35, rel=1e-3)
    assert s["vein_lead"].max() == pytest.approx(0.35, rel=1e-3)
    assert s["orogenic_gold"].max() == pytest.approx(0.175, rel=1e-3)
    assert OUT_KM[s["orogenic_gold"].argmax()] == 0.0
    for name in ("porphyry", "epithermal_hs", "epithermal_ls", "hot_spring_mercury",
                 "silica_carbonate_mercury"):
        assert s[name].max() == 0.0, name


def test_gold_from_an_old_belt_reaches_the_rivers_below_it():
    s = minerals.deposit_scores(**belt(
        [100.0, 100.0], fossil_belt_dist_km=[0.0, 1e30], uplift=2.0, reached=False,
        slope=[0.2, 0.0], downstream=True, river=True))
    assert s["placer_gold"][1] > 0.05


def test_placer_tin_stays_closer_to_its_lode_than_gold():
    """Within a few kilometres on Earth, against about 100 for fine gold."""
    below = lambda n: minerals.deposit_scores(**belt(
        [100.0] * (n + 1), fossil_belt_dist_km=[BACK_ARC_KM] + [1e30] * n, uplift=2.0,
        reached=False, slope=[0.2] * n + [0.0], downstream=True, river=True))["placer_tin"][-1]
    lode, keep = 0.35, KEEP ** (1 / 0.3)
    assert below(1) == pytest.approx(keep * lode / (1 + keep), rel=1e-2)
    weight = sum(keep ** k for k in range(11))
    assert below(10) == pytest.approx(keep ** 10 * lode / weight, rel=1e-2)


def test_hot_spring_mercury_is_the_first_to_erode_away():
    at = lambda u: {k: v[1] for k, v in on_plate([0.0, ARC_KM], uplift=u).items()}
    low, some, high = at(0.0), at(50.0), at(100.0)
    lost = lambda name: some[name] / low[name]
    assert lost("hot_spring_mercury") == pytest.approx(lost("epithermal_hs") ** 2)
    assert low["hot_spring_mercury"] > 0.25 and high["hot_spring_mercury"] == 0.0


def test_hot_spring_mercury_favours_stretched_ground():
    at_arc = lambda **kw: on_plate([0.0, ARC_KM], uplift=0.0, **kw)["hot_spring_mercury"][1]
    assert at_arc() == pytest.approx(0.3)
    assert at_arc(plate_advance=-40.0) == pytest.approx(1.0)
    rift = minerals.deposit_scores(**belt([0.0], closing=False, uplift=0.0))
    assert rift["hot_spring_mercury"][0] == pytest.approx(0.5)


def test_silica_carbonate_mercury_lies_between_the_trench_and_the_arc():
    s = on_plate(OUT_KM, uplift=0.0)["silica_carbonate_mercury"]
    assert s[0] == pytest.approx(1.0) and (np.diff(s) <= 0).all()
    assert s[np.searchsorted(OUT_KM, ARC_KM)] < 0.05
    assert on_plate([0.0], uplift=0.0, overriding=False)["silica_carbonate_mercury"][0] == 0.0


def test_silica_carbonate_mercury_needs_serpentinite_and_allows_a_little_on_faults():
    near, far = (on_plate([0.0], uplift=0.0, ophiolite_km=km)["silica_carbonate_mercury"][0]
                 for km in (0.5, 1.5))
    assert far == pytest.approx(0.3 * near)
    fault = minerals.deposit_scores(**belt([0.0], uplift=0.0, speed=40.0, slip=40.0,
                                           kind=plates.TRANSFORM))
    assert fault["silica_carbonate_mercury"][0] == pytest.approx(0.1, rel=1e-3)


def test_lead_veins_ring_the_arc():
    s = on_plate(OUT_KM)["vein_lead"]
    assert OUT_KM[s.argmax()] == pytest.approx(1.5 * ARC_KM, abs=0.011)
    assert s.max() == pytest.approx(0.7 * 0.75, rel=1e-3)      # shallow and mid windows


def test_sea_floor_copper_is_the_ophiolites():
    s = minerals.deposit_scores(**belt(
        [FAR_KM] * 3, rock=[lithology.OPHIOLITE, lithology.VOLCANIC, lithology.GRANITE]))
    assert list(s["seafloor_copper"]) == [1.0, 0.0, 0.0]


def test_a_stretching_arc_turns_one_epithermal_type_into_the_other():
    still, half, full = (on_plate([0.0, ARC_KM], uplift=0.0, plate_advance=-v)
                         for v in (0.0, 20.0, 40.0))
    at = lambda s, t: s[t][1]
    assert at(still, "epithermal_ls") == 0.0 and at(full, "epithermal_hs") == 0.0
    assert at(half, "epithermal_hs") == pytest.approx(at(half, "epithermal_ls"))
    for s in (still, half, full):
        assert at(s, "epithermal_hs") + at(s, "epithermal_ls") == pytest.approx(1.0)


def test_stretching_carries_epithermal_veins_behind_the_arc():
    behind = lambda v: on_plate([0.0, BACK_ARC_KM], uplift=0.0,
                                plate_advance=v)["epithermal_ls"][1]
    assert behind(-40.0) == pytest.approx(0.5) and behind(40.0) < 1e-3


def test_the_plate_parameters_must_be_given():
    fields = belt([0.0, ARC_KM])
    del fields["plate_params"]
    with pytest.raises(TypeError):
        minerals.deposit_scores(**fields)


def test_arc_deposits_need_a_plate_going_down_beneath_them():
    at_45_deg = dict(speed=60.0, slip=60.0 * np.sqrt(0.5), uplift=50.0)
    fields = belt([0.0, ARC_KM], **at_45_deg)
    ones = np.ones(2, dtype=np.float32)
    upper, lower, collision = (
        minerals.deposit_scores(**fields, subduction=s * ones, overriding=np.full(2, o))
        for s, o in ((1.0, True), (1.0, False), (0.0, True)))
    old = minerals.deposit_scores(**fields)
    assert lower["hot_spring_mercury"][1] == 0.0 and lower["vein_lead"][1] == 0.0
    for name in ("porphyry", "epithermal_hs", "epithermal_ls", "iocg", "kiruna_iron"):
        assert upper[name][1] == pytest.approx(old[name][1]) and upper[name][1] > 0
        assert lower[name][1] == 0.0 and collision[name][1] == 0.0
    assert collision["orogenic_gold"][0] == pytest.approx(old["orogenic_gold"][0])
    assert upper["orogenic_gold"][0] == pytest.approx(0.4 * old["orogenic_gold"][0])


def test_depth_of_erosion_sorts_what_a_head_on_arc_exposes():
    """Little erosion keeps the shallow epithermal level; more strips it to the porphyry
    level; more again strips that too."""
    shallow, mid, deep = (minerals.deposit_scores(**belt([0.0, ARC_KM], uplift=u))
                          for u in (5.0, 50.0, 95.0))
    arc = 1
    assert shallow["epithermal_hs"][arc] > shallow["porphyry"][arc]
    assert mid["porphyry"][arc] > mid["epithermal_hs"][arc]
    assert deep["porphyry"][arc] < 0.2 and deep["epithermal_hs"][arc] < 0.01


def test_an_oblique_arc_carries_the_iron_oxide_family_instead():
    """Where the plates slide as much as they close, the arc hosts low-sulfidation veins,
    iron oxide copper-gold and Kiruna iron, shallow to deep, in place of the head-on trio."""
    oblique = dict(speed=80.0, slip=80.0 * 0.9)  # mostly slip, still closing
    shallow, mid, deep = (minerals.deposit_scores(**belt([0.0, ARC_KM], uplift=u, **oblique))
                          for u in (5.0, 50.0, 95.0))
    arc = 1
    assert shallow["epithermal_ls"][arc] > shallow["epithermal_hs"][arc]
    assert mid["iocg"][arc] > mid["porphyry"][arc]
    assert deep["kiruna_iron"][arc] > deep["iocg"][arc] > 0.0
    # And none of it without the slip.
    head_on = minerals.deposit_scores(**belt([0.0, ARC_KM], uplift=95.0))
    assert head_on["kiruna_iron"][arc] == 0.0


def test_orogenic_gold_follows_the_axis_of_a_deeply_eroded_transpressive_belt():
    at_45_deg = dict(speed=60.0, slip=60.0 * np.sqrt(0.5))
    s = minerals.deposit_scores(**belt([0.0, ARC_KM, FAR_KM], uplift=95.0, **at_45_deg))
    on_boundary, in_arc, far = s["orogenic_gold"]
    assert on_boundary > in_arc > far
    assert on_boundary == pytest.approx(0.95 ** 2, rel=1e-3)  # full rate, 45 deg, deep


def test_orogenic_gold_needs_both_closing_and_slip():
    head_on = minerals.deposit_scores(**belt([0.0], uplift=95.0))
    sliding = minerals.deposit_scores(**belt([0.0], uplift=95.0, speed=60.0, slip=60.0))
    assert head_on["orogenic_gold"][0] == 0.0
    assert sliding["orogenic_gold"][0] == pytest.approx(0.0, abs=1e-6)


def test_a_continental_rift_carries_sediment_copper_and_nothing_from_the_arc():
    s = minerals.deposit_scores(**belt([0.0, 0.4, FAR_KM], closing=False,
                                       craton_margin_km=0.0))
    axis, margin, far = s["sediment_copper"]
    assert axis > margin > far and axis == pytest.approx(1.0)
    for name in ("porphyry", "epithermal_hs", "epithermal_ls", "iocg", "kiruna_iron",
                 "orogenic_gold"):
        assert np.all(s[name] == 0.0), f"{name} scored on a rift"
    # And a closing boundary carries none of the rift's.
    closing = belt([0.0, 0.4], craton_margin_km=0.0)
    assert np.all(minerals.deposit_scores(**closing)["sediment_copper"] == 0.0)


def test_a_rift_far_from_any_craton_keeps_only_a_small_share_of_its_copper():
    """85% of sediment-hosted base metal lies within 200 km of the step between thick and
    thin lithosphere. A rift with no craton edge near it keeps the other 15%."""
    on_edge = minerals.deposit_scores(**belt([0.0], closing=False, craton_margin_km=0.0))
    far = minerals.deposit_scores(**belt([0.0], closing=False, craton_margin_km=1e3))
    assert on_edge["sediment_copper"][0] == pytest.approx(1.0)
    assert far["sediment_copper"][0] == pytest.approx(0.15)


def test_iron_formation_scores_in_quiet_ground_whether_or_not_a_boundary_is_near():
    """It is the one type that owes nothing to the plates: an old province inside a craton,
    scored wherever the ground has not since been thrown up into an orogen."""
    quiet = belt([0.0, FAR_KM], uplift=2.0, iron_formation=True, reached=False, speed=0.0)
    s = minerals.deposit_scores(**quiet)
    assert np.all(s["bif_iron"] == pytest.approx(0.98 ** 2))
    orogen = minerals.deposit_scores(**belt([0.0], uplift=100.0, iron_formation=True))
    assert orogen["bif_iron"][0] == 0.0
    assert np.all(minerals.deposit_scores(**belt([0.0, FAR_KM]))["bif_iron"] == 0.0)


def test_supergene_copper_needs_some_rain_and_not_much():
    """Weathering enriches a porphyry where there is water to leach the copper downward and
    not so much that the ground erodes out from under it. Below 120 mm/yr there is too
    little; it is an upgrade to a porphyry, never a source of its own."""
    at_arc = lambda mm: {k: v[1] for k, v in minerals.deposit_scores(
        **belt([0.0, ARC_KM], precipitation_mm=mm)).items()}
    semi_arid, hyper_arid, wet = at_arc(300.0), at_arc(60.0), at_arc(2000.0)
    assert semi_arid["supergene_copper"] == pytest.approx(semi_arid["porphyry"])
    assert hyper_arid["supergene_copper"] == pytest.approx(0.5 * hyper_arid["porphyry"])
    assert wet["supergene_copper"] == 0.0
    # The porphyry itself does not care what the weather is.
    assert semi_arid["porphyry"] == hyper_arid["porphyry"] == wet["porphyry"] > 0
    no_arc = minerals.deposit_scores(**belt([FAR_KM], precipitation_mm=300.0))
    assert no_arc["supergene_copper"][0] < 0.01


def test_iron_formation_is_enriched_to_ore_only_where_it_is_warm_and_wet():
    province = dict(uplift=2.0, iron_formation=True, reached=False)
    score = lambda mm, c: {k: v[0] for k, v in minerals.deposit_scores(
        **belt([0.0], precipitation_mm=mm, temperature_c=c, **province)).items()}
    tropical, dry, cold = score(1500.0, 25.0), score(300.0, 25.0), score(1500.0, 5.0)
    assert tropical["enriched_iron"] == pytest.approx(tropical["bif_iron"])
    assert dry["enriched_iron"] == 0.0 and cold["enriched_iron"] == 0.0
    # The formation is there whatever the weather; only the upgrade is climatic.
    assert tropical["bif_iron"] == dry["bif_iron"] == cold["bif_iron"] > 0.9
    off = minerals.deposit_scores(**belt([0.0], precipitation_mm=1500.0, uplift=2.0))
    assert off["enriched_iron"][0] == 0.0


def test_a_rift_keeps_only_a_share_of_its_copper_unless_salts_formed_there():
    """The ore needs an oxidised brine and the sulphur of evaporites. What counts is where
    the rift stood then, not its rain today. It is not a hard gate: one giant deposit has no
    evaporites at all."""
    rift = dict(closing=False, craton_margin_km=0.0)
    copper = lambda **kw: minerals.deposit_scores(**belt([0.0], **rift, **kw))["sediment_copper"][0]
    assert copper(past_latitude=25.0) == pytest.approx(1.0)
    assert copper(past_latitude=-25.0) == pytest.approx(1.0)
    assert copper(past_latitude=5.0) == copper(past_latitude=60.0) == pytest.approx(0.25)
    assert copper(precipitation_mm=2000.0) == pytest.approx(1.0)


def test_old_rifts_keep_their_copper_and_lead_where_the_ground_has_stayed_low():
    old_rift = dict(reached=False, craton_margin_km=0.0, fossil_rift_dist_km=0.0)
    low, risen = (minerals.deposit_scores(**belt([100.0], uplift=u, **old_rift))
                  for u in (2.0, 40.0))
    for name in ("sediment_copper", "rift_lead"):
        assert low[name][0] == pytest.approx(1.0) and risen[name][0] == 0.0, name


# --------------------------------------------------------------------------------------
# Lead in sediment, flint, coal and bog iron
# --------------------------------------------------------------------------------------


def at(name, **kw):
    """One type's score on one quiet cell far from any boundary."""
    return minerals.deposit_scores(**belt([100.0], **{"uplift": 0.0, "reached": False, **kw}
                                          ))[name][0]


def test_rift_lead_reaches_twice_as_far_as_rift_copper():
    s = minerals.deposit_scores(**belt(OUT_KM, closing=False, craton_margin_km=0.0))
    reach = lambda name: OUT_KM[np.flatnonzero(s[name] > np.exp(-1.0))[-1]]
    assert reach("rift_lead") == pytest.approx(2.0 * reach("sediment_copper"), abs=0.02)


def test_rift_lead_wants_a_craton_edge_and_old_salts():
    where = dict(fossil_rift_dist_km=0.0)
    best = at("rift_lead", craton_margin_km=0.0, **where)
    assert best > 0.3
    assert at("rift_lead", craton_margin_km=1e3, **where) == pytest.approx(0.15 * best)
    assert at("rift_lead", craton_margin_km=0.0, past_latitude=60.0, **where) == pytest.approx(
        0.5 * best)


def test_margin_lead_needs_a_craton_edge_sediment_and_mostly_old_salts():
    """Every giant sediment-hosted deposit is within 200 km of thick lithosphere, and over
    85% of the younger clastic ores formed where evaporation is high. Without these it
    outlined every passive coast of the world."""
    where = dict(passive_coast_km=0.0, rock=lithology.CLASTIC)
    best = at("margin_lead", craton_margin_km=0.0, **where)
    assert best == pytest.approx(0.35)
    assert at("margin_lead", craton_margin_km=1e3, **where) == pytest.approx(0.0, abs=1e-12)
    assert at("margin_lead", craton_margin_km=0.0, past_latitude=60.0, **where) \
        == pytest.approx(0.15 * best)
    assert at("margin_lead", craton_margin_km=0.0, **dict(where, rock=lithology.BASIN_FILL)) \
        == pytest.approx(best)
    for rock in (lithology.GRANITE, lithology.CARBONATE, lithology.SHIELD):
        assert at("margin_lead", craton_margin_km=0.0, **dict(where, rock=rock)) == 0.0


def test_margin_lead_lies_within_200_km_of_a_passive_coast():
    reach_km = 200.0 / (6371.0 / R_WORLD_KM)
    shore, inland, far = (at("margin_lead", craton_margin_km=0.0, passive_coast_km=km,
                             rock=lithology.CLASTIC)
                          for km in (0.0, reach_km, 1e30))
    assert shore == pytest.approx(0.35) and far == 0.0
    assert inland == pytest.approx(0.35 * np.exp(-1.0))


TROUGH_KM = 2.5 * plates.PlateParams().orogen_decay_km


@pytest.mark.parametrize("trough", [dict(foreland=1.0),
                                    dict(fossil_belt_dist_km=TROUGH_KM)])
def test_limestone_lead_needs_limestone_in_a_foreland_present_or_old(trough):
    assert at("carbonate_lead", rock=lithology.CARBONATE, **trough) == pytest.approx(1.0)
    assert at("carbonate_lead", rock=lithology.CARBONATE) == 0.0
    assert at("carbonate_lead", rock=lithology.CLASTIC, **trough) == 0.0


def test_flint_is_the_low_limestone():
    assert at("flint", low_limestone=0.7) == pytest.approx(0.7)
    assert at("flint") == 0.0


WET = dict(past_latitude=5.0, old_latitude=5.0)


@pytest.mark.parametrize("basin, score", [
    (dict(foreland=1.0), 1.0), (dict(fossil_rift_dist_km=0.0), 1.0),
    (dict(fossil_belt_dist_km=TROUGH_KM), 1.0), (dict(drowned=True), 0.6), (dict(), 0.0)])
def test_coal_lies_in_sediment_that_sank(basin, score):
    assert at("coal", rock=lithology.CLASTIC, **WET, **basin) == pytest.approx(score)
    assert at("coal", rock=lithology.BASIN_FILL, **WET, **basin) == pytest.approx(score)
    assert at("coal", rock=lithology.GRANITE, **WET, **basin) == 0.0


@pytest.mark.parametrize("latitude, score", [
    (0.0, 1.0), (8.0, 1.0), (15.0, 0.0), (-25.0, 0.0), (40.0, 0.0), (-50.0, 1.0),
    (65.0, 1.0), (75.0, 0.0), (90.0, 0.0)])
def test_coal_formed_only_where_it_was_wet_then(latitude, score):
    bed = dict(rock=lithology.CLASTIC, foreland=1.0)
    assert at("coal", past_latitude=latitude, **bed) == pytest.approx(score)
    assert at("coal", past_latitude=latitude, precipitation_mm=50.0, **bed
              ) == pytest.approx(score)


def test_coal_in_an_old_belt_answers_to_an_older_latitude():
    coal = lambda then, long_ago, **basin: at("coal", rock=lithology.CLASTIC,
                                              past_latitude=then, old_latitude=long_ago, **basin)
    old_belt = dict(fossil_belt_dist_km=TROUGH_KM)
    assert coal(25.0, 5.0, **old_belt) == pytest.approx(1.0) and coal(5.0, 25.0, **old_belt) == 0.0
    assert coal(25.0, 5.0, foreland=1.0) == 0.0 and coal(5.0, 25.0, foreland=1.0) == 1.0


def test_coal_is_gone_from_a_rift_or_plain_that_has_risen():
    for basin in (dict(fossil_rift_dist_km=0.0), dict(drowned=True)):
        assert at("coal", rock=lithology.CLASTIC, uplift=12.0, **WET, **basin) == 0.0


@pytest.mark.parametrize("celsius, score", [
    (-2.0, 0.0), (0.5, 0.5), (3.0, 1.0), (18.0, 1.0), (21.0, 0.5), (24.0, 0.0)])
def test_bog_iron_is_wet_ground_in_a_cool_climate(celsius, score):
    assert at("bog_iron", wetland=True, temperature_c=celsius) == pytest.approx(score)
    assert at("bog_iron", wetland=False, temperature_c=celsius) == 0.0


@pytest.mark.parametrize("off", [dict(continental=False), dict(land=False)])
def test_no_sedimentary_type_scores_off_continental_land(off):
    everything = dict(foreland=1.0, wetland=True, drowned=True, low_limestone=1.0,
                      passive_coast_km=0.0, fossil_rift_dist_km=0.0, temperature_c=10.0,
                      craton_margin_km=0.0, **WET)
    for name, rock in (("carbonate_lead", lithology.CARBONATE), ("flint", lithology.CARBONATE),
                       ("coal", lithology.CLASTIC), ("margin_lead", lithology.CLASTIC),
                       ("rift_lead", lithology.CLASTIC), ("bog_iron", lithology.CLASTIC)):
        assert at(name, rock=rock, **everything) > 0.0, name
        assert at(name, rock=rock, **everything, **off) == 0.0, name
    assert at("nitrate", precipitation_mm=1.0) > 0.0
    assert at("nitrate", precipitation_mm=1.0, **off) == 0.0


@pytest.mark.parametrize("mm, score", [(0.0, 1.0), (3.0, 1.0), (9.0, 0.5), (15.0, 0.0),
                                       (300.0, 0.0)])
def test_nitrate_needs_ground_almost_without_rain(mm, score):
    """Its signature is lost above about 15 mm a year, and the mined districts get under 3."""
    assert at("nitrate", precipitation_mm=mm) == pytest.approx(score)


@pytest.mark.parametrize("where", [dict(glacier=True), dict(lake=True), dict(river=True)])
def test_nitrate_is_not_on_ice_lakes_or_rivers(where):
    assert at("nitrate", precipitation_mm=1.0, **where) == 0.0


def test_nitrate_keeps_a_share_in_cold_deserts_and_washes_off_rising_ground():
    dry = dict(precipitation_mm=1.0)
    assert at("nitrate", temperature_c=5.0, **dry) == pytest.approx(1.0)
    assert at("nitrate", temperature_c=4.9, **dry) == pytest.approx(0.3)
    assert at("nitrate", uplift=50.0, **dry) == pytest.approx(0.25)


def test_low_limestone_is_full_on_its_lowest_30_percent_and_gone_from_its_top_tenth(world):
    g, _ = world
    z = np.arange(g.cell_count, dtype=np.float32)
    rock = np.where(z % 2 == 0, lithology.CARBONATE, lithology.CLASTIC)
    low = minerals.low_limestone(g, z, rock)
    on = rock == lithology.CARBONATE
    share = lambda m: g.area[on & m].sum() / g.area[on].sum()
    assert np.all(low[~on] == 0.0) and np.all(np.diff(low[on]) <= 0)
    assert share(low == 1.0) == pytest.approx(0.3, abs=1e-3)
    assert share(low == 0.0) == pytest.approx(0.1, abs=1e-3)


def test_a_world_without_limestone_or_with_it_all_at_one_height(world):
    g, _ = world
    flat = np.zeros(g.cell_count, dtype=np.float32)
    assert not minerals.low_limestone(g, flat, np.full(g.cell_count, lithology.CLASTIC)).any()
    assert (minerals.low_limestone(g, flat, np.full(g.cell_count, lithology.CARBONATE)) == 1).all()


def test_the_drowned_plain_is_the_fifth_of_the_land_a_rising_sea_reaches_first(world):
    """Low ground behind higher ground stays dry until the sea tops what is in front."""
    g, _ = world
    north = g.xyz[:, 2]
    land = north > 0.0
    # Ground rises to a ridge at 30 degrees and falls again behind it.
    z = np.where(land, 1000.0 * np.where(north < 0.5, north, 1.0 - north), -50.0)
    drowned = minerals.drowned_plain(g, z.astype(np.float32), land)
    assert g.area[drowned].sum() / g.area[land].sum() == pytest.approx(0.2, abs=5e-3)
    assert not drowned[~land].any() and north[drowned].max() < 0.5


def test_the_craton_term_fades_over_twice_the_margin_length():
    """200 km on Earth, which is 2.04 km on this world."""
    reach_km = 200.0 / (6371.0 / R_WORLD_KM)
    s = minerals.deposit_scores(**belt([0.0, 0.0], closing=False,
                                       craton_margin_km=[reach_km, 20 * reach_km]))
    one_length_off, far = s["sediment_copper"]
    assert one_length_off == pytest.approx(0.15 + 0.85 * np.exp(-1.0), rel=1e-3)
    assert far == pytest.approx(0.15)


@pytest.mark.parametrize("off", [dict(continental=False), dict(land=False)])
def test_nothing_scores_off_continental_land(off):
    world = belt([0.0, ARC_KM], craton_margin_km=0.0, iron_formation=True, **off)
    for closing in (True, False):
        world["boundary_stress"] = np.abs(world["boundary_stress"]) * (1 if closing else -1)
        for name, score in minerals.deposit_scores(**world).items():
            assert np.all(score == 0.0), f"{name} scored with {off}"


@pytest.mark.parametrize("off", [dict(reached=False), dict(speed=0.0)])
def test_plate_types_need_a_boundary_in_reach_and_motion_on_it(off):
    for closing in (True, False):
        s = minerals.deposit_scores(**belt([0.0, ARC_KM], closing=closing, **off))
        for name in ("porphyry", "epithermal_hs", "epithermal_ls", "iocg", "kiruna_iron",
                     "orogenic_gold", "sediment_copper"):
            assert np.all(s[name] == 0.0), f"{name} scored with {off}"


RESOURCES = ("copper", "iron", "gold", "silver", "tin", "lead", "mercury", "flint",
             "nitrate", "coal")


@pytest.mark.parametrize("name, types", [
    ("copper", {"supergene_copper", "sediment_copper", "seafloor_copper", "porphyry", "iocg"}),
    ("gold", {"placer_gold", "orogenic_gold", "epithermal_ls", "epithermal_hs"}),
    ("iron", {"bog_iron", "enriched_iron", "kiruna_iron", "bif_iron", "channel_iron"}),
    ("tin", {"tin_granite", "placer_tin"}),
    ("lead", {"vein_lead", "carbonate_lead", "margin_lead", "rift_lead"}),
    ("mercury", {"hot_spring_mercury", "silica_carbonate_mercury"}),
    ("flint", {"flint"}), ("nitrate", {"nitrate"}), ("coal", {"coal"})])
def test_each_resource_takes_the_types_hand_miners_worked(name, types):
    """Gold has lost porphyry and iron oxide ore: 0.1 g/t is not worth crushing by hand."""
    assert set(getattr(minerals.MineralParams(), name)) == types


def test_every_resource_but_flint_and_nitrate_has_an_amount():
    """Nothing was found for how much flint or nitrate was dug before industry."""
    amount = minerals.MineralParams().amount
    assert set(amount) == set(RESOURCES) - {"flint", "nitrate"}
    assert all(v > 0.0 for v in amount.values())


def test_amounts_turn_output_into_a_factor_on_a_field():
    """Summed over a world's land, field times factor gives the output it was set from."""
    assert minerals.amounts_for_output({"gold": 0.002, "lead": 0.5},
                                       {"gold": 18.0, "lead": 1e5}) == pytest.approx(
        {"gold": 9000.0, "lead": 2e5})


def test_resources_are_the_weighted_sum_of_the_deposit_types():
    world = belt([0.0, 0.4, ARC_KM, FAR_KM], speed=60.0, slip=30.0)
    p = minerals.MineralParams()
    s = minerals.deposit_scores(**world)
    r = minerals.resources(s)
    assert set(r) == set(RESOURCES)
    for name in RESOURCES:
        weights = getattr(p, name)
        assert np.allclose(r[name], sum(w * s[t] for t, w in weights.items()))
        assert r[name].dtype == np.float32
        assert sum(weights.values()) <= 1.0 + 1e-9, "a field could exceed 1"


@pytest.fixture(scope="module")
def world():
    g = build_goldberg(72)
    return g, stage1.generate_crust_tectonic(g, seed=1)


def archived(world):
    """The archive's fields for a Stage 1 world, under one mild climate everywhere: 300 mm
    and 20 C. Stage 1 has no climate of its own, and these tests are about the plates and
    cratons. Rivers are routed on its uneroded surface and drawn wherever 20 cells drain, and
    the ground beside them is wetland."""
    g, c = world
    pl = c.plates
    fr = flow.route(c.elevation, g.neighbours, g.arc_dist, g.area, ~c.land_mask)
    river = c.land_mask & (fr.acc > 20 * np.median(g.area))
    return dict(
        elevation=c.elevation, margin_class=plates.classify_margins(g, c.land_mask, pl),
        foreland=c.foreland, wetland=river, glacier=np.zeros(g.cell_count, dtype=bool),
        lake_mask=np.zeros(g.cell_count, dtype=bool),
        flow_receiver=fr.rec, slope=fr.slope, river_width_m=river.astype(np.float32),
        land_mask=c.land_mask, is_continental=c.is_continental,
        rock=np.where(c.land_mask, lithology.build(g, c, c.fossil, seed=1), lithology.WATER),
        plate_id=pl.plate_id, boundary_type=pl.boundary_type,
        boundary_stress=pl.boundary_stress, boundary_speed=pl.boundary_speed,
        boundary_slip=pl.boundary_slip, boundary_dist_km=pl.boundary_dist_km,
        nearest_boundary=pl.nearest_boundary, uplift=c.uplift,
        precipitation_mm=np.full(g.cell_count, 300.0, dtype=np.float32),
        temperature_c=np.full(g.cell_count, 20.0, dtype=np.float32),
        subduction=c.convergence.subduction, overriding_plate=c.convergence.overriding,
        plate_advance=plates.plate_advance(g, pl), craton=c.fossil.craton,
        fossil_belt_dist_km=c.fossil.belt_dist_km, fossil_subduction=c.fossil.subduction,
        fossil_overriding=c.fossil.overriding, fossil_rift_dist_km=c.fossil.rift_dist_km)


@pytest.fixture(scope="module")
def scores(world):
    return minerals.score_world(world[0], 1, archived(world), plates.PlateParams())


def test_invented_cratons_take_their_set_share_of_continental_crust(world):
    g, c = world
    p = minerals.MineralParams()
    inv = minerals.invent_cratons(g, 1, c.is_continental)
    craton, iron = inv["craton"], inv["iron_formation"]
    assert not craton[~c.is_continental].any(), "a craton on oceanic crust"
    share = g.area[craton].sum() / g.area[c.is_continental].sum()
    assert share == pytest.approx(p.craton_fraction, abs=0.02)
    assert not iron[~craton].any(), "iron formation outside a craton"
    assert g.area[iron].sum() / g.area[craton].sum() == pytest.approx(
        p.iron_formation_fraction, abs=0.02)


def test_craton_margin_distance_is_zero_on_the_margin_and_grows_either_side(world):
    g, c = world
    inv = minerals.invent_cratons(g, 1, c.is_continental)
    craton, d = inv["craton"], inv["craton_margin_km"]
    on_margin = np.zeros(g.cell_count, dtype=bool)
    for s in range(g.neighbours.shape[1]):
        j = g.neighbours[:, s]
        ok = j >= 0
        on_margin[ok] |= craton[ok] != craton[j[ok]]
    assert on_margin.any()
    assert np.all(d[on_margin] == 0.0) and d[~on_margin].min() > 0.0
    # Both sides: the margin band reaches into the craton and out of it.
    spacing = float(np.median(g.arc_dist[g.neighbours >= 0]))
    near = (d > 0) & (d < 3 * spacing)
    assert (near & craton).any() and (near & ~craton).any()


def test_cratons_are_fixed_by_the_seed_and_drawn_apart_from_the_crust(world):
    g, c = world
    a = minerals.invent_cratons(g, 1, c.is_continental)
    b = minerals.invent_cratons(g, 1, c.is_continental)
    other = minerals.invent_cratons(g, 2, c.is_continental)
    assert np.array_equal(a["craton"], b["craton"])
    assert not np.array_equal(a["craton"], other["craton"])


def test_a_generated_world_has_every_resource(world, scores):
    g, c = world
    r = minerals.resources(scores)
    for name, field in r.items():
        assert field.shape == (g.cell_count,)
        assert np.isfinite(field).all() and field.min() >= 0.0 and field.max() <= 1.0
        assert np.all(field[~c.land_mask] == 0.0), f"{name} scored at sea"
        # Present, not merely non-zero. How high a field peaks is set by the tuned weights
        # and by which types this fixture's flat 300 mm climate lets score, so the bar is
        # deliberately low: it is here to catch a resource going missing.
        # Nowhere in that climate is dry enough for nitrate.
        assert (field.max() > 0.05) == (name != "nitrate"), f"no {name} anywhere"


def test_every_type_turns_up_on_a_generated_world_and_only_on_its_land(world, scores):
    g, c = world
    assert {"tin_granite", "placer_tin", "vein_lead", "hot_spring_mercury",
            "silica_carbonate_mercury", "seafloor_copper", "rift_lead", "margin_lead",
            "carbonate_lead", "flint", "coal", "bog_iron", "nitrate"} <= set(scores)
    for name, score in scores.items():
        assert score.dtype == np.float32 and np.isfinite(score).all(), name
        assert score.min() == 0.0 and score.max() <= 1.0, name
        # 300 mm of rain enriches no iron, so there is none for the rivers either.
        # Nor is it dry enough anywhere for nitrate.
        assert (score.max() > 0.0) == (name not in ("enriched_iron", "channel_iron",
                                                    "nitrate")), name
        assert np.all(score[~c.land_mask] == 0.0), f"{name} scored at sea"


def test_sedimentary_types_keep_to_their_rock_their_latitude_and_their_wetland(world, scores):
    g, c = world
    rock, wetland = (archived(world)[k] for k in ("rock", "wetland"))
    for name in ("flint", "carbonate_lead"):
        assert not scores[name][rock != lithology.CARBONATE].any(), name
    assert not scores["bog_iron"][~wetland].any()
    was = [np.abs(plates.paleolatitude(g.xyz, c.plates, age)) for age in (100.0, 300.0)]
    dry = np.logical_and.reduce([((a >= 15) & (a <= 40)) | (a >= 75) for a in was])
    assert dry.any() and not scores["coal"][dry].any()


def test_the_plates_can_be_handed_over_instead_of_drawn_again(world, scores):
    g, c = world
    again = minerals.score_world(g, 1, archived(world), plates.PlateParams(), drawn=c.plates)
    for name in scores:
        assert np.array_equal(again[name], scores[name]), name


def patches(g, mask):
    labels = np.empty(g.cell_count, dtype=np.int32)
    stage1.label_components(mask, np.ascontiguousarray(g.neighbours), labels,
                            np.empty(g.cell_count, dtype=np.int32))
    return labels


def test_four_provinces_hold_85_percent_of_the_tin(world, scores):
    """As four regions do on Earth (Lehmann 2021)."""
    g, c = world
    even = minerals.deposit_scores(**minerals.score_inputs(g, 1, archived(world),
                                                           plates.PlateParams()))["tin_granite"]
    factor = minerals.invent_tin_provinces(g, 1, even)
    rich = factor == 1.0
    assert np.unique(patches(g, rich)[rich]).size == 4
    assert np.allclose(scores["tin_granite"], even * factor)
    tin = g.area * scores["tin_granite"]
    assert tin[rich].sum() / tin.sum() == pytest.approx(0.85, abs=1e-3)
    # Dimmed elsewhere, not removed, and by the same factor everywhere.
    assert np.unique(factor).size == 2 and 0.0 < factor.min() < 0.1


def test_tin_provinces_are_fixed_by_the_seed(world, scores):
    g, _ = world
    a, b, other = (minerals.invent_tin_provinces(g, s, scores["tin_granite"])
                   for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, other)


def test_a_world_without_tin_has_no_tin_provinces(world):
    g, _ = world
    assert np.all(minerals.invent_tin_provinces(g, 1, np.zeros(g.cell_count)) == 1.0)


def test_old_belts_are_bent_and_patchy_but_fixed_by_the_seed(world):
    """A short old belt scored on distance alone was a perfect oval, ringed by veins."""
    g, _ = world
    p = minerals.MineralParams()
    source, strength = minerals.invent_old_belt_noise(g, 1)
    again, other = minerals.invent_old_belt_noise(g, 1), minerals.invent_old_belt_noise(g, 2)
    assert np.array_equal(source, again[0]) and np.array_equal(strength, again[1])
    assert not np.array_equal(strength, other[1])
    # Each cell reads its old belts from a point about the bend away, and its neighbours from
    # points beside that one: the belt bends, it does not shatter.
    km = lambda a, b: g.radius_km * np.arccos(np.clip((g.xyz[a] * g.xyz[b]).sum(1), -1, 1))
    bend_km = p.old_belt_bend_r * g.radius_km
    moved = km(np.arange(g.cell_count), source)
    assert 0.5 * bend_km < np.median(moved) < 2.0 * bend_km
    j = g.neighbours[:, 0]
    ok = j >= 0
    cell_km = np.median(g.arc_dist[g.neighbours >= 0])
    assert np.median(km(source[ok], source[j[ok]])) <= 1.5 * cell_km
    # Half strength on average, gone in places and full in others.
    assert strength.min() == 0.0 and strength.max() == 1.0
    assert np.average(strength, weights=g.area) == pytest.approx(0.5, abs=0.05)


def test_a_world_reads_its_old_belts_through_the_bend(world):
    g, _ = world
    saved = archived(world)
    inputs = minerals.score_inputs(g, 1, saved, plates.PlateParams())
    source, strength = minerals.invent_old_belt_noise(g, 1)
    for name in ("fossil_belt_dist_km", "fossil_subduction", "fossil_overriding",
                 "fossil_rift_dist_km"):
        assert np.array_equal(inputs[name], np.asarray(saved[name])[source]), name
    assert np.array_equal(inputs["old_strength"], strength)


def test_a_world_saved_before_the_newest_fields_scores_the_same(world, scores):
    """They are fixed by the seed, so they are drawn again."""
    g, _ = world
    older = archived(world)
    for name in ("plate_advance", "fossil_overriding", "fossil_rift_dist_km"):
        del older[name]
    again = minerals.score_world(g, 1, older, plates.PlateParams())
    for name in scores:
        assert np.array_equal(again[name], scores[name]), name


def test_a_seed_that_gives_other_plates_is_refused(world):
    """Past latitude is not archived: it needs the poles the plates turned about."""
    g, _ = world
    with pytest.raises(ValueError, match="plates"):
        minerals.score_world(g, 2, archived(world), plates.PlateParams())


def test_silver_comes_from_veins_lead_tin_and_copper_ore():
    """Its shares are past output by deposit type (Arribas et al. 2020), less what hand
    miners never worked. Porphyry copper is left out: its ore holds about 2 g/t."""
    assert set(minerals.MineralParams().silver) == {
        "epithermal_ls", "epithermal_hs", "vein_lead", "tin_granite", "margin_lead",
        "rift_lead", "carbonate_lead", "sediment_copper", "seafloor_copper"}


def test_weights_for_shares_make_each_type_carry_its_share_by_area():
    """A sim samples in proportion to score times AREA, so a weight is not a share. A type
    that scores over a great deal of ground outweighs one that scores on a few river
    reaches, whatever the two are weighted. A copper-gold ring drawn along every craton
    margin carried 67 to 72% of the copper at a weight of 0.07, and was removed for it.
    The weights that give each type its share are its share over the ground it covers."""
    mass = {"broad": 100.0, "belt": 10.0, "reach": 0.5}  # score summed over area
    shares = {"broad": 0.5, "belt": 0.3, "reach": 0.2}
    w = minerals.weights_for_shares(mass, shares)
    assert sum(w.values()) == pytest.approx(1.0)
    carried = {t: w[t] * mass[t] for t in w}
    total = sum(carried.values())
    for t in shares:
        assert carried[t] / total == pytest.approx(shares[t])
    # The thinnest type needs by far the largest weight to carry its share.
    assert w["reach"] > w["belt"] > w["broad"]


def test_resource_fields_ship_at_16_bits_with_their_amounts(tmp_path):
    """A byte left the weakest types a step or less of 255. Ten fields at two bytes."""
    g = build_goldberg(24)
    land = g.lat > 0
    score = np.linspace(0.0, 1.0, g.cell_count).astype(np.float32)
    ex = export.export_world(tmp_path, g, np.zeros(g.cell_count, np.float32), land, seed=1,
                             resources={"copper": score, "flint": score[::-1] * 0.5},
                             resource_amounts={"copper": 2.5, "flint": None})
    _, fields, meta = export.load_native(ex.files["native"], grid=g)
    for name in ("resource_copper", "resource_flint"):
        assert fields[name].dtype == np.uint16
    assert np.array_equal(fields["resource_copper"], np.round(score * 65535))
    assert fields["resource_flint"].max() == 32768
    assert ex.manifest["resources"] == {
        "copper": {"field": "field_resource_copper", "full_scale": 65535, "amount": 2.5},
        "flint": {"field": "field_resource_flint", "full_scale": 65535, "amount": None}}


# --------------------------------------------------------------------------------------
# Averaged over the boundaries near a cell (Earth size)
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def earth_world():
    import dataclasses

    from terrain import scale
    from terrain.grid import R_EARTH_KM

    e = scale.earth()
    pp = dataclasses.replace(e.plates, orogen_decay_km=3.0 * e.plates.orogen_decay_km,
                             arc_width_km=3.0 * e.plates.arc_width_km)
    g = build_goldberg(96, radius_km=R_EARTH_KM)
    return g, pp, stage1.generate_crust_tectonic(g, e.crust, plate_params=pp, seed=3)


def _belts_both_ways(earth_world):
    g, pp, c = earth_world
    pl, cv = c.plates, c.convergence
    kw = dict(land_mask=c.land_mask, is_continental=c.is_continental,
              boundary_stress=pl.boundary_stress, boundary_speed=pl.boundary_speed,
              boundary_slip=pl.boundary_slip, boundary_dist_km=pl.boundary_dist_km,
              nearest_boundary=pl.nearest_boundary, uplift=c.uplift, radius_km=g.radius_km,
              plate_params=pp, boundary_type=pl.boundary_type, subduction=cv.subduction,
              overriding=cv.overriding, plate_advance=plates.plate_advance(g, pl, pp))
    near = minerals.nearby(g, pl, cv.subduction, cv.overriding, pp, 3,
                           cells=c.land_mask & c.is_continental)
    return minerals.belts(**kw), minerals.belts(**kw, nearby=near)


def test_averaged_belts_stay_in_range(earth_world):
    _, averaged = _belts_both_ways(earth_world)
    for name in ("arc", "axis", "rift", "wide_rift", "fore_arc", "back_arc", "vein", "fault",
                 "stretch", "collision", "slip_share"):
        v = getattr(averaged, name)
        assert np.isfinite(v).all() and v.min() >= 0.0 and v.max() <= 1.0 + 1e-6, name


def test_averaged_belts_do_not_step_where_the_nearest_boundary_cell_jumps(earth_world):
    """The wedge lines: neighbours whose nearest boundary cells lie far apart. Read off one
    cell, the axis and the stretch of an arc stepped there several to a hundred times as far
    as between other neighbours; three Earth-size worlds showed it in seven minerals."""
    g, _, c = earth_world
    nearest, averaged = _belts_both_ways(earth_world)
    src = c.plates.nearest_boundary
    i = np.repeat(np.arange(g.cell_count), 6)
    j = g.neighbours.ravel()
    i, j = i[j >= 0], j[j >= 0]
    at = g.xyz[np.maximum(src, 0)]
    spacing = np.mean(g.arc_dist[g.neighbours >= 0]) / g.radius_km
    gap = np.linalg.norm(at[i] - at[j], axis=1) / spacing
    on = c.land_mask & c.is_continental & (src >= 0)
    same = on[i] & on[j] & (c.plates.plate_id[i] == c.plates.plate_id[j])
    wedge, calm = same & (gap > 10), same & (gap < 2)
    assert wedge.sum() > 500

    def ratio(v):
        step = np.abs(v[i] - v[j])
        return step[wedge].mean() / step[calm].mean()

    for name in ("axis", "back_arc", "stretch"):
        assert ratio(getattr(nearest, name)) > 1.0, name
        assert ratio(getattr(averaged, name)) < 1.0, name
