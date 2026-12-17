"""Stage 7c: soil classes, first match wins.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import lithology, soil  # noqa: E402

PLAIN = dict(land=True, lake=False, ice=False, wetland=False, rock=lithology.CLASTIC,
             sediment_m=0.0, slope=0.01, temperature_c=12.0, precipitation_mm=800.0)


def _one(**changes):
    args = {k: np.array([v]) for k, v in {**PLAIN, **changes}.items()}
    return int(soil.classify(**args)[0])


@pytest.mark.parametrize("changes,expected", [
    # Each matches its own row and the next, so the order is what is being tested.
    (dict(ice=True, wetland=True), soil.NONE),
    (dict(lake=True, wetland=True), soil.NONE),
    (dict(land=False, wetland=True), soil.NONE),
    (dict(wetland=True, sediment_m=5.0), soil.PEAT),
    (dict(wetland=True, temperature_c=25.0, slope=0.3), soil.ALLUVIUM),
    (dict(sediment_m=5.0, slope=0.3), soil.ALLUVIUM),
    (dict(slope=0.3, rock=lithology.VOLCANIC), soil.THIN),
    (dict(rock=lithology.VOLCANIC, precipitation_mm=100.0), soil.VOLCANIC),
    (dict(precipitation_mm=100.0, rock=lithology.CARBONATE), soil.DESERT),
    (dict(rock=lithology.CARBONATE, temperature_c=25.0, precipitation_mm=2000.0),
     soil.CALCAREOUS),
    (dict(temperature_c=25.0, precipitation_mm=2000.0), soil.LATERITE),
    (dict(temperature_c=2.0), soil.PODZOL),
    (dict(), soil.LOAM),
])
def test_the_first_matching_rule_wins(changes, expected):
    got = _one(**changes)
    assert got == expected, f"{soil.NAMES[got]}, expected {soil.NAMES[expected]}"


def test_every_dry_land_cell_has_a_soil():
    rng = np.random.default_rng(0)
    n = 20_000
    land, lake, ice, wet = (rng.random(n) < q for q in (0.6, 0.05, 0.1, 0.1))
    s = soil.classify(land, lake, ice, wet, rng.integers(0, 9, n), rng.uniform(0, 4, n),
                      rng.uniform(0, 0.5, n), rng.uniform(-30, 32, n), rng.uniform(0, 3000, n))
    bare = ~land | lake | ice
    assert s.dtype == np.uint8
    assert (s[~bare] > 0).all() and (s[bare] == 0).all()
    assert set(soil.NAMES) == set(soil.COLOURS) == set(np.unique(s).tolist())


def test_steep_share_decides_thin_soil_when_given():
    """At Earth size a cell's slope is a 10 km average; the share of steep ground outside
    the floor says better whether soil stays. Half or more of it steep is THIN, whatever the
    slope."""
    n = 6
    steep = np.array([0.0, 0.49, 0.5, 0.9, 1.0, 0.2])
    slope = np.array([0.4, 0.4, 0.0, 0.01, 0.3, 0.0])        # steep cells, then gentle ones
    args = {k: np.full(n, v) for k, v in PLAIN.items()}
    args["slope"] = slope
    got = soil.classify(**args, steep_share=steep)
    assert got.tolist() == [soil.LOAM, soil.LOAM, soil.THIN, soil.THIN, soil.THIN, soil.LOAM]
    # Without it, slope decides as before.
    assert soil.classify(**args).tolist() == [soil.THIN, soil.THIN, soil.LOAM, soil.LOAM,
                                              soil.THIN, soil.LOAM]
    # The earlier rules still come first.
    args["sediment_m"] = np.full(n, 5.0)
    assert (soil.classify(**args, steep_share=steep) == soil.ALLUVIUM).all()


def test_a_cold_steep_cell_has_thin_soil():
    """A cell above the tree line is nearly all cold ground, so its `share_steep` is about 0.
    Its soil still reads how steep the ground outside the floor is, cold or not: the
    steep fraction before cold is taken out (`shares.steep_fraction`)."""
    from terrain import shares

    rules = shares.ShareRules.fitted()
    z, spread, f = np.array([3000.0]), np.array([900.0]), np.array([0.05])
    gentle, steep, cold = shares.split_dry_ground(z, spread, f, np.array([2.0]), rules)
    assert cold[0] > 0.9 and steep[0] < 0.01
    args = {k: np.full(1, v) for k, v in {**PLAIN, "temperature_c": -5.0}.items()}
    got = soil.classify(**args, steep_share=shares.steep_fraction(z, spread, rules))
    assert got[0] == soil.THIN, soil.NAMES[int(got[0])]
