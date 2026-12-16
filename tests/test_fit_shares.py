"""Fitting the share rules to real land -- tested on made-up hexagons.

The fit is checked by making tiles from rules we choose and asking it to find them again;
the score by a two-hexagon example worked by hand. Nothing here reads the real maps.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_fit_shares.py -q
"""

import dataclasses
import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from terrain import shares  # noqa: E402
from terrain.grid import R_EARTH_KM  # noqa: E402
from terrain.realland import CutTile  # noqa: E402
from terrain.shares import ShareRules  # noqa: E402
import fit_shares  # noqa: E402

HEX_KM = 9.81


def _lattice(lat0, lon0, nq, nr):
    """Centres of an nq x nr block of pointy-topped hexagons, HEX_KM apart."""
    s = HEX_KM / math.sqrt(3.0)
    q, r = np.meshgrid(np.arange(nq), np.arange(nr), indexing="ij")
    q, r = q.ravel() - nq // 2, r.ravel() - nr // 2
    x = s * (math.sqrt(3.0) * q + math.sqrt(3.0) / 2.0 * r)
    y = s * 1.5 * r
    lat = lat0 + np.degrees(y / R_EARTH_KM)
    lon = lon0 + np.degrees(x / (R_EARTH_KM * np.cos(np.radians(lat))))
    return lat, lon, x, y


def _cut(z, spread, inside, floor, gentle, steep, flow, lat, lon):
    m = len(z)
    return CutTile(z=np.asarray(z, float), neighbour_spread_m=np.asarray(spread, float),
                   inside_spread_m=np.asarray(inside, float), floor=np.asarray(floor, float),
                   gentle=np.asarray(gentle, float), steep=np.asarray(steep, float),
                   flow_m3s=np.asarray(flow, float), lat=np.asarray(lat, float),
                   lon=np.asarray(lon, float), hex=np.arange(m, dtype=np.int32))


TRUE = ShareRules(width_km=0.35, width_power=0.5, confine_m=150.0, reach_m=6.0,
                  spread_gain=0.6, profile_power=2.2, steep_m=110.0, steep_power=1.4)


def _synthetic(seed, lat0, lon0, relief, valley_m_per_km=0.0):
    """A tile made by TRUE: small streams and one big river along the middle row.

    The land is smooth hills of the given relief or, with `valley_m_per_km`, a valley whose
    sides rise that much per km from the river, so the spill's height limit binds.
    """
    rng = np.random.default_rng(seed)
    lat, lon, x, y = _lattice(lat0, lon0, 14, 14)
    m = len(lat)
    if valley_m_per_km:
        z = 30.0 + valley_m_per_km * np.abs(y - y.mean()) + rng.uniform(0.0, relief, m)
    else:
        z = (relief * (1.2 + np.sin(x / 23.0 + seed) * np.cos(y / 31.0))
             + rng.uniform(0.0, 0.4 * relief, m) + 20.0)
    flow = np.exp(rng.normal(1.0, 1.6, m))
    big = np.abs(y - y.mean()) < 5.0                  # one row of hexagons: a large river
    flow[big] = rng.uniform(3_000.0, 30_000.0, big.sum())
    z[big] = np.minimum(z[big], 30.0 + rng.uniform(0.0, 5.0, big.sum()))
    tile = fit_shares.Tile(name=f"t{seed}", cut=_cut(z, np.zeros(m), np.zeros(m), np.zeros(m),
                                                    np.zeros(m), np.zeros(m), flow, lat, lon),
                           ranks=None)
    grid = fit_shares.hex_grid(tile.cut)
    spread = shares.neighbour_spread_m(z, grid.neighbours)
    tile.cut.neighbour_spread_m = spread
    pred = fit_shares.predict(TRUE, tile)
    tile.cut.floor, tile.cut.gentle, tile.cut.steep = pred["floor"], pred["gentle"], pred["steep"]
    tile.cut.inside_spread_m = pred["inside"]
    edges = np.linspace(0.0, 1.0, fit_shares.RANKS + 1)
    tile.ranks = np.tile(shares.profile_mean(edges[:-1], edges[1:], TRUE.profile_power), (m, 1))
    return tile


def _synthetic_tiles():
    return [_synthetic(1, 40.0, 10.0, 60.0), _synthetic(2, 46.0, 7.0, 600.0),
            _synthetic(3, 30.0, -90.0, 15.0), _synthetic(4, 27.0, 86.0, 1500.0),
            _synthetic(5, 3.0, -61.0, 20.0, valley_m_per_km=8.0),
            _synthetic(6, 24.0, 89.0, 20.0, valley_m_per_km=14.0)]


def test_the_fit_recovers_rules_that_made_the_data():
    tiles = _synthetic_tiles()
    assert any(t.cut.floor.max() > 0.99 for t in tiles)   # some floor spilled
    got = fit_shares.fit(tiles)
    for name in fit_shares.FITTED:
        want = getattr(TRUE, name)
        assert getattr(got, name) == pytest.approx(want, rel=0.10), name
    for name in ("rain_gain", "shore_km", "river_length", "reach_power"):
        assert getattr(got, name) == getattr(ShareRules(), name), name


def test_the_score_is_the_area_in_the_wrong_kind():
    # Two hexagons with no rivers, so no floor is predicted. spread_gain 1 and steep_m 100
    # make the predicted steep share 1 - exp(-inside / 100).
    lat, lon, _, _ = _lattice(45.0, 10.0, 2, 1)
    a = 100.0 * math.log(2.0)                 # predicted inside spread a: steep 0.5
    cut = _cut(z=[1_000.0, 1_000.0], spread=[a, 0.0], inside=[2.0 * a, 10.0],
               floor=[0.2, 0.0], gentle=[0.5, 0.6], steep=[0.3, 0.4], flow=[0.0, 0.0],
               lat=lat, lon=lon)
    rules = ShareRules(spread_gain=1.0, steep_m=100.0, steep_power=1.0)
    s = fit_shares.score(rules, [fit_shares.Tile("hand", cut, None)])
    # Hexagon 1: predicted (0, 0.5, 0.5) against (0.2, 0.5, 0.3): half of 0.4 = 0.2 wrong.
    # Hexagon 2: predicted (0, 1, 0) against (0, 0.6, 0.4): half of 0.8 = 0.4 wrong.
    assert s["wrong"] == pytest.approx(0.3)
    # Average mix (0.1, 0.55, 0.35): each hexagon is 0.1 wrong.
    assert s["mix_wrong"] == pytest.approx(0.1)
    # Inside spread a against 2a is 50% off; 0 against 10 is 100% off; the typical is 75%.
    assert s["spread_error"] == pytest.approx(0.75)
    # Total floor 0 against 0.4 hexagon-shares: all of it missing.
    assert s["floor_error"] == pytest.approx(-1.0)
    # A mix given from elsewhere is used as given.
    s2 = fit_shares.score(rules, [fit_shares.Tile("hand", cut, None)], mix=(0.0, 1.0, 0.0))
    # Hexagon 1: half of (0.2 + 0.5 + 0.3) = 0.5; hexagon 2: half of (0.4 + 0.4) = 0.4.
    assert s2["mix_wrong"] == pytest.approx(0.45)


def test_heights_average_to_90m_cells_at_their_centres():
    z = np.arange(36, dtype=np.float32).reshape(6, 6)
    z[0, 0] = np.nan
    lat = 41.0 - (np.arange(6) + 0.5) / 3600.0
    lon = -98.0 + (np.arange(6) + 0.5) / 3600.0
    z90, lat90, lon90 = fit_shares.average_3x3(z, lat, lon)
    assert z90.shape == (2, 2)
    assert z90[0, 1] == pytest.approx(np.mean([3, 4, 5, 9, 10, 11, 15, 16, 17]))
    assert np.isnan(z90[0, 0])                 # one missing pixel leaves the cell missing
    assert lat90 == pytest.approx(lat[[1, 4]])
    assert lon90 == pytest.approx(lon[[1, 4]])


def test_fitted_rules_come_from_the_json(tmp_path):
    want = dataclasses.replace(ShareRules(), width_km=0.123, steep_m=77.0)
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"rules": dataclasses.asdict(want), "fit_tiles": []}))
    assert ShareRules.fitted(path) == want


def test_the_committed_fit_names_its_tiles_and_scores():
    data = json.loads((ROOT / "terrain" / "share_rules.json").read_text())
    assert len(data["fit_tiles"]) == 8 and len(data["check_tiles"]) == 4
    assert set(data["scores"]) >= {"wrong", "mix_wrong", "spread_error", "floor_error"}
    got = ShareRules.fitted()
    assert dataclasses.asdict(got) == data["rules"]
    assert got.rain_gain == ShareRules().rain_gain and got.shore_km == ShareRules().shore_km
