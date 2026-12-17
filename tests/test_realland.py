"""True land shares measured on a real elevation tile -- tested on made-up land.

Every tile here is a 3-arcsecond (~90 m) raster at 45 N built from a formula, so the answer
for each hexagon is known from the geometry: where the floor is, how steep each slope is.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_realland.py -q
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import realland  # noqa: E402
from terrain.dem import _haversine_km  # noqa: E402
from terrain.grid import R_EARTH_KM  # noqa: E402

PX_DEG = 1.0 / 1200.0  # 3 arcseconds
LAT_N, LAT_S = 45.4, 45.0
LON_W, LON_E = 10.0, 10.5
LON_AXIS = 10.28          # off the hexagon edges, so the river crosses hexagons
HEX_KM = 9.81


def _tile():
    """Row and column centres of the test window, north to south and west to east."""
    lat = LAT_N - (np.arange(round((LAT_N - LAT_S) / PX_DEG)) + 0.5) * PX_DEG
    lon = LON_W + (np.arange(round((LON_E - LON_W) / PX_DEG)) + 0.5) * PX_DEG
    return lat, lon


def _xy_m(lat, lon):
    """Metres east of the valley axis and north of the southern edge, per pixel (H, W)."""
    la = np.radians(lat)[:, None]
    x = R_EARTH_KM * 1000.0 * np.radians(lon[None, :] - LON_AXIS) * np.cos(la)
    y = R_EARTH_KM * 1000.0 * (la - np.radians(LAT_S)) * np.ones_like(x)
    return x, y


def _axis_reach(upstream_km2, flow_m3s):
    line = np.array([[LON_AXIS, LAT_N], [LON_AXIS, LAT_S]])
    return [(line, upstream_km2, flow_m3s)]


def _expected_share(layout, cut, mask):
    """Share of each cut hexagon's pixels where `mask` holds."""
    lab = layout.label.ravel()
    inside = lab >= 0
    n = np.bincount(lab[inside], minlength=len(layout.lat))
    m = np.bincount(lab[inside], weights=mask.ravel()[inside].astype(float), minlength=len(layout.lat))
    return m[cut.hex] / n[cut.hex]


def test_floor_reach_m_grows_as_area_to_the_0_3():
    h = realland.floor_reach_m(np.array([1_000.0, 10_000.0]))
    assert h[1] / h[0] == pytest.approx(10.0 ** 0.3)
    assert 1.0 < h[0] < 20.0


def test_a_flat_bottomed_valley_is_measured():
    """2 km floor between 20 degree walls: floor share within 10%."""
    lat, lon = _tile()
    x, y = _xy_m(lat, lon)
    ax = np.abs(x)
    base = 100.0 + 0.0001 * y                     # the valley falls gently south
    wall_m = 300.0
    wall_w = wall_m / np.tan(np.radians(20.0))
    z = np.where(ax <= 1000.0, base + 0.002 * ax,  # floor tilts 0.1 degrees to the river
                 np.where(ax <= 1000.0 + wall_w,
                          base + 2.0 + (ax - 1000.0) * np.tan(np.radians(20.0)),
                          base + 2.0 + wall_m + 0.002 * (ax - 1000.0 - wall_w)))

    cut = realland.cut_tile(z, lat, lon, _axis_reach(5_000.0, 50.0), hex_km=HEX_KM)
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)
    want = _expected_share(layout, cut, ax <= 1000.0)

    on = want > 0.05
    assert on.sum() >= 3
    np.testing.assert_allclose(cut.floor[on], want[on], rtol=0.10)
    assert np.all(cut.floor[~on] <= want[~on] + 0.01)
    # The walls are steep, the plateau beyond is gentle, and the kinds add up.
    np.testing.assert_allclose(cut.floor + cut.gentle + cut.steep, 1.0, atol=1e-9)
    wall = (ax > 1000.0) & (ax <= 1000.0 + wall_w)
    np.testing.assert_allclose(cut.steep[on], _expected_share(layout, cut, wall)[on], atol=0.03)


def test_a_river_from_outside_the_tile_keeps_its_size():
    """Flow comes from the reach, not from the tile's area -- and so does the floor."""
    lat, lon = _tile()
    x, y = _xy_m(lat, lon)
    ax = np.abs(x)
    base = 100.0 + 0.0001 * y
    bank = 0.005                                  # 0.3 degree banks
    z = np.where(ax <= 5000.0, base + bank * ax,
                 base + bank * 5000.0 + (ax - 5000.0) * np.tan(np.radians(15.0)))

    big_km2, flow = 50_000.0, 500.0               # far more than the ~1,750 km^2 tile
    cut = realland.cut_tile(z, lat, lon, _axis_reach(big_km2, flow), hex_km=HEX_KM)
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)

    crossed = (_expected_share(layout, cut, x < 0) > 0) & (_expected_share(layout, cut, x > 0) > 0)
    assert crossed.sum() >= 3
    assert np.all(cut.flow_m3s[crossed] == flow)
    assert np.all(cut.flow_m3s[~crossed] == 0.0)

    reach_m = float(realland.floor_reach_m(big_km2))
    want = _expected_share(layout, cut, ax <= reach_m / bank)
    on = want > 0.05
    np.testing.assert_allclose(cut.floor[on], want[on], rtol=0.10)
    # The tile's own area would give a floor less than half as wide.
    small = _expected_share(layout, cut, ax <= float(realland.floor_reach_m(1_750.0)) / bank)
    assert np.all(cut.floor[on] > 1.5 * small[on])


@pytest.mark.parametrize("degrees, kind", [(8.2, "gentle"), (8.8, "steep"), (1.0, "gentle")])
def test_slope_splits_gentle_from_steep_at_8_5_degrees(degrees, kind):
    lat, lon = _tile()
    _, y = _xy_m(lat, lon)
    z = 50.0 + np.tan(np.radians(degrees)) * y    # a plane rising north, no river
    cut = realland.cut_tile(z, lat, lon, [], hex_km=HEX_KM)

    assert len(cut.z) >= 3
    np.testing.assert_allclose(getattr(cut, kind), 1.0)
    np.testing.assert_allclose(cut.floor, 0.0)
    np.testing.assert_allclose(cut.floor + cut.gentle + cut.steep, 1.0)


def test_only_whole_hexagons_count():
    lat, lon = _tile()
    _, y = _xy_m(lat, lon)
    z = 50.0 + 0.01 * y
    cut = realland.cut_tile(z, lat, lon, [], hex_km=HEX_KM)
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)

    # Pixel area summed over each hexagon, against a regular hexagon 9.81 km across.
    px_km2 = ((R_EARTH_KM * np.radians(PX_DEG)) ** 2 * np.cos(np.radians(lat)))[:, None] \
        * np.ones((1, len(lon)))
    lab = layout.label.ravel()
    ok = lab >= 0
    got_km2 = np.bincount(lab[ok], weights=px_km2.ravel()[ok], minlength=len(layout.lat))
    full_km2 = np.sqrt(3.0) / 2.0 * HEX_KM ** 2

    assert len(cut.z) >= 4
    np.testing.assert_allclose(got_km2[cut.hex], full_km2, rtol=0.02)
    cut_off = got_km2 < 0.9 * full_km2
    assert np.any(cut_off & (got_km2 > 0))
    assert not np.any(np.isin(np.flatnonzero(cut_off), cut.hex))
    # Neighbouring centres sit 9.81 km apart.
    la, lo = layout.lat[cut.hex], layout.lon[cut.hex]
    d = _haversine_km(la[:, None], lo[:, None], la[None, :], lo[None, :])
    nearest = np.sort(d, axis=1)[:, 1]
    np.testing.assert_allclose(nearest, HEX_KM, rtol=0.01)


def test_sea_and_missing_heights_are_left_out():
    """Hexagons over 5% sea or missing are dropped; one under 5% stays."""
    lat, lon = _tile()
    _, y = _xy_m(lat, lon)
    z = 50.0 + 0.02 * y
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)
    whole = np.flatnonzero(layout.whole)
    assert len(whole) >= 3
    a, b, c = whole[:3]

    def first(hexagon, share):
        rows, cols = np.nonzero(layout.label == hexagon)
        k = int(share * len(rows))
        return rows[:k], cols[:k]

    z[first(a, 0.10)] = 0.0       # sea
    z[first(b, 0.10)] = np.nan    # missing
    z[first(c, 0.03)] = np.nan    # missing, but few

    cut = realland.cut_tile(z, lat, lon, [], hex_km=HEX_KM)
    assert a not in cut.hex
    assert b not in cut.hex
    assert c in cut.hex
    assert set(cut.hex) == set(whole) - {a, b}
    assert np.all(np.isfinite(cut.z))
    assert np.all(np.isfinite(cut.inside_spread_m))
    np.testing.assert_allclose(cut.floor + cut.gentle + cut.steep, 1.0)


@pytest.mark.parametrize("bank_deg, is_floor", [(1.5, True), (2.5, False)])
def test_floor_is_no_steeper_than_2_degrees(bank_deg, is_floor):
    """Banks low enough above a great river are floor only up to 2 degrees."""
    lat, lon = _tile()
    x, y = _xy_m(lat, lon)
    z = 100.0 + 0.0001 * y + np.tan(np.radians(bank_deg)) * np.abs(x)
    huge_km2 = 1_000_000.0                        # allowance ~40 m: both banks qualify by height
    cut = realland.cut_tile(z, lat, lon, _axis_reach(huge_km2, 5_000.0), hex_km=HEX_KM)
    crossed = cut.flow_m3s > 0
    assert crossed.sum() >= 3
    if is_floor:
        assert np.all(cut.floor[crossed] > 0.1)
    else:
        assert np.all(cut.floor < 0.03)          # only the 90 m bottom of the V


def test_a_small_stream_on_a_great_river_plain_is_judged_by_the_great_river():
    """Ground draining to a side stream counts as floor when it lies within the great river's
    reach, downstream, even though it is far above the side stream's own small reach."""
    lat, lon = _tile()
    x, y = _xy_m(lat, lon)
    ys = 0.5 * (y.min() + y.max())
    # A plain tilting south along the great river. West of it, ground falls 0.4% to a side
    # stream at ys that runs east 0.1% into the great river; east of it, a plain falls 0.1%.
    z = 100.0 + 0.0003 * y + 0.001 * np.abs(x) + np.where(x < 0, 0.004 * np.abs(y - ys), 0.0)
    lat_s = LAT_S + np.degrees(ys / (R_EARTH_KM * 1000.0))
    side = np.array([[LON_W, lat_s], [LON_AXIS, lat_s]])
    great_km2, side_km2 = 1_000_000.0, 200.0
    reaches = _axis_reach(great_km2, 20_000.0) + [(side, side_km2, 2.0)]
    cut = realland.cut_tile(z, lat, lon, reaches, hex_km=HEX_KM)
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)

    reach = float(realland.floor_reach_m(great_km2))
    assert reach > 10.0 * float(realland.floor_reach_m(side_km2))
    junction = 100.0 + 0.0003 * ys
    want = _expected_share(layout, cut, (x < 0) & (z <= junction + reach))
    la = np.radians(cut.lat)
    hx = R_EARTH_KM * 1000.0 * np.radians(cut.lon - LON_AXIS) * np.cos(la)
    hy = R_EARTH_KM * 1000.0 * (la - np.radians(LAT_S))
    plain = (hx < -4000.0) & (np.abs(hy - ys) < 9000.0)     # beside the side stream, west
    assert plain.sum() >= 3
    assert np.all(want[plain] > 0.3)
    np.testing.assert_allclose(cut.floor[plain], want[plain], rtol=0.10)
    # The floor there belongs to a river of 1,000 km^2 or more.
    np.testing.assert_allclose(cut.floor_big[plain], cut.floor[plain])


def test_scattered_trees_on_a_floodplain_do_not_cut_its_floor():
    """The map is a surface model: a lone 90 m clump of trees 10 m tall makes its neighbours
    look 3 degrees steep. Floor's slope is taken over heights smoothed enough to ignore it."""
    lat, lon = _tile()
    x, y = _xy_m(lat, lon)
    ax = np.abs(x)
    base = 100.0 + 0.0001 * y
    bank = 0.005
    z = np.where(ax <= 5000.0, base + bank * ax,
                 base + bank * 5000.0 + (ax - 5000.0) * np.tan(np.radians(15.0)))
    trees = np.zeros(z.shape, bool)
    trees[::4, ::4] = True                       # one pixel in 16
    z = z + 10.0 * trees

    big_km2 = 50_000.0
    cut = realland.cut_tile(z, lat, lon, _axis_reach(big_km2, 500.0), hex_km=HEX_KM)
    layout = realland.hex_layout(lat, lon, hex_km=HEX_KM)
    reach_m = float(realland.floor_reach_m(big_km2))
    want = _expected_share(layout, cut, (ax <= reach_m / bank) & ~trees)
    on = want > 0.05
    assert on.sum() >= 3
    np.testing.assert_allclose(cut.floor[on], want[on], rtol=0.10)
