"""True land shares measured on a real elevation tile.

This is the measuring side of fitting the share rules in `terrain/shares.py` (design Part 4,
"Fitting the rules to real land"). A real elevation window, already averaged to ~90 m, is
cut into hexagons the size of a model cell (9.81 km between centres), and each whole
hexagon says what it truly holds: how much is valley floor, gentle or steep ground, how
much its height varies inside it and against its neighbours, and how big a river crosses
it. A later step fits the model's rules, which only know cell-average heights and flow, to
these numbers.

How a 90 m cell is judged:

- **Floor** is ground no more than `floor_reach_m` above the channel it drains to and no
  steeper than 2 degrees. Channels are the mapped river reaches draining at least 83 km^2
  (one model cell of land), burned into the heights so the routing follows them. A cell
  that drains off the window or into the sea without meeting a channel has no floor.
- **Gentle** is other ground no steeper than 8.5 degrees (15%), **steep** the rest. Slope is
  the central-difference gradient over the 90 m cells.
- **Sea** is height exactly 0, which is how Copernicus GLO-30 marks the ocean. Land below
  sea level (the Caspian shore, the Dead Sea) stays land. **Missing** is NaN. A hexagon
  more than 5% sea or missing is dropped.

The tests run on made-up land; nothing here downloads anything.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit
from scipy import ndimage

from terrain import dem, flow, shares
from terrain.grid import R_EARTH_KM

MIN_REACH_KM2 = 83.0       # the smallest stream the model counts: one cell of land
BURN_RADIUS_M = 500.0
FLOOR_MAX_SLOPE_DEG = 2.0
STEEP_SLOPE_DEG = 8.5
MAX_BAD_SHARE = 0.05       # sea or missing

# h = a * A**0.3 with h in m and A in km^2. The 0.3 is Nardi et al. (2019), "GFPLAIN250m, a
# global high-resolution dataset of Earth's floodplains", Scientific Data 6, 180309,
# doi:10.1038/sdata.2018.309, eq. (1), h ∝ A^b with b = 0.30 and A the contributing area in
# km^2 (the method is stated fit for A > 1,000 km^2). ASSUMPTION: the paper writes the law
# as a proportionality and gives no value for `a`; neither it nor the GFPLAIN code README
# that could be reached states one. `a` is set so that A = 1,000 km^2 gives h = 5 m, the
# controller's fallback, to be revisited by the fit.
FLOOR_REACH_POWER = 0.30
FLOOR_REACH_A = 5.0 / 1_000.0 ** FLOOR_REACH_POWER   # 0.6295 m per km^0.6

# Axial neighbour steps of a pointy-topped hexagon lattice.
_AXIAL = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))


@dataclasses.dataclass
class HexLayout:
    """Every hexagon that touches the window, whole or not."""
    label: np.ndarray   # (H, W) i32, the hexagon each pixel lies in
    lat: np.ndarray     # (M,) f64 degrees, hexagon centres
    lon: np.ndarray     # (M,) f64 degrees
    whole: np.ndarray   # (M,) bool, every corner inside the window
    nbr: np.ndarray     # (M, 6) i32, neighbouring hexagons in the layout, -1 if none


@dataclasses.dataclass
class CutTile:
    """One entry per whole hexagon kept (not over 5% sea or missing)."""
    z: np.ndarray                   # m, mean height, sea as 0
    neighbour_spread_m: np.ndarray  # m, SD of mean heights over it and its neighbours
    inside_spread_m: np.ndarray     # m, SD of the 90 m heights inside it
    floor: np.ndarray               # shares of its land, adding up to 1
    gentle: np.ndarray
    steep: np.ndarray
    flow_m3s: np.ndarray            # largest mapped reach discharge crossing it, 0 if none
    lat: np.ndarray                 # degrees, centre
    lon: np.ndarray
    hex: np.ndarray                 # i32, index into `hex_layout` of the same window


def floor_reach_m(upstream_km2) -> np.ndarray:
    """How far above its channel ground may lie and still be floor: h = a * A**0.3.

    A is the channel's upstream area in km^2, h in m. Exponent from Nardi et al. 2019
    (GFPLAIN250m, Sci. Data 6, 180309); `a` is an assumption, see FLOOR_REACH_A.
    """
    return FLOOR_REACH_A * np.asarray(upstream_km2, dtype=np.float64) ** FLOOR_REACH_POWER


def _spacing(lat, lon):
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if len(lat) < 2 or len(lon) < 2 or lat[1] >= lat[0] or lon[1] <= lon[0]:
        raise ValueError("rows must run north to south and columns west to east")
    return lat, lon, float(lat[0] - lat[1]), float(lon[1] - lon[0])


def hex_layout(lat, lon, hex_km=9.81) -> HexLayout:
    """Cut the window into regular pointy-topped hexagons, `hex_km` between centres.

    The plane is a local equal-distance one: north-south distance is arc length from the
    window's centre, east-west is arc length scaled by cos(latitude) of each pixel. Each
    pixel goes to the nearest centre, so the cells are the lattice's hexagons.
    """
    lat, lon, dlat, dlon = _spacing(lat, lon)
    lat0, lon0 = 0.5 * (lat[0] + lat[-1]), 0.5 * (lon[0] + lon[-1])
    s = hex_km / np.sqrt(3.0)                   # corner radius

    la = np.radians(lat)[:, None]
    x = R_EARTH_KM * np.radians(lon[None, :] - lon0) * np.cos(la)
    y = R_EARTH_KM * (la - np.radians(lat0)) * np.ones_like(x)

    qf = (np.sqrt(3.0) / 3.0 * x - y / 3.0) / s
    rf = (2.0 / 3.0 * y) / s
    q, r = _cube_round(qf, rf)
    key = q.astype(np.int64) * 1_000_003 + r
    uniq, label = np.unique(key, return_inverse=True)
    label = label.reshape(x.shape).astype(np.int32)
    first = np.zeros(len(uniq), dtype=np.int64)
    first[label.ravel()[::-1]] = np.arange(label.size)[::-1]
    hq, hr = q.ravel()[first], r.ravel()[first]

    cx = s * (np.sqrt(3.0) * hq + np.sqrt(3.0) / 2.0 * hr)
    cy = s * 1.5 * hr
    c_lat, c_lon = _to_lonlat(cx, cy, lat0, lon0)

    lat_lo, lat_hi = lat[-1] - 0.5 * dlat, lat[0] + 0.5 * dlat
    lon_lo, lon_hi = lon[0] - 0.5 * dlon, lon[-1] + 0.5 * dlon
    whole = np.ones(len(uniq), dtype=bool)
    for k in range(6):
        ang = np.radians(30.0 + 60.0 * k)
        v_lat, v_lon = _to_lonlat(cx + s * np.cos(ang), cy + s * np.sin(ang), lat0, lon0)
        whole &= (v_lat >= lat_lo) & (v_lat <= lat_hi) & (v_lon >= lon_lo) & (v_lon <= lon_hi)

    nbr = np.full((len(uniq), 6), -1, dtype=np.int32)
    for k, (dq, dr) in enumerate(_AXIAL):
        want = (hq + dq).astype(np.int64) * 1_000_003 + (hr + dr)
        pos = np.clip(np.searchsorted(uniq, want), 0, len(uniq) - 1)
        nbr[:, k] = np.where(uniq[pos] == want, pos, -1)

    return HexLayout(label=label, lat=c_lat, lon=c_lon, whole=whole, nbr=nbr)


def _cube_round(qf, rf):
    sf = -qf - rf
    q, r, s = np.rint(qf), np.rint(rf), np.rint(sf)
    dq, dr, ds = np.abs(q - qf), np.abs(r - rf), np.abs(s - sf)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)
    return q.astype(np.int64), r.astype(np.int64)


def _to_lonlat(x, y, lat0, lon0):
    lat = lat0 + np.degrees(y / R_EARTH_KM)
    lon = lon0 + np.degrees(x / (R_EARTH_KM * np.cos(np.radians(lat))))
    return lat, lon


def _line_pixels(lonlat, lat, lon, dlat, dlon):
    """Flat indices of the pixels a polyline passes through, sampled every half pixel."""
    p = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
    col = (p[:, 0] - lon[0]) / dlon
    row = (lat[0] - p[:, 1]) / dlat
    rows, cols = [row[:1]], [col[:1]]
    for i in range(len(p) - 1):
        n = int(np.ceil(2.0 * max(abs(row[i + 1] - row[i]), abs(col[i + 1] - col[i])))) + 1
        t = np.linspace(0.0, 1.0, n + 1)[1:]
        rows.append(row[i] + t * (row[i + 1] - row[i]))
        cols.append(col[i] + t * (col[i + 1] - col[i]))
    r = np.rint(np.concatenate(rows)).astype(np.int64)
    c = np.rint(np.concatenate(cols)).astype(np.int64)
    ok = (r >= 0) & (r < len(lat)) & (c >= 0) & (c < len(lon))
    return np.unique(r[ok] * len(lon) + c[ok])


@njit(cache=True)
def _channel_drained_to(order, rec, is_channel):
    """For each cell, the first channel cell on its flow path (itself if one), -1 if none."""
    out = np.full(rec.shape[0], -1, dtype=np.int64)
    for k in range(order.shape[0]):
        i = order[k]
        if is_channel[i]:
            out[i] = i
        elif rec[i] != i:
            out[i] = out[rec[i]]
    return out


def cut_tile(z_90m, lat, lon, reaches, hex_km=9.81) -> CutTile:
    """Measure the true shares and height spread of every whole hexagon in a window.

    `z_90m` (H, W) heights in m on ~90 m cells (a 3x3 mean of the 30 m map), NaN where
    missing, rows north to south at row centres `lat`, columns west to east at `lon`.
    `reaches` is a list of (lonlat (k, 2), upstream_km2, flow_m3s), the mapped rivers.
    """
    lat, lon, dlat, dlon = _spacing(lat, lon)
    z = np.asarray(z_90m, dtype=np.float64)
    h, w = z.shape
    if (h, w) != (len(lat), len(lon)):
        raise ValueError("heights disagree with lat/lon")
    n = h * w
    missing = ~np.isfinite(z)
    sea = ~missing & (z == 0.0)
    land = ~missing & ~sea

    # Mapped rivers: every reach marks its discharge; the big ones become channels.
    flow_px = np.zeros(n)
    chan_km2 = np.zeros(n)
    big = []
    for line, up_km2, q in reaches:
        px = _line_pixels(line, lat, lon, dlat, dlon)
        np.maximum.at(flow_px, px, float(q))
        if up_km2 >= MIN_REACH_KM2:
            np.maximum.at(chan_km2, px, float(up_km2))
            big.append(px)
    chan_km2[~land.ravel()] = 0.0
    is_channel = chan_km2 > 0.0

    # Burn the channels in at the lowest ground within 500 m of their line.
    zb = np.where(missing, 0.0, z).ravel().copy()
    if big:
        dy_m = R_EARTH_KM * 1000.0 * np.radians(dlat)
        dx_m = dy_m * dlon / dlat * np.cos(np.radians(0.5 * (lat[0] + lat[-1])))
        ry, rx = int(BURN_RADIUS_M // dy_m), int(BURN_RADIUS_M // dx_m)
        yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
        disk = (yy * dy_m) ** 2 + (xx * dx_m) ** 2 <= BURN_RADIUS_M ** 2
        lowest = ndimage.minimum_filter(np.where(land, z, np.inf), footprint=disk,
                                        mode="constant", cval=np.inf).ravel()
        burn = np.flatnonzero(is_channel)
        zb[burn] = np.minimum(zb[burn], lowest[burn])

    nbr, arc, area, is_border = dem.raster_graph(lat, lon, dlat, dlon, 8)
    is_sink = is_border | ~land.ravel()
    fr = flow.route(zb.astype(np.float32), nbr, arc, area, is_sink, metrics=False, slope=False)
    chan = _channel_drained_to(fr.order, fr.rec, is_channel)

    # Slope over the 90 m cells; missing heights take their nearest neighbour's.
    zs = z
    if missing.any():
        idx = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
        zs = z[tuple(idx)]
    dy_m = R_EARTH_KM * 1000.0 * np.radians(dlat)
    dx_m = R_EARTH_KM * 1000.0 * np.radians(dlon) * np.cos(np.radians(lat))[:, None]
    gy, gx = np.gradient(zs, axis=0) / dy_m, np.gradient(zs, axis=1) / dx_m
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).ravel()

    zf = z.ravel()
    has = chan >= 0
    c = np.where(has, chan, 0)
    above = zf - zb[c]
    is_floor = (land.ravel() & has & (above <= floor_reach_m(chan_km2[c]))
                & (slope <= FLOOR_MAX_SLOPE_DEG))
    is_gentle = land.ravel() & ~is_floor & (slope <= STEEP_SLOPE_DEG)
    is_steep = land.ravel() & ~is_floor & ~is_gentle

    # Per hexagon.
    lay = hex_layout(lat, lon, hex_km)
    m = len(lay.lat)
    lab = lay.label.ravel()

    def count(mask):
        return np.bincount(lab, weights=mask.astype(np.float64), minlength=m)

    n_all = np.bincount(lab, minlength=m).astype(np.float64)
    n_land = count(land.ravel())
    n_known = count(~missing.ravel())
    height = np.where(missing, 0.0, np.where(sea, 0.0, z)).ravel()
    s1 = np.bincount(lab, weights=height, minlength=m)
    s2 = np.bincount(lab, weights=height * height, minlength=m)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n_known
        inside = np.sqrt(np.maximum(s2 / n_known - mean * mean, 0.0))
        shares_of = [count(k) / n_land for k in (is_floor, is_gentle, is_steep)]

    hex_flow = np.zeros(m)
    wet = flow_px > 0
    np.maximum.at(hex_flow, lab[wet], flow_px[wet])

    known = n_known > 0
    nb = np.where((lay.nbr >= 0) & known[np.maximum(lay.nbr, 0)], lay.nbr, -1)
    spread = shares.neighbour_spread_m(np.where(known, mean, 0.0), nb)

    keep = lay.whole & (n_land > 0) & ((n_all - n_land) <= MAX_BAD_SHARE * n_all)
    ids = np.flatnonzero(keep).astype(np.int32)
    return CutTile(
        z=mean[ids], neighbour_spread_m=spread[ids], inside_spread_m=inside[ids],
        floor=shares_of[0][ids], gentle=shares_of[1][ids], steep=shares_of[2][ids],
        flow_m3s=hex_flow[ids], lat=lay.lat[ids], lon=lay.lon[ids], hex=ids,
    )
