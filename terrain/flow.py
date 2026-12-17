"""Flow routing over a cell graph. Grid-agnostic: works on the Goldberg tiling and on a
lat/lon DEM raster alike, so the same metrics run against generated and real terrain.

The graph is three flat arrays:
    neighbours  (N, k) int32   -1 padded (pentagons on the hex grid, borders on a raster)
    arc_dist    (N, k) float32 great-circle centre-to-centre distance, km
    area        (N,)   float32 real cell area, km^2

`k` is 6 on the Goldberg grid and 8 for D8 on a raster; kernels read it from the array
shape, so nothing here is grid-specific.

Everything is @njit(cache=True) over preallocated arrays. Do not pass a Grid object in --
that would mean @jitclass, which is fragile and slow to compile.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numba import njit, prange

from terrain import noise

EPS = np.float32(1e-4)  # priority-flood fill increment, metres
# ...and a RELATIVE floor under it, because 1e-4 m is not representable as an increment at
# every elevation. `filled` is float32, whose spacing at 2,048 m is 2.44e-4 -- so `key + EPS`
# rounds straight back to `key` and the fill produces an exactly FLAT surface. Nothing
# downstream copes: `compute_receivers` needs a strictly positive slope, so every cell in
# such a depression points at itself, and `solve_stream_power` tests `rec == i` before it
# tests `in_lake` -- which means uplift is silently never applied to any of them. Drainage
# stops accumulating through the basin too, so the trunk river below loses that catchment.
# Measured on an n=64 grid: 0 of 537 filled cells self-receiving at 500 m, all 537 at 2,400 m.
# Production peaks are 2,428 m, so this is reachable terrain.
#
# 1.2e-7 is one float32 ulp relative (2^-23), so the increment always moves at least one
# representable step whatever the magnitude. The absolute EPS still governs near zero, where
# the relative term would underflow to nothing.
EPS_REL = np.float32(1.2e-7)


# --------------------------------------------------------------------------------------
# Binary min-heap over preallocated arrays.
# Numba does support heapq, but over typed lists, with per-operation overhead that matters
# when priority-flood pushes several million times.
# --------------------------------------------------------------------------------------


# Channel width from discharge, w = c * Q^0.5 with Q in km^3/yr: the one width law in the
# model, read by the climate (how much of a cell is open water) and by hydrology (what
# ships). In SI it is w = 7.2 * Q^0.5, Q in m^3/s; 1 km^3/yr is 31.7 m^3/s, so c is
# 7.2 * sqrt(31.7) = 40.5. It puts the Mississippi (17,000 m^3/s) at 940 m.
#
# The exponent is the standard hydraulic-geometry value. THE 7.2 IS UNVERIFIED: it is what
# Moody & Troutman (2002, Earth Surf. Process. Landforms 27, 1251) are remembered as giving,
# and neither the paper nor a source quoting it could be reached to check. It replaces two
# laws that disagreed by 4x, 90 * Q^0.5 in hydrology and about 20 * Q^0.5 in the climate.
CHANNEL_WIDTH_COEFF = 40.5
CHANNEL_WIDTH_EXPONENT = 0.5


def channel_width_m(discharge_km3_per_yr):
    """Width in metres of a channel carrying `discharge_km3_per_yr`."""
    q = np.maximum(np.asarray(discharge_km3_per_yr, dtype=np.float64), 0.0)
    return CHANNEL_WIDTH_COEFF * q ** CHANNEL_WIDTH_EXPONENT


@njit(cache=True, inline="always")
def heap_push(keys, idxs, size, key, val):
    c = size
    keys[c] = key
    idxs[c] = val
    while c > 0:
        p = (c - 1) >> 1
        if keys[p] <= keys[c]:
            break
        keys[p], keys[c] = keys[c], keys[p]
        idxs[p], idxs[c] = idxs[c], idxs[p]
        c = p
    return size + 1


@njit(cache=True, inline="always")
def heap_pop(keys, idxs, size):
    top_key = keys[0]
    top_val = idxs[0]
    size -= 1
    keys[0] = keys[size]
    idxs[0] = idxs[size]
    p = 0
    while True:
        l = 2 * p + 1
        if l >= size:
            break
        r = l + 1
        m = l if (r >= size or keys[l] <= keys[r]) else r
        if keys[p] <= keys[m]:
            break
        keys[p], keys[m] = keys[m], keys[p]
        idxs[p], idxs[m] = idxs[m], idxs[p]
        p = m
    return top_key, top_val, size


# --------------------------------------------------------------------------------------


@njit(cache=True)
def priority_flood(z, nbr, is_sink, filled, closed, keys, idxs):
    """Fill depressions inward from the sinks (Barnes, Lehman & Mulla 2014, +eps variant).

    `is_sink` is where water leaves the domain: ocean cells on a globe, border cells on a
    DEM window. A globe has no border, which is the whole point -- the ocean is the outlet.

    Only sinks with a non-sink neighbour are seeded. Every sink starts closed, so a sink
    whose neighbours are all sinks would be pushed, popped, and then claim nothing. On a
    globe that is the open ocean -- most of the heap traffic -- and leaving it out does not
    change `filled`. Sinks keep their own elevation either way. A cell's fill depends only
    on the key it was claimed at, and keys still pop in order: a pushed key is always
    strictly above the one just popped, so all cells at one key go out together, whatever
    the tie order inside the heap.
    """
    n = z.shape[0]
    k = nbr.shape[1]
    for i in range(n):
        filled[i] = z[i]
        closed[i] = is_sink[i]

    size = 0
    for i in range(n):
        if not is_sink[i]:
            continue
        for s in range(k):
            j = nbr[i, s]
            if j >= 0 and not is_sink[j]:
                size = heap_push(keys, idxs, size, z[i], i)
                break

    while size > 0:
        key, c, size = heap_pop(keys, idxs, size)
        for s in range(k):
            j = nbr[c, s]
            if j < 0 or closed[j]:
                continue
            closed[j] = True
            if filled[j] <= key:
                rel = EPS_REL * (key if key >= 0.0 else -key)
                filled[j] = key + (rel if rel > EPS else EPS)
            size = heap_push(keys, idxs, size, filled[j], j)
    return filled


@njit(cache=True, parallel=True)
def compute_receivers(z, nbr, arc_dist, is_sink, rec):
    """Steepest descent. Sinks point at themselves and terminate the tree."""
    n = z.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        if is_sink[i]:
            rec[i] = i
            continue
        best = i
        best_slope = np.float32(0.0)
        for s in range(k):
            j = nbr[i, s]
            if j < 0:
                continue
            slope = (z[i] - z[j]) / arc_dist[i, s]
            if slope > best_slope:
                best_slope = slope
                best = j
        rec[i] = best
    return rec


@njit(cache=True, parallel=True)
def compute_receivers_eased(z, nbr, arc_dist, is_sink, ease, rec):
    """`compute_receivers`, but the way down is the greatest slope x ease of crossing.

    Only lower neighbours count, whatever the ease, so the tree still runs downhill.
    """
    n = z.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        if is_sink[i]:
            rec[i] = i
            continue
        best = i
        best_pull = np.float32(0.0)
        for s in range(k):
            j = nbr[i, s]
            if j < 0:
                continue
            pull = (z[i] - z[j]) / arc_dist[i, s] * ease[i, s]
            if pull > best_pull:
                best_pull = pull
                best = j
        rec[i] = best
    return rec


@njit(cache=True, inline="always")
def _scramble(x):
    """splitmix64's finishing step."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True, parallel=True)
def _ease(nbr, seed, sigma, out):
    for i in prange(nbr.shape[0]):
        for s in range(nbr.shape[1]):
            j = nbr[i, s]
            out[i, s] = np.float32(1.0)
            if j < 0:
                continue
            a, b = np.uint64(min(i, j)), np.uint64(max(i, j))
            h = _scramble(seed + a * np.uint64(0x9E3779B97F4A7C15))
            h = _scramble(h + b * np.uint64(0xD1B54A32D192ED03))
            g = _scramble(h + np.uint64(0x9E3779B97F4A7C15))
            # Box-Muller on two 53-bit uniforms, the first kept above 0.
            u = (np.float64(h >> np.uint64(11)) + 1.0) / 9007199254740993.0
            v = np.float64(g >> np.uint64(11)) / 9007199254740992.0
            normal = np.sqrt(-2.0 * np.log(u)) * np.cos(2.0 * np.pi * v)
            out[i, s] = np.float32(np.exp(sigma * normal))


def crossing_ease(neighbours, seed, sigma):
    """(N, k) f32: how easily water crosses from each cell to each neighbour.

    At 10 km a cell's mean height does not say where its passes and gorges are, and on a
    smooth plain the steepest of six ways is the same one cell after cell, so rivers ran dead
    straight along the grid: 67% of steps kept their direction, where real rivers laid on the
    same grid keep it on 25-35%. This is a lognormal number per pair of neighbours, the same
    both ways, with `sigma` the spread of its logarithm. It depends on the pair and the seed
    alone, so every routing of a world sees the same one and channels can settle.
    """
    nbr = np.ascontiguousarray(neighbours)
    out = np.empty(nbr.shape, dtype=np.float32)
    _ease(nbr, np.uint64(noise.sub_seed("crossing", seed)), float(sigma), out)
    return out


@njit(cache=True)
def build_order(rec, ndon, don_ptr, don, order):
    """Topological order (receivers strictly before donors) plus the donor CSR lists."""
    n = rec.shape[0]
    for i in range(n):
        ndon[i] = 0
    for i in range(n):
        r = rec[i]
        if r != i:
            ndon[r] += 1

    don_ptr[0] = 0
    for i in range(n):
        don_ptr[i + 1] = don_ptr[i] + ndon[i]

    fill = don_ptr[:n].copy()
    for i in range(n):
        r = rec[i]
        if r != i:
            don[fill[r]] = i
            fill[r] += 1

    ns = 0
    for i in range(n):
        if rec[i] == i:
            order[ns] = i
            ns += 1
    k = 0
    while k < ns:
        c = order[k]
        k += 1
        for p in range(don_ptr[c], don_ptr[c + 1]):
            order[ns] = don[p]
            ns += 1
    return ns


@njit(cache=True)
def flow_accumulate(order, rec, area, acc):
    """Upstream drainage area. Accumulates real cell AREAS -- never cell counts.

    Cell area varies ~0.9% across the Goldberg grid and by cos(lat) on a lat/lon raster;
    counting cells instead biases Hack's law and the slope-area relation, which are the
    exact diagnostics this exists to produce.
    """
    n = order.shape[0]
    for i in range(n):
        acc[i] = area[i]
    for k in range(n - 1, -1, -1):
        c = order[k]
        r = rec[c]
        if r != c:
            acc[r] += acc[c]
    return acc


@njit(cache=True)
def longest_upstream_path(order, rec, don_ptr, don, arc_dist, nbr, up_len):
    """Length of the longest flow path upstream of each cell, km. The `L` in Hack's law."""
    n = order.shape[0]
    k = nbr.shape[1]
    for i in range(n):
        up_len[i] = np.float32(0.0)
    for t in range(n - 1, -1, -1):
        c = order[t]
        best = np.float32(0.0)
        for p in range(don_ptr[c], don_ptr[c + 1]):
            d = don[p]
            step = np.float32(0.0)
            for s in range(k):
                if nbr[d, s] == c:
                    step = arc_dist[d, s]
                    break
            cand = up_len[d] + step
            if cand > best:
                best = cand
        up_len[c] = best
    return up_len


@njit(cache=True)
def strahler_order(order, don_ptr, don, is_channel, out):
    """Strahler stream order. Two equal-order tributaries promote; otherwise inherit."""
    n = order.shape[0]
    for i in range(n):
        out[i] = 0
    for t in range(n - 1, -1, -1):
        c = order[t]
        if not is_channel[c]:
            continue
        max_o = 0
        count = 0
        for p in range(don_ptr[c], don_ptr[c + 1]):
            d = don[p]
            if not is_channel[d]:
                continue
            o = out[d]
            if o > max_o:
                max_o = o
                count = 1
            elif o == max_o and o > 0:
                count += 1
        if max_o == 0:
            out[c] = 1
        elif count >= 2:
            out[c] = max_o + 1
        else:
            out[c] = max_o
    return out


@njit(cache=True, parallel=True)
def receiver_step(rec, nbr, arc_dist, step):
    """Distance from each cell to its receiver, km. 0 at outlets."""
    n = rec.shape[0]
    k = nbr.shape[1]
    for i in prange(n):
        step[i] = np.float32(0.0)
        r = rec[i]
        if r == i:
            continue
        for s in range(k):
            if nbr[i, s] == r:
                step[i] = arc_dist[i, s]
                break
    return step


@njit(cache=True)  # NOT inline="always": inlining puts the walk back inside the parfor
def _walk_downstream(z, rec, step, baseline_km, start):
    c = np.int64(start)  # pin the type; parfor lowering otherwise infers float64 here
    dist = np.float32(0.0)
    while dist < baseline_km:
        r = rec[c]
        if r == c:
            break
        dist += step[c]
        c = r
    if dist > 0.0:
        return (z[start] - z[c]) / (dist * np.float32(1000.0))
    return np.float32(0.0)


@njit(cache=True, parallel=True)
def flow_path_slope(z, rec, step, baseline_km, out):
    """Channel gradient measured over a minimum flow-path distance, not cell to cell.

    Single-cell D8 slope is unusable in low-gradient channels on a real DEM: SRTM stores
    int16 metres, so where a river drops less than 1 m across a 30 m cell the measured
    gradient is exactly zero (or, after depression filling, a meaningless +eps residual).
    Those cells are precisely the high-drainage-area ones, so they wreck the slope-area
    regression -- measured theta of 1.87 against an expected 0.4-0.6.

    Walking downstream until at least `baseline_km` has accumulated averages the
    quantisation out. The walk always takes at least one step, so on a coarse mesh where
    one cell already exceeds the baseline this degrades gracefully to cell-to-cell.
    """
    n = z.shape[0]
    for i in prange(n):
        # The walk lives in a helper because numba's parfor pass rejects reassigning a
        # variable seeded from the prange index.
        out[i] = _walk_downstream(z, rec, step, baseline_km, i)
    return out


@njit(cache=True, parallel=True)
def receiver_slope(z, rec, step, slope):
    """Gradient along the flow direction, dimensionless (m/m)."""
    n = z.shape[0]
    for i in prange(n):
        r = rec[i]
        if r == i or step[i] <= 0.0:
            slope[i] = np.float32(0.0)
        else:
            # step is km, z is m.
            slope[i] = (z[i] - z[r]) / (step[i] * np.float32(1000.0))
    return slope


# --------------------------------------------------------------------------------------


def ground_slope(fr, is_ocean):
    """(N,) f32 m/m: `fr.slope`, with a cell that drains into the sea measured down to the
    water and not to the sea bed. What soil, marshes and river traps feel."""
    to_sea = np.asarray(is_ocean)[fr.rec] & (fr.step > 0.0)
    return np.where(to_sea, np.maximum(fr.filled, 0.0)
                    / (np.where(to_sea, fr.step, 1.0) * 1000.0), fr.slope).astype(np.float32)


@dataclasses.dataclass
class FlowResult:
    filled: np.ndarray   # (N,) f32 m, depression-filled elevation
    rec: np.ndarray      # (N,) i32 receiver index; outlets point at themselves
    order: np.ndarray    # (N,) i32 topological order, receivers first
    don_ptr: np.ndarray  # (N+1,) i64 CSR donor offsets
    don: np.ndarray      # (N,) i32 CSR donor list
    acc: np.ndarray      # (N,) f32 km^2, upstream drainage area
    step: np.ndarray     # (N,) f32 km, distance to receiver
    slope: np.ndarray    # (N,) f32 m/m, local gradient to receiver
    ch_slope: np.ndarray  # (N,) f32 m/m, gradient over the flow-path baseline
    up_len: np.ndarray   # (N,) f32 km, longest upstream flow path
    raised: np.ndarray   # (N,) bool, cell sits inside a filled depression


class RouteBuffers:
    """Every array `route` fills, allocated once.

    The erosion loop routes hundreds of times, and fourteen fresh arrays a call is page
    faults and nothing else. The FlowResult of a buffered call IS these arrays: the next
    call overwrites it, so a caller that keeps anything across steps has to copy it.
    """

    def __init__(self, n):
        self.n = n
        self.filled = np.empty(n, np.float32)
        self.closed = np.empty(n, np.bool_)
        self.keys = np.empty(n, np.float32)
        self.idxs = np.empty(n, np.int32)
        self.rec = np.empty(n, np.int32)
        self.ndon = np.empty(n, np.int32)
        self.don_ptr = np.empty(n + 1, np.int64)
        self.don = np.empty(n, np.int32)
        self.order = np.empty(n, np.int32)
        self.acc = np.empty(n, np.float32)
        self.step = np.empty(n, np.float32)
        self.slope = np.empty(n, np.float32)
        self.ch_slope = np.empty(n, np.float32)
        self.up_len = np.empty(n, np.float32)
        self.raised = np.empty(n, np.bool_)


def route(z, nbr, arc_dist, area, is_sink, slope_baseline_km=0.5,
          metrics=True, slope=True, buffers: RouteBuffers = None, ease=None) -> FlowResult:
    """Full flow-routing stack. ~1.1 s at 6.2M cells.

    `metrics=False` skips the longest-upstream-path and flow-path-slope fields, which only
    Hack's law and the slope-area regression need. The erosion loop calls this every
    timestep and uses neither, so skipping them is worth it there. `slope=False` skips the
    cell-to-receiver gradient as well and leaves it None. `buffers` reuses arrays between
    calls; see `RouteBuffers` for what that does to the previous result. `ease` is
    `crossing_ease`'s array, or None for plain steepest descent; every routing of one world
    has to be given the same (`Grid.ease`).
    """
    z = np.ascontiguousarray(z, dtype=np.float32)
    n = z.shape[0]
    if nbr.shape[0] != n or area.shape[0] != n:
        raise ValueError("graph arrays disagree on cell count")

    b = buffers or RouteBuffers(n)
    if b.n != n:
        raise ValueError(f"buffers hold {b.n} cells, the terrain has {n}")

    priority_flood(z, nbr, is_sink, b.filled, b.closed, b.keys, b.idxs)
    if ease is None:
        compute_receivers(b.filled, nbr, arc_dist, is_sink, b.rec)
    else:
        compute_receivers_eased(b.filled, nbr, arc_dist, is_sink, ease, b.rec)
    ns = build_order(b.rec, b.ndon, b.don_ptr, b.don, b.order)
    if ns != n:
        raise AssertionError(f"topological order covered {ns:,} of {n:,} cells")
    flow_accumulate(b.order, b.rec, area, b.acc)
    receiver_step(b.rec, nbr, arc_dist, b.step)
    if slope:
        receiver_slope(b.filled, b.rec, b.step, b.slope)
    if metrics:
        flow_path_slope(b.filled, b.rec, b.step, np.float32(slope_baseline_km), b.ch_slope)
        longest_upstream_path(b.order, b.rec, b.don_ptr, b.don, arc_dist, nbr, b.up_len)
    else:
        b.ch_slope[:] = 0.0
        b.up_len[:] = 0.0

    # Cells the fill lifted sit on an artificial +eps ramp, so their gradient is a fiction.
    # They cluster in valley bottoms -- i.e. at high drainage area -- so leaving them in
    # the slope-area regression drags the concavity wildly steep. Flag them for exclusion.
    np.greater(b.filled, z + np.float32(1e-3), out=b.raised)

    return FlowResult(b.filled, b.rec, b.order, b.don_ptr, b.don, b.acc, b.step,
                      b.slope if slope else None, b.ch_slope, b.up_len, b.raised)
