"""scripts/view_worlds.py: what the viewer's export carries for the land shares.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import view_worlds  # noqa: E402
from terrain import export  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402


@pytest.fixture(scope="module")
def grid():
    return build_goldberg(8, radius_km=100.0)


def _fields(g):
    n = g.cell_count
    land = np.zeros(n, np.uint8)
    land[: n // 2] = 1
    return {"elevation": np.where(land, 500.0, -2000.0).astype(np.float32),
            "land_mask": land,
            "river_width_m": np.zeros(n, np.float32)}


def _shares(g):
    """Floor, gentle, steep and cold in thirds-ish on land; 0 at sea."""
    n = g.cell_count
    land = np.arange(n) < n // 2
    out = {f"share_{k}": np.zeros(n, np.uint16) for k in ("floor", "gentle", "steep", "cold")}
    out["share_floor"][land] = 6553          # 0.1
    out["share_gentle"][land] = 32768
    out["share_steep"][land] = 13107         # 0.2
    out["share_cold"][land] = 65535 - 6553 - 32768 - 13107
    out["floor_width_m"] = np.where(land, 250.0, 0.0).astype(np.float32)
    return out


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(view_worlds, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def _read(out_dir, meta, section, dtype, width):
    buf = (out_dir / "world.bin").read_bytes()
    s = meta["sections"][section]
    return np.frombuffer(buf, dtype, s["count"], s["offset"]).reshape(-1, width)


def test_format_3_world_exports_its_shares_as_fractions_and_its_floor_width(grid, cache):
    world = cache / "w3"
    export.save_native(world / "world.npz", grid, _fields(grid), seed=1, shares=_shares(grid))
    meta = view_worlds.export_world(world, cache / "out3", "w3")
    assert meta["format"] == 3 and meta["shares"] is True
    n = grid.cell_count
    sc = _read(cache / "out3", meta, "scalarsC", "<f4", 4)[:n]
    land = np.arange(n) < n // 2
    np.testing.assert_allclose(sc[land, 0], 6553 / 65535, rtol=1e-6)
    np.testing.assert_allclose(sc[land, 1], 32768 / 65535, rtol=1e-6)
    np.testing.assert_allclose(sc[land].sum(axis=1), 1.0, rtol=1e-6)
    assert (sc[~land] == 0).all()
    width = _read(cache / "out3", meta, "floorWidth", "<f4", 1)[:, 0]
    assert width.size == n
    np.testing.assert_array_equal(width[land], 250.0)
    assert json.loads((cache / "out3" / "meta.json").read_text())["shares"] is True


def test_format_2_world_says_it_has_no_shares_and_ships_none(grid, cache):
    world = cache / "w2"
    export.save_native(world / "world.npz", grid, _fields(grid), seed=1)
    meta = view_worlds.export_world(world, cache / "out2", "w2")
    assert meta["format"] == 2 and meta["shares"] is False
    assert "scalarsC" not in meta["sections"] and "floorWidth" not in meta["sections"]
