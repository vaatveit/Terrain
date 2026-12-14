"""scripts/world_stats.py: the numbers and the hash the fix plan is judged by.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from terrain import stage1  # noqa: E402
from terrain.grid import build_goldberg  # noqa: E402
from world_stats import field_hash, stats  # noqa: E402


@pytest.fixture(scope="module")
def small_world():
    g = build_goldberg(48)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    return g, {"elevation": crust.elevation, "land_mask": crust.land_mask.astype(np.uint8)}, {}


def test_hash_changes_with_one_value_and_not_with_key_order():
    a = {"x": np.arange(4, dtype=np.float32), "y": np.zeros(3, np.uint8)}
    b = {"y": a["y"].copy(), "x": a["x"].copy()}
    assert field_hash(a) == field_hash(b)
    b["x"][0] += 1
    assert field_hash(a) != field_hash(b)


def test_stats_survive_a_world_with_missing_fields(small_world):
    s = stats(*small_world)
    assert 0 < s["land_fraction"] < 1
    assert s["peak_m"] > 0
    assert np.isnan(s["koppen_A"]) and np.isnan(s["lake_share"])


def test_shares_are_of_land_area(small_world):
    g, fields, meta = small_world
    land = fields["land_mask"].astype(bool)
    lake = np.zeros_like(land)
    lake[np.flatnonzero(land)[::2]] = True
    s = stats(g, {**fields, "lake_mask": lake.astype(np.uint8)}, meta)
    assert s["lake_share"] == pytest.approx(
        g.area[lake].sum() / g.area[land].sum(), rel=1e-6)
