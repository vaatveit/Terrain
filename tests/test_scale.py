"""Planet sizes: the parameter set for each size, and the generator's default size.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terrain import (  # noqa: E402
    climate, coupled, glacial, hydrology, lithology, minerals, plates, scale, stage1, stage2,
)
from terrain.grid import R_WORLD_KM, build_goldberg  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_small_is_the_stage_defaults():
    s = scale.small()
    assert s.name == "small"
    assert s.radius_km is None and s.max_passes == 3 and s.settle_m == 0.0
    assert s.lem == stage2.LemParams() and s.climate == climate.ClimateParams()
    assert s.hydrology == hydrology.HydrologyParams() and s.minerals == minerals.MineralParams()
    assert s.crust == stage1.CrustParams() and s.glacial == glacial.GlacialParams()
    assert s.plates == plates.PlateParams() and s.lithology == lithology.LithologyParams()


def test_earth_carries_the_spec_values():
    e = scale.earth()
    assert e.name == "earth"
    assert e.radius_km == 6371.0 and e.max_passes == 6 and e.settle_m == 40.0
    assert (e.crust.t_continental_km, e.crust.t_oceanic_km, e.crust.relief_km) == (35.0, 7.0, 3.0)
    assert e.crust.min_island_area_km2 == 1000.0
    assert (e.plates.convergent_thickening_km, e.plates.divergent_thinning_km) == (15.0, 8.0)
    assert (e.plates.u_max_m_per_myr, e.plates.craton_floor_m_per_myr) == (1200.0, 15.0)
    assert (e.lem.crossing_spread, e.lem.full_subsidence_m_per_myr) == (2.0, 20.0)
    p = e.plates
    assert (p.blend_km, p.blend_share, p.wander_km) == (30.0, 0.3, 150.0)
    assert (e.lem.n, e.lem.m, e.lem.K, e.lem.D, e.lem.max_subsidence_m) == (2.0, 0.9, 1.1e-7, 0.05, 1500.0)
    assert e.lem.G == 0.5
    assert (e.glacial.K, e.glacial.slope_baseline_km) == (2e-2, 120.0)
    assert (e.glacial.min_flux_km3_per_yr, e.glacial.max_incision_per_step_m) == (1e-2, 25.0)
    h = e.hydrology
    assert (h.endorheic_margin_m, h.channel_threshold_km3_per_yr, h.min_lake_area_km2) == (5.0, 0.5, 400.0)
    assert h.wetland_wetness == 26.58
    c = e.climate
    assert (c.orographic_coeff, c.rain_drift_km, c.target_mean_precip_mm) == (4e-4, 30.0, 875.0)
    assert c.rain_drift_spread == 0.5
    assert c.river_runoff_mm == 330.0
    assert (c.aloft_share, c.aloft_rainout_km) == (0.4, 20.0)


def test_earth_temperatures_are_fitted_to_the_real_earth():
    """The temperature settings as `scripts/fit_temperature.py` fits them to CRU CL 2.0."""
    c = scale.earth().climate
    assert (c.t_equator_c, c.t_pole_c, c.profile_power) == (28.0, -25.0, 1.19)
    assert (c.seasonal_gain, c.seasonal_continentality) == (0.80, 0.52)
    assert (c.seasonal_land_share, c.land_share_km) == (1.58, 2000.0)
    assert c.lapse_rate_c_per_km == 4.06
    assert c.continental_cooling_c == 0.0
    # Stored as the small planet's equivalent, scaled by the radius in compute_climate:
    # 235 km on Earth.
    assert c.continentality_scale_km == 2.40
    assert 230.0 < c.continentality_scale_km * 6371.0 / R_WORLD_KM < 240.0
    # The sea swings as it did at a gain of 1.39 and a damping of 0.35.
    assert c.seasonal_gain * c.sea_seasonal_damping == pytest.approx(1.39 * 0.35, rel=0.01)
    small = climate.ClimateParams()
    assert c.ocean_heat_c == small.ocean_heat_c


def test_the_rain_settings_are_new():
    assert set(scale.NEW_SETTINGS[climate.ClimateParams]) == {
        "rain_drift_km", "rain_drift_spread", "target_mean_precip_mm", "aloft_share",
        "aloft_rainout_km", "profile_power", "seasonal_land_share", "land_share_km",
        "edge_weighted"}
    small = scale.recorded(climate.ClimateParams(), scale.small())
    assert "rain_drift_km" not in small and "target_median_precip_mm" in small
    assert "aloft_share" not in small and "aloft_rainout_km" not in small
    assert "profile_power" not in small and "edge_weighted" not in small


def test_get_finds_each_size_by_name():
    assert scale.get("small") == scale.small() and scale.get("earth") == scale.earth()


def test_a_small_world_does_not_record_new_settings(monkeypatch):
    # No setting is new yet, so list two existing ones to prove the record honours the list.
    monkeypatch.setitem(scale.NEW_SETTINGS, climate.ClimateParams, ("eddy", "wind_seed"))
    p = climate.ClimateParams()
    small, earth = scale.recorded(p, scale.small()), scale.recorded(p, scale.earth())
    for name in scale.NEW_SETTINGS[climate.ClimateParams]:
        assert name not in small and name in earth
    assert earth == p.__dict__
    assert small == {k: v for k, v in p.__dict__.items() if k not in ("eddy", "wind_seed")}
    # A type with no new settings is recorded whole on either size.
    lem = stage1.CrustParams()
    assert scale.recorded(lem, scale.small()) == lem.__dict__


def test_the_erosion_loop_uses_the_hydrology_it_is_given(monkeypatch):
    g = build_goldberg(32)
    crust = stage1.generate_crust_tectonic(g, seed=1)
    given = hydrology.HydrologyParams(min_lake_area_km2=0.5)
    seen = []
    analyse = hydrology.analyse

    def spy(*args, **kwargs):
        seen.append(kwargs.get("params", args[5] if len(args) > 5 else None))
        return analyse(*args, **kwargs)

    monkeypatch.setattr(hydrology, "analyse", spy)
    coupled.run(g, crust.elevation, crust.uplift, ~crust.land_mask, passes=2,
                steps_per_pass=2, hydro=given)
    assert len(seen) == 2 and all(p is given for p in seen)


def test_the_default_size_is_earth_and_is_announced(tmp_path):
    script = ROOT / "scripts" / "generate_world.py"
    out = subprocess.run([sys.executable, str(script), "--n", "16", "--seed", "1",
                          "--steps", "2", "--passes", "1", "--out", str(tmp_path)],
                         check=True, capture_output=True, text=True).stdout
    lines = out.splitlines()
    assert "Earth size" in lines[0]
    # n=16 is not the grid Earth size is fitted and judged at, and the run says so.
    assert "n=785" in lines[1] and "WARNING" in lines[1]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["grid"]["radius_km"] == 6371.0
    assert manifest["params"]["size"] == "earth"
    with np.load(tmp_path / "world.npz") as d:
        assert json.loads(str(d["_params_json"]))["size"] == "earth"


def _generate_world():
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_world

    return generate_world


def test_earth_size_off_its_grid_is_warned_of():
    """The share rules are fitted to 9.81 km hexagons and Earth size is judged at n=785, so
    any other n at Earth size warns. The small planet has 100 m cells at every n."""
    gw = _generate_world()
    for n in (16, 256, 784, 786):
        text = gw.grid_warning(scale.earth(), n)
        assert text and "785" in text and f"n={n}" in text
    assert gw.grid_warning(scale.earth(), 785) is None
    for n in (16, 256, 785):
        assert gw.grid_warning(scale.small(), n) is None


def test_each_size_has_its_own_default_grid():
    gw = _generate_world()
    assert gw.default_n(scale.earth()) == 785 and gw.default_n(scale.small()) == 256


def test_each_size_has_its_own_default_folder():
    """A command without --size or --out no longer replaces a small world with an Earth one.
    The small planet keeps the name it always had."""
    gw = _generate_world()
    small = gw.default_out_dir(scale.small(), 256, 3)
    earth = gw.default_out_dir(scale.earth(), 256, 3)
    assert small == ROOT / "data" / "world_n256_s3"
    assert earth != small and earth.parent == small.parent
    assert "earth" in earth.name and earth.name.startswith("world_n256_s3")


def test_earth_size_reads_its_share_rules_before_anything_else(monkeypatch):
    """A missing or broken share-rules file fails in seconds, not after erosion."""
    gw = _generate_world()

    def broken(cls=None, path=None):
        raise FileNotFoundError("share rules missing")

    def too_late(*a, **k):
        raise AssertionError("the grid was built before the share rules were read")

    monkeypatch.setattr(gw.shares.ShareRules, "fitted", classmethod(broken))
    monkeypatch.setattr(gw, "load_or_build", too_late)
    monkeypatch.setattr(sys, "argv", ["generate_world.py", "--n", "16"])
    with pytest.raises(FileNotFoundError, match="share rules missing"):
        gw.main()
    # The small planet reads none.
    monkeypatch.setattr(sys, "argv", ["generate_world.py", "--n", "16", "--size", "small"])
    with pytest.raises(AssertionError, match="grid was built"):
        gw.main()


def test_earth_uplift_cutoffs_keep_their_place():
    s, e = scale.small(), scale.earth()
    assert e.minerals.coal_max_uplift == 75.0      # 5 x the craton floor, as on the small planet
    assert e.minerals.old_belt_max_uplift == 360.0  # 0.3 x the uplift ceiling, likewise
    for x in (s, e):
        assert x.minerals.coal_max_uplift == 5 * x.plates.craton_floor_m_per_myr
        assert x.minerals.old_belt_max_uplift == 0.3 * x.plates.u_max_m_per_myr
        assert x.lithology.carbonate_max_sinking == 0.03 * x.plates.u_max_m_per_myr
    assert e.lithology.carbonate_max_sinking == 36.0
    assert s.lithology == lithology.LithologyParams()
