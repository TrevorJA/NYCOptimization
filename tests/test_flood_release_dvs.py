"""Tests for the flood-zone (L1a/L1b) spill-mitigation release DVs.

Covers the `_apply_flood_release_scaling` pipeline via `dvs_to_config`:
season-invariant multipliers on the default flood-zone factor rows, the
fixed conservation-zone rows, the Table 5 cap, the L1b <= L1a monotonicity
clamp, the stage-wise allocation-reduction decode, and the audited bound
set. The stage-wise flow-target reductions are covered in
tests/test_flow_target_reductions.py.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.formulations import (
    get_baseline_values,
    get_bounds,
    get_n_vars,
    get_var_names,
)
from src.formulations.ffmp import (
    NJ_MAX_TOTAL_REDUCTION,
    NYC_MAX_TOTAL_REDUCTION,
)
from src.simulation import (
    _CFS_TO_MGD,
    _apply_flood_release_scaling,
    _get_cached_defaults,
    _get_cached_nzone_defaults,
    dvs_to_config,
)

RESERVOIRS = ["cannonsville", "pepacton", "neversink"]
LEVELS = ["level1a", "level1b", "level1c", "level2",
          "level3", "level4", "level5"]
CONSERVATION_LEVELS = LEVELS[2:]  # L1c-L5: scheduled conservation releases
DEFAULT_CAPS_CFS = {"cannonsville": 4200.0, "pepacton": 2400.0,
                    "neversink": 3400.0}


def _dv(formulation="ffmp", **overrides):
    names = get_var_names(formulation)
    dv = get_baseline_values(formulation).copy()
    for name, value in overrides.items():
        dv[names.index(name)] = value
    return dv


def _factor_row(cfg, level, res):
    return np.asarray(
        cfg.get_mrf_factor_profile(f"{level}_factor_mrf_{res}", daily=True),
        dtype=float,
    )


def test_dv_registry():
    names = get_var_names("ffmp")
    assert get_n_vars("ffmp") == 32
    expected = [
        f"flood_release_scale_{zone}_{res}"
        for zone in ("l1a", "l1b")
        for res in RESERVOIRS
    ]
    start = names.index("zone_tshift_level5") + 1
    assert names[start:start + 6] == expected
    assert names[start + 6] == "montague_flow_target_reduction_L3"
    assert not any("flood_max" in n for n in names)
    # MRF baselines are fixed constants, not DVs
    assert not any(n.startswith("mrf_cannonsville") or n.startswith("mrf_pep")
                   or n.startswith("mrf_nev") for n in names)

    names_n8 = get_var_names("ffmp_8")
    assert [n for n in names_n8
            if n.startswith("flood_release_scale_")] == expected
    assert not any("flood_max" in n for n in names_n8)


def test_recommended_bounds():
    """Lock in the audited bound set (2026-07-20/21; diversion DVs moved to
    stage-wise allocation reductions with depth-preserving bounds
    2026-08-06; flow-target bounds in tests/test_flow_target_reductions.py)."""
    from src.formulations import get_formulation
    dvs = get_formulation("ffmp")["decision_variables"]
    l1a_upper = {"cannonsville": 1.35, "pepacton": 1.20, "neversink": 1.55}
    for res in RESERVOIRS:
        assert dvs[f"flood_release_scale_l1a_{res}"]["bounds"] \
            == [0.5, l1a_upper[res]]
        assert dvs[f"flood_release_scale_l1b_{res}"]["bounds"] == [0.5, 2.0]
    # Vertical plateau offsets + one temporal shift per curve. The curves
    # that refill to full capacity (level1b/1c/2) have NO high-plateau DV —
    # their refill plateaus are fixed at baseline (a down-only shift would be
    # an effective-capacity forfeit, not an FFMP-scale perturbation);
    # level1b's LOW-plateau up-cap is 0.025 (0.975 baseline).
    assert dvs["zone_vshift_level1b_lower"]["bounds"] == [-0.10, 0.025]
    assert dvs["zone_vshift_level1c_lower"]["bounds"] == [-0.10, 0.10]
    for lvl in ("level1b", "level1c", "level2"):
        assert f"zone_vshift_{lvl}_upper" not in dvs, lvl
    assert dvs["zone_vshift_level5_lower"]["bounds"] == [-0.10, 0.10]
    assert dvs["zone_vshift_level5_upper"]["bounds"] == [-0.10, 0.10]
    assert dvs["zone_tshift_level5"]["bounds"] == [-30.0, 30.0]
    # Allocation reductions: one depth-preserving rule for both Decree
    # parties — lowers 0 everywhere, uppers = FFMP baseline increment +
    # headroom, with each party's summed uppers equal to the audited
    # worst-case cumulative curtailment (NYC 0.50, NJ 0.35).
    assert dvs["nyc_allocation_reduction_L3"]["bounds"] == [0.0, 0.20]
    assert dvs["nyc_allocation_reduction_L4"]["bounds"] == [0.0, 0.20]
    assert dvs["nyc_allocation_reduction_L5"]["bounds"] == [0.0, 0.10]
    assert dvs["nj_allocation_reduction_L4"]["bounds"] == [0.0, 0.20]
    assert dvs["nj_allocation_reduction_L5"]["bounds"] == [0.0, 0.15]
    for party, depth in (("nyc", NYC_MAX_TOTAL_REDUCTION),
                         ("nj", NJ_MAX_TOTAL_REDUCTION)):
        specs = [spec for name, spec in dvs.items()
                 if name.startswith(f"{party}_allocation_reduction_")]
        assert all(spec["bounds"][0] == 0.0 for spec in specs)
        # Baselines strictly interior; summed uppers hit the audited depth.
        assert all(0.0 < spec["baseline"] < spec["bounds"][1]
                   for spec in specs)
        assert sum(spec["bounds"][1] for spec in specs) \
            == pytest.approx(depth)


def test_allocation_reduction_cumulative_decode():
    """Each DV is the ADDITIONAL reduction at its stage: the effective
    delivery factor is 1 minus the running sum of reductions."""
    cfg = dvs_to_config(
        _dv(nyc_allocation_reduction_L3=0.1, nyc_allocation_reduction_L4=0.1,
            nyc_allocation_reduction_L5=0.1,
            nj_allocation_reduction_L4=0.05, nj_allocation_reduction_L5=0.15),
        "ffmp",
    )
    assert float(cfg.constants["level3_factor_delivery_nyc"]) \
        == pytest.approx(0.90)
    assert float(cfg.constants["level4_factor_delivery_nyc"]) \
        == pytest.approx(0.80)
    assert float(cfg.constants["level5_factor_delivery_nyc"]) \
        == pytest.approx(0.70)
    assert float(cfg.constants["level4_factor_delivery_nj"]) \
        == pytest.approx(0.95)
    assert float(cfg.constants["level5_factor_delivery_nj"]) \
        == pytest.approx(0.80)


def test_baseline_reductions_reproduce_ffmp_factors():
    """Baseline increments decode to the negotiated FFMP delivery factors."""
    cfg = dvs_to_config(get_baseline_values("ffmp"), "ffmp")
    assert float(cfg.constants["level3_factor_delivery_nyc"]) \
        == pytest.approx(0.85)
    assert float(cfg.constants["level4_factor_delivery_nyc"]) \
        == pytest.approx(0.70)
    assert float(cfg.constants["level5_factor_delivery_nyc"]) \
        == pytest.approx(0.65)
    assert float(cfg.constants["level4_factor_delivery_nj"]) \
        == pytest.approx(0.90)
    assert float(cfg.constants["level5_factor_delivery_nj"]) \
        == pytest.approx(0.80)


def test_baseline_reproduces_defaults():
    cfg = dvs_to_config(get_baseline_values("ffmp"), "ffmp")
    ref = _get_cached_defaults()
    for level in LEVELS:
        for res in RESERVOIRS:
            assert np.allclose(_factor_row(cfg, level, res),
                               _factor_row(ref, level, res)), (level, res)
    for res, cap in DEFAULT_CAPS_CFS.items():
        assert float(cfg.constants[f"flood_max_release_{res}_cfs"]) == cap


def test_multiplier_scales_whole_schedule():
    """A flood scale DV scales its zone's entire schedule (shape preserved),
    leaving other rows untouched."""
    cfg = dvs_to_config(_dv(flood_release_scale_l1a_cannonsville=1.2), "ffmp")
    ref = _get_cached_defaults()
    row = _factor_row(cfg, "level1a", "cannonsville")
    base = _factor_row(ref, "level1a", "cannonsville")
    assert np.allclose(row, 1.2 * base)
    for level in ["level1b", "level1c"]:
        assert np.allclose(_factor_row(cfg, level, "cannonsville"),
                           _factor_row(ref, level, "cannonsville")), level
    for res in ["pepacton", "neversink"]:
        assert np.allclose(_factor_row(cfg, "level1a", res),
                           _factor_row(ref, "level1a", res)), res


def test_conservation_releases_fixed_for_all_inbounds_vectors():
    """No in-bounds DV vector moves a conservation release: the MRF baselines
    and the L1c-L5 daily factor rows stay at the FFMP defaults."""
    lower, upper = get_bounds("ffmp")
    ref = _get_cached_defaults()
    rng = np.random.default_rng(11)
    for _ in range(10):
        dv = lower + rng.uniform(size=lower.size) * (upper - lower)
        cfg = dvs_to_config(dv, "ffmp")
        for res in RESERVOIRS:
            assert float(cfg.constants[f"mrf_baseline_{res}"]) == \
                float(ref.constants[f"mrf_baseline_{res}"]), res
            for level in CONSERVATION_LEVELS:
                assert np.array_equal(_factor_row(cfg, level, res),
                                      _factor_row(ref, level, res)), (level, res)


def test_monotonicity_clamp_l1b_below_l1a():
    overrides = {}
    for res in RESERVOIRS:
        overrides[f"flood_release_scale_l1a_{res}"] = 0.5
        overrides[f"flood_release_scale_l1b_{res}"] = 2.0
    cfg = dvs_to_config(_dv(**overrides), "ffmp")
    for res in RESERVOIRS:
        l1a = _factor_row(cfg, "level1a", res)
        l1b = _factor_row(cfg, "level1b", res)
        assert (l1b <= l1a + 1e-12).all(), res


def test_cap_at_table5_constant():
    cfg = copy.deepcopy(_get_cached_defaults())
    baselines = {res: float(cfg.constants[f"mrf_baseline_{res}"])
                 for res in RESERVOIRS}
    params = {f"flood_release_scale_l1a_{res}": 4.0 for res in RESERVOIRS}
    _apply_flood_release_scaling(cfg, params)
    for res in RESERVOIRS:
        eff = _factor_row(cfg, "level1a", res) * baselines[res]
        cap_mgd = DEFAULT_CAPS_CFS[res] * _CFS_TO_MGD
        assert (eff <= cap_mgd + 1e-9).all(), res
    # Cannonsville L1a plateau (1500 cfs) x4 exceeds the 4200 cfs cap,
    # so the cap must actually bind somewhere.
    eff_can = _factor_row(cfg, "level1a", "cannonsville") * baselines["cannonsville"]
    assert np.isclose(eff_can.max(), DEFAULT_CAPS_CFS["cannonsville"] * _CFS_TO_MGD)


def test_scaled_profiles_step_only_on_ffmp_bin_edges():
    """The flood scales are season-invariant, so a scaled schedule steps only
    where the FFMP's own schedule does, never mid-bin."""
    overrides = {}
    for res in RESERVOIRS:
        overrides[f"flood_release_scale_l1a_{res}"] = 1.15
        overrides[f"flood_release_scale_l1b_{res}"] = 0.7
    cfg = dvs_to_config(_dv(**overrides), "ffmp")
    ref = _get_cached_defaults()
    for res in RESERVOIRS:
        for level in LEVELS:
            row = _factor_row(cfg, level, res)
            base = _factor_row(ref, level, res)
            base_edges = {i for i in range(1, 366) if base[i] != base[i - 1]}
            edges = {i for i in range(1, 366)
                     if not np.isclose(row[i], row[i - 1])}
            assert edges <= base_edges, (level, res)


def test_nzone_baseline_and_scaling():
    cfg = dvs_to_config(get_baseline_values("ffmp_8"), "ffmp_8")
    ref = _get_cached_nzone_defaults(8)
    for i in range(9):
        for res in RESERVOIRS:
            assert np.allclose(_factor_row(cfg, f"zone_{i}", res),
                               _factor_row(ref, f"zone_{i}", res)), (i, res)

    cfg = dvs_to_config(
        _dv("ffmp_8", flood_release_scale_l1a_cannonsville=1.2), "ffmp_8"
    )
    row = _factor_row(cfg, "zone_0", "cannonsville")
    base = _factor_row(ref, "zone_0", "cannonsville")
    assert np.allclose(row, 1.2 * base)
    # zone_1 (L1b analog) and zone_2 untouched
    for zone in ["zone_1", "zone_2"]:
        assert np.allclose(_factor_row(cfg, zone, "cannonsville"),
                           _factor_row(ref, zone, "cannonsville")), zone


def test_nzone_conservation_releases_fixed():
    """As in the base formulation: zone_2 and below keep the default rows."""
    lower, upper = get_bounds("ffmp_8")
    ref = _get_cached_nzone_defaults(8)
    dv = lower + np.random.default_rng(11).uniform(size=lower.size) * (upper - lower)
    cfg = dvs_to_config(dv, "ffmp_8")
    for res in RESERVOIRS:
        assert float(cfg.constants[f"mrf_baseline_{res}"]) == \
            float(ref.constants[f"mrf_baseline_{res}"]), res
        for i in range(2, 9):
            assert np.array_equal(_factor_row(cfg, f"zone_{i}", res),
                                  _factor_row(ref, f"zone_{i}", res)), (i, res)
