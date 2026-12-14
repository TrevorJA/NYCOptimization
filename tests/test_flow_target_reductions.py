"""Tests for the stage-wise flow-target reduction DVs.

Covers the registry (`src/formulations/ffmp.py`) and the decode
(`_apply_flow_target_reductions` via `dvs_to_config`): each DV is the
additional fractional reduction of a gauge's flow target on entry to a drought
stage, the decoded monthly row is the default row rescaled to a month-weighted
mean of 1 minus the running sum (capped at 1.0), the baseline vector
reproduces the model's default tables exactly, and the summed upper bounds
give each gauge's maximum total reduction.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config import FFMP_VR_N_SWEEP
from src.formulations import (
    get_baseline_values,
    get_bounds,
    get_formulation,
    get_n_vars,
    get_var_names,
)
from src.formulations.ffmp import (
    _DEFAULT_FLOW_TARGET_FACTORS,
    FLOW_TARGET_MAX_TOTAL_REDUCTION,
    MONTAGUE_MAX_TOTAL_REDUCTION,
    TRENTON_MAX_TOTAL_REDUCTION,
)
from src.simulation import (
    _apply_flow_target_reductions,
    _config_levels,
    _constraint_defaults,
    _get_cached_defaults,
    dvs_to_config,
)

GAUGES = {"montague": "delMontague", "trenton": "delTrenton"}
LEVELS = ["level1a", "level1b", "level1c", "level2",
          "level3", "level4", "level5"]
FORMULATIONS = ["ffmp"] + [f"ffmp_{n}" for n in FFMP_VR_N_SWEEP]


def _dv(formulation="ffmp", **overrides):
    names = get_var_names(formulation)
    dv = get_baseline_values(formulation).copy()
    for name, value in overrides.items():
        dv[names.index(name)] = value
    return dv


def _row(cfg, level, loc_key):
    return np.asarray(
        cfg.get_mrf_factor_profile(f"{level}_factor_mrf_{loc_key}", daily=False),
        dtype=float,
    )


def _stage_rows(cfg, ref, loc_key):
    """(decoded row, default row) for each drought-affected level, mildest first."""
    levels, _ = _config_levels(ref)
    return [(_row(cfg, lvl, loc_key), _row(ref, lvl, loc_key))
            for lvl in levels if _row(ref, lvl, loc_key).min() < 1.0]


def test_dv_registry():
    names = get_var_names("ffmp")
    assert get_n_vars("ffmp") == 32
    assert names[-6:] == [
        f"{loc}_flow_target_reduction_{stage}"
        for loc in GAUGES for stage in ("L3", "L4", "L5")
    ]
    assert not any(n.startswith("mrf_") for n in names)
    dvs = get_formulation("ffmp")["decision_variables"]
    for stage in ("L3", "L4", "L5"):
        assert dvs[f"montague_flow_target_reduction_{stage}"]["bounds"] \
            == [0.0, 0.15]
    assert dvs["trenton_flow_target_reduction_L3"]["bounds"] == [0.0, 0.20]
    assert dvs["trenton_flow_target_reduction_L4"]["bounds"] == [0.0, 0.10]
    assert dvs["trenton_flow_target_reduction_L5"]["bounds"] == [0.0, 0.10]
    # FFMP baseline increments: Montague 1,750 -> 1,650 -> 1,550 cfs, then the
    # month-weighted mean of the seasonal L5 row; Trenton 3,000 -> 2,700 cfs.
    baselines = [dvs[n]["baseline"] for n in names[-6:]]
    assert baselines == pytest.approx(
        [2 / 35, 2 / 35, 19 / 420, 0.10, 0.0, 0.0], abs=1e-8)


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_summed_uppers_equal_the_maximum_total_reduction(formulation):
    dvs = get_formulation(formulation)["decision_variables"]
    assert (MONTAGUE_MAX_TOTAL_REDUCTION, TRENTON_MAX_TOTAL_REDUCTION) \
        == (0.45, 0.40)
    for loc, depth in FLOW_TARGET_MAX_TOTAL_REDUCTION.items():
        specs = [spec for name, spec in dvs.items()
                 if name.startswith(f"{loc}_flow_target_reduction_")]
        assert specs
        assert all(spec["bounds"][0] == 0.0 for spec in specs)
        assert all(0.0 <= spec["baseline"] <= spec["bounds"][1]
                   for spec in specs)
        assert sum(spec["bounds"][1] for spec in specs) == pytest.approx(depth)


def test_registry_table_equals_the_model_defaults():
    """The registry's copy of the monthly factor table is the model's own."""
    ref = _get_cached_defaults()
    for loc, loc_key in GAUGES.items():
        model = np.array([_row(ref, lvl, loc_key) for lvl in LEVELS])
        assert np.array_equal(_DEFAULT_FLOW_TARGET_FACTORS[loc], model), loc


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_baseline_reproduces_default_tables_exactly(formulation):
    """The baseline vector decodes to the default monthly flow-target table
    and the default conservation-release profiles bit for bit. The two
    flood-zone rows pass through the flood-scale renormalization and agree to
    rounding."""
    cfg = dvs_to_config(get_baseline_values(formulation), formulation)
    ref = _constraint_defaults(formulation)
    assert np.array_equal(cfg.mrf_factors_monthly_df.to_numpy(dtype=float),
                          ref.mrf_factors_monthly_df.to_numpy(dtype=float))
    daily, daily_ref = cfg.mrf_factors_daily_df, ref.mrf_factors_daily_df
    flood_levels = _config_levels(ref)[0][:2]
    flood = daily.index.str.startswith(tuple(f"{lvl}_factor_mrf_" for lvl in flood_levels))
    assert flood.sum() == 6
    assert np.array_equal(daily[~flood].to_numpy(dtype=float),
                          daily_ref[~flood].to_numpy(dtype=float))
    assert np.allclose(daily[flood].to_numpy(dtype=float),
                       daily_ref[flood].to_numpy(dtype=float),
                       rtol=1e-12, atol=0.0)


def test_reduction_cumulative_decode():
    """Each DV is the ADDITIONAL reduction at its stage: the row mean is 1
    minus the running sum, flat rows are flat at that value, and the seasonal
    Montague L5 row keeps its default shape."""
    cfg = dvs_to_config(
        _dv(montague_flow_target_reduction_L3=0.05,
            montague_flow_target_reduction_L4=0.10,
            montague_flow_target_reduction_L5=0.10,
            trenton_flow_target_reduction_L3=0.20,
            trenton_flow_target_reduction_L4=0.05,
            trenton_flow_target_reduction_L5=0.10),
        "ffmp",
    )
    ref = _get_cached_defaults()
    assert _row(cfg, "level3", "delMontague") == pytest.approx(0.95)
    assert _row(cfg, "level4", "delMontague") == pytest.approx(0.85)
    l5, l5_ref = _row(cfg, "level5", "delMontague"), _row(ref, "level5", "delMontague")
    assert l5.mean() == pytest.approx(0.75)
    assert l5 / l5.mean() == pytest.approx(l5_ref / l5_ref.mean())
    assert _row(cfg, "level3", "delTrenton") == pytest.approx(0.80)
    assert _row(cfg, "level4", "delTrenton") == pytest.approx(0.75)
    assert _row(cfg, "level5", "delTrenton") == pytest.approx(0.65)
    # Normal-operation levels keep the unmodified target.
    for loc_key in GAUGES.values():
        for lvl in LEVELS[:4]:
            assert np.array_equal(_row(cfg, lvl, loc_key), np.ones(12))


def test_zero_reductions_cap_at_the_unreduced_target():
    """Zero reductions restore the full target wherever the row is flat. The
    seasonal Montague L5 row is capped at 1.0 in its high months and keeps a
    residual cut in its low months (December to April)."""
    zero = {name: 0.0 for name in get_var_names("ffmp")
            if "_flow_target_reduction_" in name}
    cfg = dvs_to_config(_dv(**zero), "ffmp")
    ref = _get_cached_defaults()
    for loc_key in GAUGES.values():
        for lvl in ("level3", "level4"):
            assert _row(cfg, lvl, loc_key) == pytest.approx(1.0)
    assert _row(cfg, "level5", "delTrenton") == pytest.approx(1.0)
    l5_ref = _row(ref, "level5", "delMontague")
    l5 = _row(cfg, "level5", "delMontague")
    assert l5 == pytest.approx(np.minimum(l5_ref / l5_ref.mean(), 1.0))
    assert l5.max() == 1.0
    assert l5.min() == pytest.approx(0.771428571 / l5_ref.mean())  # ~0.918


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_upper_bounds_give_the_maximum_depth(formulation):
    """All reductions at their upper bounds: the deepest stage's row mean is
    1 minus the gauge's maximum total reduction (Montague 0.55, about 963 cfs;
    Trenton 0.60, 1,800 cfs)."""
    names = get_var_names(formulation)
    _, upper = get_bounds(formulation)
    deepest = {n: upper[i] for i, n in enumerate(names)
               if "_flow_target_reduction_" in n}
    cfg = dvs_to_config(_dv(formulation, **deepest), formulation)
    ref = _constraint_defaults(formulation)
    for loc, loc_key in GAUGES.items():
        row, default = _stage_rows(cfg, ref, loc_key)[-1]
        assert row.mean() == pytest.approx(
            1.0 - FLOW_TARGET_MAX_TOTAL_REDUCTION[loc])
        # Within the reach of a 0.65 multiplier on the default row.
        assert (row >= 0.65 * default - 1e-12).all(), loc


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_row_means_non_increasing_for_random_inbounds_vectors(formulation):
    lower, upper = get_bounds(formulation)
    ref = _constraint_defaults(formulation)
    rng = np.random.default_rng(3)
    for _ in range(20):
        dv = lower + rng.uniform(size=lower.size) * (upper - lower)
        cfg = dvs_to_config(dv, formulation)
        for loc, loc_key in GAUGES.items():
            rows = [row for row, _ in _stage_rows(cfg, ref, loc_key)]
            means = np.array([1.0] + [row.mean() for row in rows])
            assert (np.diff(means) <= 1e-12).all(), loc
            assert all((row <= 1.0).all() for row in rows), loc
            assert means[-1] >= 1.0 - FLOW_TARGET_MAX_TOTAL_REDUCTION[loc] - 1e-12


def test_missing_keys_fall_back_to_the_default_increments():
    cfg = copy.deepcopy(_get_cached_defaults())
    _apply_flow_target_reductions(cfg, {})
    assert np.array_equal(
        cfg.mrf_factors_monthly_df.to_numpy(dtype=float),
        _get_cached_defaults().mrf_factors_monthly_df.to_numpy(dtype=float))
