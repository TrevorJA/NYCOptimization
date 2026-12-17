"""Tests for the flow-target reduction DVs.

Covers the registry (`src/formulations/ffmp.py`) and the decode
(`_apply_flow_target_reductions` via `dvs_to_config`): each stage-wise DV is the
additional percent reduction of a gauge's flow target on entry to a drought
stage, the decoded monthly row has a month-weighted mean of 1 minus the running
sum, the seasonal pattern enters with the stage's own reduction, the baseline vector
reproduces the model's default tables exactly, and the summed upper bounds
give each gauge's maximum total reduction. The rules that separate `ffmp_async`
from `ffmp_sync` are covered in tests/test_phased_reductions.py.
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
FORMULATIONS = ["ffmp_async", "ffmp_sync"] + [f"ffmp_{n}" for n in FFMP_VR_N_SWEEP]


def _dv(formulation="ffmp_async", **overrides):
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


@pytest.mark.parametrize("formulation", ["ffmp_async", "ffmp_sync"])
def test_trenton_registry(formulation):
    """Trenton is searched identically in both formulations."""
    names = get_var_names(formulation)
    assert names[-3:] == [f"trenton_flow_target_reduction_{s}"
                          for s in ("L3", "L4", "L5")]
    assert not any(n.startswith("mrf_") for n in names)
    dvs = get_formulation(formulation)["decision_variables"]
    specs = [dvs[n] for n in names[-3:]]
    assert [s["bounds"] for s in specs] == [[0.0, 20.0], [0.0, 10.0], [0.0, 10.0]]
    # 3,000 -> 2,700 cfs, once, at L3.
    assert [s["baseline"] for s in specs] == pytest.approx([10.0, 0.0, 0.0])


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_summed_uppers_equal_the_maximum_total_reduction(formulation):
    dvs = get_formulation(formulation)["decision_variables"]
    assert (MONTAGUE_MAX_TOTAL_REDUCTION, TRENTON_MAX_TOTAL_REDUCTION) \
        == (40.0, 40.0)
    for loc, depth in FLOW_TARGET_MAX_TOTAL_REDUCTION.items():
        specs = [spec for name, spec in dvs.items()
                 if name.startswith(f"{loc}_flow_target_reduction_")]
        assert specs
        lower = 2.5 if (loc, formulation) == ("montague", "ffmp_sync") else 0.0
        assert all(spec["bounds"][0] == lower for spec in specs)
        assert all(lower <= spec["baseline"] <= spec["bounds"][1]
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
    and the default conservation-release profiles to rounding. The two
    flood-zone rows pass through the flood-scale renormalization and agree to
    rounding."""
    cfg = dvs_to_config(get_baseline_values(formulation), formulation)
    ref = _constraint_defaults(formulation)
    assert np.allclose(cfg.mrf_factors_monthly_df.to_numpy(dtype=float),
                       ref.mrf_factors_monthly_df.to_numpy(dtype=float),
                       rtol=0.0, atol=1e-12)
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
    Montague L5 row keeps its default spread between months."""
    cfg = dvs_to_config(
        _dv(montague_flow_target_reduction_L3=5.0,
            montague_flow_target_reduction_L4=10.0,
            montague_flow_target_reduction_L5=10.0,
            trenton_flow_target_reduction_L3=20.0,
            trenton_flow_target_reduction_L4=5.0,
            trenton_flow_target_reduction_L5=10.0),
        "ffmp_async",
    )
    ref = _get_cached_defaults()
    assert _row(cfg, "level3", "delMontague") == pytest.approx(0.95)
    assert _row(cfg, "level4", "delMontague") == pytest.approx(0.85)
    l5, l5_ref = _row(cfg, "level5", "delMontague"), _row(ref, "level5", "delMontague")
    assert l5.mean() == pytest.approx(0.75)
    assert l5 - l5.mean() == pytest.approx(l5_ref - l5_ref.mean())
    assert _row(cfg, "level3", "delTrenton") == pytest.approx(0.80)
    assert _row(cfg, "level4", "delTrenton") == pytest.approx(0.75)
    assert _row(cfg, "level5", "delTrenton") == pytest.approx(0.65)
    # Normal-operation levels keep the unmodified target.
    for loc_key in GAUGES.values():
        for lvl in LEVELS[:4]:
            assert np.array_equal(_row(cfg, lvl, loc_key), np.ones(12))


def test_zero_reductions_restore_the_unreduced_target():
    """Without reductions every month is at the normal target, the seasonal
    Montague L5 row included; below the default reduction the seasonal spread
    shrinks in proportion."""
    zero = {name: 0.0 for name in get_var_names("ffmp_async")
            if name.startswith(("montague_", "trenton_"))}
    cfg = dvs_to_config(_dv(**zero), "ffmp_async")
    for loc_key in GAUGES.values():
        for lvl in LEVELS[4:]:
            assert _row(cfg, lvl, loc_key) == pytest.approx(1.0)
    l5_ref = _row(_get_cached_defaults(), "level5", "delMontague")
    half = (1.0 - l5_ref.mean()) / 2
    cfg = dvs_to_config(
        _dv(**{**zero, "montague_flow_target_reduction_L5": 100.0 * half}), "ffmp_async")
    assert 1.0 - _row(cfg, "level5", "delMontague") == pytest.approx((1.0 - l5_ref) / 2)


def test_zero_l5_reduction_keeps_the_l4_target_in_every_month():
    for l4 in (0.0, 5.71, 15.0):
        cfg = dvs_to_config(_dv(montague_flow_target_reduction_L4=l4,
                                montague_flow_target_reduction_L5=0.0), "ffmp_async")
        assert _row(cfg, "level5", "delMontague") == pytest.approx(
            _row(cfg, "level4", "delMontague"), abs=1e-12)


@pytest.mark.parametrize("formulation", ["ffmp_async", "ffmp_sync"])
def test_entering_l5_never_raises_montague_by_more_than_the_ffmp_does(formulation):
    """The FFMP raises the May-August target by 50 cfs on entry to L5
    (1,550 to 1,600); no in-bounds policy raises any month by more."""
    names = [f"montague_flow_target_reduction_L{k}" for k in (3, 4, 5)]
    specs = get_formulation(formulation)["decision_variables"]
    lower, upper = np.array([specs[n]["bounds"] for n in names]).T
    rng = np.random.default_rng(5)
    for u in rng.uniform(size=(15, 3)):
        values = dict(zip(names, lower + u * (upper - lower)))
        cfg = dvs_to_config(_dv(formulation, **values), formulation)
        rise = _row(cfg, "level5", "delMontague") - _row(cfg, "level4", "delMontague")
        assert 1750.0 * rise.max() <= 50.0 + 1e-6


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_upper_bounds_give_the_maximum_depth(formulation):
    """All reductions at their upper bounds: the deepest stage's row mean is
    1 minus the gauge's maximum total reduction (Montague 0.60, 1,050 cfs;
    Trenton 0.60, 1,800 cfs)."""
    names = get_var_names(formulation)
    _, upper = get_bounds(formulation)
    deepest = {n: upper[i] for i, n in enumerate(names)
               if n.startswith(("montague_", "trenton_"))}
    cfg = dvs_to_config(_dv(formulation, **deepest), formulation)
    ref = _constraint_defaults(formulation)
    for loc, loc_key in GAUGES.items():
        row, default = _stage_rows(cfg, ref, loc_key)[-1]
        assert row.mean() == pytest.approx(
            1.0 - FLOW_TARGET_MAX_TOTAL_REDUCTION[loc] / 100.0)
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
            assert means[-1] >= 1.0 - FLOW_TARGET_MAX_TOTAL_REDUCTION[loc] / 100.0 - 1e-12


def test_missing_keys_fall_back_to_the_default_increments():
    cfg = copy.deepcopy(_get_cached_defaults())
    _apply_flow_target_reductions(cfg, {})
    assert np.allclose(
        cfg.mrf_factors_monthly_df.to_numpy(dtype=float),
        _get_cached_defaults().mrf_factors_monthly_df.to_numpy(dtype=float),
        rtol=0.0, atol=1e-12)
