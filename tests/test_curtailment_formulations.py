"""Tests for the asynchronous and synchronous curtailment formulations.

``ffmp_async`` searches the NYC and Montague reductions independently, at any
size and stage. ``ffmp_sync`` curtails both at every drought stage, Montague in
the FFMP's proportion to NYC. Covers the registry, the decode into the model
tables, the rules each formulation guarantees for every in-bounds vector, and
the nesting of the synchronous policies inside the asynchronous ones.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.formulations import (
    curtailment_totals,
    get_baseline_values,
    get_bounds,
    get_formulation,
    get_n_vars,
    get_var_names,
    n_zones_of,
    sync_to_async,
)
from src.formulations.ffmp import (
    FFMP_TOTAL_REDUCTIONS,
    SYNC_MIN_NYC_STEP,
    SYNC_MONTAGUE_RATIOS,
    async_curtailment_values,
)
from src.simulation import (
    _get_cached_defaults,
    compute_constraint_violations,
    dvs_to_config,
)

FORMULATIONS = ("ffmp_async", "ffmp_sync")
STAGE_LEVELS = ("level3", "level4", "level5")


def _random_vectors(formulation, n=20, seed=11):
    lower, upper = get_bounds(formulation)
    rng = np.random.default_rng(seed)
    return lower + rng.uniform(size=(n, lower.size)) * (upper - lower)


def _totals(formulation, dv):
    return {party: np.array(values) for party, values in curtailment_totals(
        formulation, dict(zip(get_var_names(formulation), dv))).items()}


def _nyc_factors(cfg):
    return np.array([float(cfg.constants[f"{level}_factor_delivery_nyc"])
                     for level in STAGE_LEVELS])


def _montague_means(cfg):
    return np.array([np.mean(cfg.get_mrf_factor_profile(
        f"{level}_factor_mrf_delMontague", daily=False)) for level in STAGE_LEVELS])


def _async_dv(nyc, montague):
    names = get_var_names("ffmp_async")
    dv = get_baseline_values("ffmp_async").copy()
    for party, totals in (("nyc", nyc), ("montague", montague)):
        for name, value in async_curtailment_values(party, totals).items():
            dv[names.index(name)] = value
    return dv


def test_registry():
    assert [get_n_vars(f) for f in FORMULATIONS] == [32, 29]
    a, s = (get_formulation(f)["decision_variables"] for f in FORMULATIONS)
    for party, depth in (("nyc", 0.50), ("montague", 0.45)):
        assert a[f"{party}_total_reduction"]["bounds"] == [0.0, depth]
        for stage in ("L4", "L3"):
            assert a[f"{party}_reduction_fraction_{stage}"]["bounds"] == [0.0, 1.0]
    assert [s[f"nyc_allocation_reduction_{stage}"]["bounds"]
            for stage in ("L3", "L4", "L5")] == [[0.05, 0.20], [0.05, 0.20], [0.05, 0.10]]
    assert not any(name.startswith("montague_") for name in s)
    # Every other variable is the same in both.
    shared = {n: v for n, v in a.items() if not n.startswith(("nyc_", "montague_"))}
    assert len(shared) == 26
    assert shared == {n: v for n, v in s.items() if not n.startswith("nyc_")}


def test_names_that_are_not_registered_are_refused():
    for name in ("ffmp", "ffmp_synchronous", "ffmp_1"):
        with pytest.raises(ValueError, match="Unknown formulation"):
            get_formulation(name)
    assert n_zones_of("ffmp_10") == 10
    assert n_zones_of("ffmp_sync") is None


def test_ffmp_reductions_match_the_model_defaults():
    ref = _get_cached_defaults()
    assert 1.0 - _nyc_factors(ref) == pytest.approx(FFMP_TOTAL_REDUCTIONS["nyc"])
    assert 1.0 - _montague_means(ref) == pytest.approx(FFMP_TOTAL_REDUCTIONS["montague"])


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_current_ffmp_is_feasible_and_reproduced(formulation):
    dv = get_baseline_values(formulation)
    lower, upper = get_bounds(formulation)
    assert ((lower <= dv) & (dv <= upper)).all()
    assert compute_constraint_violations(dv, formulation) == [0.0]
    cfg, ref = dvs_to_config(dv, formulation), _get_cached_defaults()
    np.testing.assert_allclose(cfg.mrf_factors_monthly_df.to_numpy(dtype=float),
                               ref.mrf_factors_monthly_df.to_numpy(dtype=float),
                               rtol=0, atol=1e-12)
    for key in (k for k in ref.constants if "_factor_delivery_" in k):
        assert float(cfg.constants[key]) == pytest.approx(float(ref.constants[key]),
                                                          abs=1e-12)


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_reductions_never_fall_and_reach_the_model(formulation):
    for dv in _random_vectors(formulation):
        totals = _totals(formulation, dv)
        for values in totals.values():
            assert (np.diff(np.concatenate([[0.0], values])) >= -1e-12).all()
        cfg = dvs_to_config(dv, formulation)
        assert 1.0 - _nyc_factors(cfg) == pytest.approx(totals["nyc"])
        # L5 can sit lower: its seasonal row is capped at the normal target.
        assert 1.0 - _montague_means(cfg)[:2] == pytest.approx(totals["montague"][:2])


def test_synchronous_policies_curtail_both_parties_at_every_stage():
    lower, upper = get_bounds("ffmp_sync")
    for dv in [lower, upper, *_random_vectors("ffmp_sync")]:
        totals = _totals("ffmp_sync", dv)
        steps = {party: np.diff(np.concatenate([[0.0], values]))
                 for party, values in totals.items()}
        assert (steps["nyc"] >= SYNC_MIN_NYC_STEP - 1e-12).all()
        assert (steps["montague"] > 0.0).all()
        assert totals["montague"] / totals["nyc"] == pytest.approx(SYNC_MONTAGUE_RATIOS)
        assert totals["nyc"][-1] <= 0.50 + 1e-12


def test_asynchronous_policies_can_curtail_one_party_fully_at_the_first_stage():
    for nyc, montague in (((0.5,) * 3, (0.0,) * 3), ((0.0,) * 3, (0.45,) * 3)):
        dv = _async_dv(nyc, montague)
        lower, upper = get_bounds("ffmp_async")
        assert ((lower <= dv) & (dv <= upper)).all()
        cfg = dvs_to_config(dv, "ffmp_async")
        assert 1.0 - _nyc_factors(cfg) == pytest.approx(nyc)
        assert 1.0 - _montague_means(cfg)[:2] == pytest.approx(montague[:2])


def test_every_synchronous_policy_is_an_asynchronous_policy():
    s_lower, s_upper = get_bounds("ffmp_sync")
    lower, upper = get_bounds("ffmp_async")
    for dv in [s_lower, s_upper, *_random_vectors("ffmp_sync")]:
        equivalent = sync_to_async(dv)
        assert ((lower <= equivalent) & (equivalent <= upper + 1e-12)).all()
        a, b = dvs_to_config(dv, "ffmp_sync"), dvs_to_config(equivalent, "ffmp_async")
        for table in ("mrf_factors_monthly_df", "mrf_factors_daily_df"):
            x, y = (getattr(c, table).select_dtypes("number").to_numpy(dtype=float)
                    for c in (a, b))
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
        np.testing.assert_allclose(_nyc_factors(a), _nyc_factors(b), rtol=0, atol=1e-12)


def test_weakest_synchronous_l5_leaves_the_montague_summer_target_uncut():
    """Synchrony is defined on the annual mean: below an NYC total of about 0.177
    the cap holds the May to August L5 target at its normal value."""
    cfg = dvs_to_config(get_bounds("ffmp_sync")[0], "ffmp_sync")
    row = np.asarray(cfg.get_mrf_factor_profile(
        "level5_factor_mrf_delMontague", daily=False), dtype=float)
    assert (row[4:8] == 1.0).all()
    assert row.mean() < 1.0
