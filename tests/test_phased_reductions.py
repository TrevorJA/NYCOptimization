"""Tests for the asynchronous and synchronous phased-reduction formulations.

Every NYC and Montague variable is a step: the further reduction made on entry to
a drought stage, in percent of the normal value. ``ffmp_sync`` requires a minimum step of both at every stage;
``ffmp_async`` does not, and applies a smaller step as none. Covers the bounds,
the decode into the model tables, the rules each formulation guarantees for every
in-bounds vector, and the nesting of synchronous in asynchronous policies.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.formulations import (
    get_baseline_values,
    get_bounds,
    get_formulation,
    get_var_names,
    n_zones_of,
)
from src.formulations.ffmp import MIN_REDUCTION_STEP
from src.simulation import (
    _get_cached_defaults,
    compute_constraint_violations,
    dvs_to_config,
)

FORMULATIONS = ("ffmp_async", "ffmp_sync")
STAGES = ("L3", "L4", "L5")
NYC = [f"nyc_allocation_reduction_{s}" for s in STAGES]
MONTAGUE = [f"montague_flow_target_reduction_{s}" for s in STAGES]
NAMES = get_var_names("ffmp_async")


def _random_vectors(formulation, n=20, seed=11):
    lower, upper = get_bounds(formulation)
    rng = np.random.default_rng(seed)
    return lower + rng.uniform(size=(n, lower.size)) * (upper - lower)


def _applied_totals(cfg):
    """Total NYC and Montague reductions (%) at L3, L4, L5 read from the model tables."""
    levels = ("level3", "level4", "level5")
    nyc = [1.0 - float(cfg.constants[f"{lvl}_factor_delivery_nyc"]) for lvl in levels]
    montague = [1.0 - np.mean(cfg.get_mrf_factor_profile(
        f"{lvl}_factor_mrf_delMontague", daily=False)) for lvl in levels]
    return 100.0 * np.array([nyc, montague])


def _steps(cfg):
    return np.diff(_applied_totals(cfg), axis=1, prepend=0.0)


def _dv(nyc, montague):
    dv = get_baseline_values("ffmp_async").copy()
    for names, steps in ((NYC, nyc), (MONTAGUE, montague)):
        for name, step in zip(names, steps):
            dv[NAMES.index(name)] = step
    return dv


def test_formulations_differ_only_in_the_lower_bound_of_the_steps():
    a, s = (get_formulation(f)["decision_variables"] for f in FORMULATIONS)
    assert len(a) == 32 and list(a) == list(s)
    uppers = dict(zip(NYC + MONTAGUE, (25.0, 20.0, 10.0, 15.0, 15.0, 10.0)))
    for name in a:
        if name in uppers:
            assert a[name]["bounds"] == [0.0, uppers[name]]
            assert s[name]["bounds"] == [MIN_REDUCTION_STEP, uppers[name]]
            # Room to move on both sides of the current FFMP.
            assert MIN_REDUCTION_STEP < a[name]["baseline"] < uppers[name]
            assert a[name]["baseline"] == s[name]["baseline"]
        else:
            assert a[name] == s[name]


def test_names_that_are_not_registered_are_refused():
    for name in ("ffmp", "ffmp_synchronous", "ffmp_1"):
        with pytest.raises(ValueError, match="Unknown formulation"):
            get_formulation(name)
    assert n_zones_of("ffmp_10") == 10
    assert n_zones_of("ffmp_sync") is None


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_current_ffmp_is_feasible_and_reproduced(formulation):
    dv = get_baseline_values(formulation)
    lower, upper = get_bounds(formulation)
    assert ((lower <= dv) & (dv <= upper)).all()
    assert compute_constraint_violations(dv, formulation) == [0.0]
    cfg, ref = dvs_to_config(dv, formulation), _get_cached_defaults()
    np.testing.assert_allclose(_applied_totals(cfg), _applied_totals(ref),
                               rtol=0, atol=1e-10)
    # 680 / 560 / 520 mgd and 1,650 / 1,550 / 1,471 cfs (annual mean).
    assert 800 * (1 - _applied_totals(cfg)[0] / 100) == pytest.approx([680, 560, 520])
    assert 1750 * (1 - _applied_totals(cfg)[1] / 100) == pytest.approx(
        [1650, 1550, 1470.83], abs=0.01)


def test_synchronous_policies_reduce_both_quantities_at_every_stage():
    lower, upper = get_bounds("ffmp_sync")
    for dv in [lower, upper, *_random_vectors("ffmp_sync")]:
        assert (_steps(dvs_to_config(dv, "ffmp_sync")) >= MIN_REDUCTION_STEP - 1e-9).all()


def test_asynchronous_steps_are_zero_or_at_least_the_minimum():
    for dv in _random_vectors("ffmp_async"):
        steps = _steps(dvs_to_config(dv, "ffmp_async"))
        assert ((np.abs(steps) < 1e-9) | (steps >= MIN_REDUCTION_STEP - 1e-9)).all()
    steps = _steps(dvs_to_config(_dv((2.0, 3.0, 0.0), (0.0, 1.0, 10.0)), "ffmp_async"))
    assert steps == pytest.approx(np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 10.0]]))


def test_asynchronous_policies_can_leave_one_quantity_unreduced():
    cfg = dvs_to_config(_dv((25.0, 20.0, 10.0), (0.0,) * 3), "ffmp_async")
    assert _applied_totals(cfg)[0] == pytest.approx([25.0, 45.0, 55.0])
    for lvl in ("level3", "level4", "level5"):
        row = np.asarray(cfg.get_mrf_factor_profile(
            f"{lvl}_factor_mrf_delMontague", daily=False), dtype=float)
        assert row == pytest.approx(np.ones(12)), lvl
    cfg = dvs_to_config(_dv((0.0,) * 3, (15.0, 15.0, 10.0)), "ffmp_async")
    assert _applied_totals(cfg) == pytest.approx(
        np.array([[0.0, 0.0, 0.0], [15.0, 30.0, 40.0]]))


def test_every_synchronous_policy_is_the_same_asynchronous_policy():
    lower, upper = get_bounds("ffmp_async")
    s_lower, s_upper = get_bounds("ffmp_sync")
    for dv in [s_lower, s_upper, *_random_vectors("ffmp_sync")]:
        assert ((lower <= dv) & (dv <= upper)).all()
        a, b = dvs_to_config(dv, "ffmp_sync"), dvs_to_config(dv, "ffmp_async")
        assert np.array_equal(_applied_totals(a), _applied_totals(b))
