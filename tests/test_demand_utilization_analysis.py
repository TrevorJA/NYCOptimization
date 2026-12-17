"""
tests/test_demand_utilization_analysis.py - The utilization axis in the analysis layer.

The NYC entitlement-utilization factor ``u`` is appended to a staged E_test as
separate ``forcing_profiles.npz`` keys (never a column of ``theta_params``).
These tests pin the plumbing that carries it from the staged npz into the
analysis layer, on metadata-only fixtures (a real ``_meta.json`` +
``forcing_profiles.npz`` pair, as ``tests/test_etest.py`` stages):

  1. ``load_etest_sample`` exposes ``u``, ``k``, ``k_clipped`` strided like
     ``theta`` when present and nothing extra for a legacy staging.
  2. ``theta_features`` returns four columns for an appended E_test and three
     for a legacy one.
  3. ``sow_demand_utilization`` joins by SOW LABEL and ``reeval_raw_meta``
     carries it (``None`` for a legacy staging).

Run:
    venv/Scripts/python.exe -m pytest tests/test_demand_utilization_analysis.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
import src.demand_utilization as du  # noqa: E402
import src.factor_mapping as fm  # noqa: E402
import src.reeval_core as rc  # noqa: E402
from src.plotting.forcing_space import load_etest_sample  # noqa: E402

THETA_NAMES = ["m", "r1", "r2"]


# ---------------------------------------------------------------------------
# Staging helper
# ---------------------------------------------------------------------------

def _stage(root: Path, slug: str, *, n_theta: int, r: int, u=None, years: int = 10,
           subset_of: str | None = None) -> Path:
    """Stage ``_meta.json`` + ``forcing_profiles.npz``; ``u`` appends the factor."""
    d = root / slug
    d.mkdir(parents=True, exist_ok=True)
    n = n_theta * r
    meta = {
        "slug": slug, "kind": "forcing_pool", "population": "du_forced",
        "generator": "kn", "seed_domain": "etest:kn", "theta_sampler": "lhs",
        "n_realizations": n, "n_forcing_profiles": n_theta,
        "realizations_per_profile": r, "realization_years": years, "n_years": years,
        "start_date": config.ENSEMBLE_START_DATE,
    }
    if subset_of:
        meta["subset_of"] = subset_of
    (d / "_meta.json").write_text(json.dumps(meta))
    theta = np.column_stack([
        np.linspace(-0.2, 0.25, n_theta),       # m
        np.linspace(0.05, 0.35, n_theta),       # r1
        np.linspace(0.02, 0.30, n_theta),       # r2
    ])
    payload = {
        "realization_ids": np.arange(n),
        "theta_params": np.repeat(theta, r, axis=0),
        "theta_param_names": np.array(THETA_NAMES),
        "mean_factor_a": np.ones((n, 12)),
        "theta_sampler": "lhs",
        "n_forcing_profiles": n_theta,
        "realizations_per_profile": r,
    }
    if u is not None:
        u = np.asarray(u, dtype=float)
        assert len(u) == n_theta
        k, clipped = np.where(u >= 0.99, du.DEMAND_SCALE_MAX, 1.0 + u), u >= 0.99
        payload["demand_utilization"] = np.repeat(u, r)
        payload["demand_scale_k"] = np.repeat(k, r)
        payload["demand_scale_clipped"] = np.repeat(clipped, r)
        payload["demand_utilization_bounds"] = np.array(du.DEMAND_UTILIZATION_BOUNDS)
    np.savez(d / "forcing_profiles.npz", **payload)
    return d


U6 = np.array([0.46, 0.55, 0.65, 0.75, 0.85, 0.995])


# ---------------------------------------------------------------------------
# 1 + 2. load_etest_sample / theta_features
# ---------------------------------------------------------------------------

def test_load_etest_sample_exposes_u_strided_like_theta(tmp_path):
    d = _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3, u=U6)
    s = load_etest_sample(d)
    assert s["theta"].shape == (6, 3) and s["n_sow"] == 6
    assert np.allclose(s["u"], U6)
    assert s["k"].shape == (6,) and s["k_clipped"].dtype == bool
    assert s["k_clipped"].tolist() == [False] * 5 + [True]
    assert s["theta_names"] == THETA_NAMES, "u is never a theta column"


def test_load_etest_sample_legacy_staging_has_no_u(tmp_path):
    d = _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3)
    s = load_etest_sample(d)
    assert "u" not in s and "k" not in s and "k_clipped" not in s


def test_theta_features_four_columns_when_appended(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3, u=U6)
    X, names = fm.theta_features("etest_kn_10yr_n18")
    assert names == ["em", "r1", "r2", "u"]
    assert X.shape == (6, 4)
    assert np.allclose(X[:, 3], U6)
    assert np.allclose(X[:, 0], np.exp(np.linspace(-0.2, 0.25, 6)))


def test_theta_features_three_columns_for_a_legacy_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3)
    X, names = fm.theta_features("etest_kn_10yr_n18")
    assert names == ["em", "r1", "r2"] and X.shape == (6, 3)


# ---------------------------------------------------------------------------
# 3. sow_demand_utilization + reeval_raw_meta
# ---------------------------------------------------------------------------

def test_sow_demand_utilization_joins_by_label(tmp_path, monkeypatch):
    from src.ensembles import get_ensemble_spec

    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3, u=U6)
    spec = get_ensemble_spec("etest_kn_10yr_n18")
    out = rc.sow_demand_utilization(spec, [5, 0, 2])
    assert out == {"5": pytest.approx(U6[5]), "0": pytest.approx(U6[0]),
                   "2": pytest.approx(U6[2])}
    with pytest.raises(KeyError):
        rc.sow_demand_utilization(spec, [0, 6])          # SOW 6 does not exist


def test_sow_demand_utilization_is_none_for_legacy_and_single_trace(tmp_path, monkeypatch):
    from src.ensembles import get_ensemble_spec

    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3)
    assert rc.sow_demand_utilization(get_ensemble_spec("etest_kn_10yr_n18"), [0, 1]) is None
    assert rc.sow_demand_utilization(get_ensemble_spec("historic_single"), [0]) is None
    assert rc.sow_demand_utilization(None, [0]) is None


@pytest.mark.parametrize("with_u", [True, False])
def test_reeval_raw_meta_carries_sow_demand_utilization(tmp_path, monkeypatch, with_u):
    from src.ensembles import get_ensemble_spec

    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage(tmp_path, "etest_kn_10yr_n18", n_theta=6, r=3, u=U6 if with_u else None)
    spec = get_ensemble_spec("etest_kn_10yr_n18")
    obj = SimpleNamespace(name="A", sat_threshold=0.9, sat_kind="ge",
                          direction="maximize", unit_operator=object())
    monkeypatch.setattr(rc, "resolve_reeval", lambda *a, **k: ([obj], spec, True))
    meta = rc.reeval_raw_meta("ffmp_async", 1)
    assert meta["sow_labels"] == list(range(6))
    if with_u:
        assert meta["sow_demand_utilization"] == {
            str(g): pytest.approx(U6[g]) for g in range(6)}
        json.dumps(meta)                                   # JSON-serializable
    else:
        assert meta["sow_demand_utilization"] is None

