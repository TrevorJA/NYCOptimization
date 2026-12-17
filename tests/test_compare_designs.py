"""tests/test_compare_designs.py - Cross-design comparison machinery.

Builds a small SYNTHETIC multi-design re-eval tree in ``tmp_path`` -- several
campaign designs x draws x seeds, each with its own per-SOW (S, G, M) matrix in
the unified-metric-currency long format -- runs ``src.robustness`` over it to
produce the per-run artifacts exactly as workflow steps 10 + 11 would, then drives
``scripts/main/compare_designs.run_comparison`` on it.

Asserts that the deliverables are produced with the right shapes:
  1. the satisficing-threshold sweep (one row per run per stringency level, plus
     the registry-default level) and its design x stringency matrix;
  2. the design-ranking rank-agreement curve (Kendall tau_b vs the default);
  3. the cross-design scorecard aggregation + design-ranking stability matrix;
  4. the nested variance components: with K > 1 draws (as in this synthetic
     tree) the draw is the unit of analysis (effective n = K, not K*S); the
     campaign's K = 1 falls back to the seed unit (campaign_design.md;
     tests/test_campaign_design.py);
  5. the raw performance distributions, degeneracy flags and pooled attainability
     (per E_test SOW).

Also covers the two traps the machinery must not fall into: the stringency knob
must be monotone (a tighter criterion cannot make more SOWs satisfice), and a
design with no outputs must warn and be skipped rather than crash.

Run:
    venv/bin/python -m pytest tests/test_compare_designs.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import src.robustness as rob  # noqa: E402
from src.scenario_designs import campaign_designs  # noqa: E402


def _load_compare_designs():
    """Import scripts/main/compare_designs.py (not an importable package path)."""
    path = PROJECT_DIR / "scripts" / "main" / "compare_designs.py"
    spec = importlib.util.spec_from_file_location("compare_designs", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compare_designs"] = mod
    spec.loader.exec_module(mod)
    return mod


cd = _load_compare_designs()


@pytest.fixture(scope="module", autouse=True)
def _eps_only_ladder():
    """Pin the tolerance sweep to the eps-only ladder for every test here.

    ``regret_tolerance_sweep`` defaults to the pass-A adopted floors, which on a
    dev machine may exist under ``outputs/supplemental``; the fixtures are
    calibrated in epsilon units and real floors leaking in would saturate them.
    """
    mp = pytest.MonkeyPatch()
    mp.setattr(rob, "adopted_floors", lambda: None)
    yield
    mp.undo()


###############################################################################
# Synthetic multi-design re-eval tree
###############################################################################

FORMULATION = "ffmp_async"
SLUG_BASE = f"{FORMULATION}_obj2"
TAG = "etest_synthetic"
N_SOL = 8
DRAWS, SEEDS = (0, 1), (0, 1)
#: The cube's rows are per-SOW annual-unit objective values: N_SOW deeply
#: uncertain states, each the pool of R_PER_SOW realizations' unit-years (the
#: pooling already happened at persist time; the scorer only sees the SOWs).
N_SOW, R_PER_SOW = 15, 3
#: Between-SOW (deep-uncertainty) spread and residual per-SOW estimator noise.
#: The SOW spread must straddle the criterion, or every state lands on the same
#: side of it and the primary metric saturates at 1.0 for every run.
SOW_SPREAD, CELL_NOISE = 0.30, 0.10

#: A: maximize / "ge"; B: minimize / "le". Thresholds sit mid-distribution so the
#: stringency sweep spans both saturated and starved ends.
META = {
    "is_ensemble": True,
    "obj_names": ["A", "B"],
    "thresholds": {"A": 0.50, "B": 0.50},
    "kinds": {"A": "ge", "B": "le"},
    "directions": {"A": "maximize", "B": "minimize"},
    "sow_labels": list(range(N_SOW)),
    "n_sow": N_SOW,
    "realizations_per_sow": R_PER_SOW,
    "substrate": "sow_annual_unit",
}


def _write_run(out_dir: Path, rng: np.random.Generator, quality: float) -> None:
    """Write one run's per-SOW matrix + meta, then score it with src.robustness.

    ``quality`` shifts the design's whole cube, so designs are separable and the
    design ranking is well-defined. Each SOW carries a forcing offset shared by
    both objectives (one state of the world is good or bad for both) plus a
    small independent estimator noise per cell.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sow_shift = rng.normal(0.0, SOW_SPREAD, size=N_SOW)
    records = []
    for sid in range(N_SOL):
        # A spread across solutions so "best" and "median" solutions differ.
        a_loc = quality + 0.06 * sid
        b_loc = 1.0 - quality - 0.06 * sid
        for g in range(N_SOW):
            shift = float(sow_shift[g])
            a = rng.normal(a_loc + shift, CELL_NOISE)
            b = rng.normal(b_loc - shift, CELL_NOISE)
            records.append((sid, g, "A", float(np.clip(a, 0, 1))))
            records.append((sid, g, "B", float(np.clip(b, 0, 1))))
    pd.DataFrame(records, columns=["solution_id", "sow_id", "objective",
                                   "value"]).to_csv(
        out_dir / "reeval_raw.csv.gz", index=False, compression="gzip")
    meta = dict(META, solution_ids=list(range(N_SOL)), n_solutions=N_SOL,
                n_realizations=N_SOW * R_PER_SOW)
    (out_dir / "reeval_raw_meta.json").write_text(json.dumps(meta))
    rob.run(out_dir, metrics=("satisficing_multivariate_sow",
                              "satisficing_univariate_sow",
                              "laplace_mean", "maximin"))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """A 4-design x 2-draw x 2-seed synthetic re-eval tree + the comparison outputs."""
    root = tmp_path_factory.mktemp("outputs")
    designs = campaign_designs()[:4]
    assert len(designs) >= 3, "design-ranking tau_b needs >= 3 campaign designs"
    rng = np.random.default_rng(7)
    for di, design in enumerate(designs):
        for draw in DRAWS:
            slug = SLUG_BASE if draw == 0 else f"{SLUG_BASE}_d{draw}"
            for seed in SEEDS:
                _write_run(
                    root / design / slug / "reeval" / TAG / f"seed_{seed:02d}",
                    rng, quality=0.30 + 0.10 * di + 0.01 * draw,
                )
    table_dir = root / "_comparison"
    fig_dir = root / "_figures"
    written = cd.run_comparison(
        formulation=FORMULATION, reeval_tag=TAG, outputs_root=root,
        table_dir=table_dir, fig_dir=fig_dir,
    )
    return {"root": root, "designs": designs, "written": written,
            "table_dir": table_dir, "fig_dir": fig_dir}


def _read(tree, key) -> pd.DataFrame:
    return pd.read_csv(tree["written"][key])


###############################################################################
# Discovery
###############################################################################

def test_discovery_finds_every_design_draw_seed(tree):
    runs = cd.discover_runs(FORMULATION, TAG, outputs_root=tree["root"])
    assert len(runs) == len(tree["designs"]) * len(DRAWS) * len(SEEDS)
    assert {r.design for r in runs} == set(tree["designs"])
    assert {r.draw for r in runs} == set(DRAWS)      # parsed from the _d{k} slug token
    assert {r.seed for r in runs} == set(SEEDS)      # parsed from the seed_NN subdir


def test_missing_design_warns_and_is_skipped(tree, tmp_path):
    empty = tmp_path / "empty_outputs"
    (empty / tree["designs"][0]).mkdir(parents=True)
    with pytest.warns(UserWarning):
        runs = cd.discover_runs(FORMULATION, TAG, outputs_root=empty)
    assert runs == []


###############################################################################
# 1. Threshold sweep (the deliverable)
###############################################################################

def test_threshold_sweep_shape(tree):
    sweep = _read(tree, "design_threshold_sweep")
    n_runs = len(tree["designs"]) * len(DRAWS) * len(SEEDS)
    assert len(sweep) == n_runs * (len(cd.STRINGENCY_GRID) + 1)   # grid + default
    assert sweep["is_default"].sum() == n_runs
    assert set(sweep.columns) == {"design", "draw", "seed", "stringency",
                                  "is_default", "best", "median"}
    grid = sweep.loc[~sweep["is_default"], "best"]
    assert grid.between(0.0, 1.0).all()


def test_stringency_matrix_shape(tree):
    mat = _read(tree, "design_stringency_matrix")
    # One row per (statistic, design); one column per stringency level.
    assert len(mat) == 2 * len(tree["designs"])
    assert set(mat["statistic"]) == {"best", "median"}
    qcols = [c for c in mat.columns if c not in ("design", "statistic")]
    assert len(qcols) == len(cd.STRINGENCY_GRID)


def test_sweep_is_monotone_in_stringency(tree):
    """A tighter criterion can never let MORE SOWs satisfice."""
    mat = _read(tree, "design_stringency_matrix")
    mat = mat[mat["statistic"] == "best"]
    qcols = sorted((c for c in mat.columns if c not in ("design", "statistic")),
                   key=float)
    for _, row in mat.iterrows():
        v = row[qcols].to_numpy(dtype=float)
        assert np.all(np.diff(v) <= 1e-9), f"non-monotone sweep for {row['design']}"


def test_rank_agreement_shape_and_range(tree):
    agr = _read(tree, "design_rank_agreement")
    assert len(agr) == 2 * len(cd.STRINGENCY_GRID)     # best + median statistics
    assert set(agr["statistic"]) == {"best", "median"}
    assert (agr["n_designs"] == len(tree["designs"])).all()
    tau = agr["tau_b_vs_default"].dropna()
    assert tau.between(-1.0, 1.0).all()


def test_default_thresholds_located_on_the_stringency_axis(tree):
    d = _read(tree, "default_thresholds")
    assert set(d["objective"]) == {"A", "B"}
    assert d["default_stringency"].between(0.0, 1.0).all()


def test_primary_metric_is_the_sow_unit():
    """The adopted robustness unit, pinned so it cannot drift silently.

    Realizations sharing a theta are not independent and E_test carries no
    probability measure over the forcing space, so the headline count is over
    STATES: each SOW's realizations pool their unit-years through the §2 unit
    operators and the criterion counts SOWs (objective_definitions.md §3).
    """
    assert cd.PRIMARY_METRIC == "sat_multivariate_sow"


def test_threshold_sweep_refuses_a_single_trace_cube(tmp_path):
    """A cube with no SOW axis (single-trace re-eval) -> raise. The primary
    metric is a fraction of SOWs, so sweeping it over one trace would trace a
    different quantity than the headline."""
    st_meta = dict(META, is_ensemble=False, sow_labels=[0], n_sow=1,
                   realizations_per_sow=None)
    records = [(0, 0, obj, 0.6) for obj in ("A", "B")]
    pd.DataFrame(records, columns=["solution_id", "sow_id", "objective",
                                   "value"]).to_csv(
        tmp_path / "reeval_raw.csv.gz", index=False, compression="gzip")
    (tmp_path / "reeval_raw_meta.json").write_text(json.dumps(
        dict(st_meta, solution_ids=[0], n_solutions=1, n_realizations=1)))

    run = cd.ReevalRun(design="d", slug=SLUG_BASE, draw=0, seed=0, path=tmp_path)
    with pytest.raises(ValueError, match="no SOW axis"):
        cd.threshold_sweep([run], {"A": np.array([0.5]), "B": np.array([0.5])},
                           {"A": "ge", "B": "le"}, grid=(0.5,))


###############################################################################
# 2. Scorecard aggregation, design ranking stability, variance components
###############################################################################

def test_design_summary_shape(tree):
    s = _read(tree, "design_summary")
    n_runs = len(tree["designs"]) * len(DRAWS) * len(SEEDS)
    metrics = s["metric"].nunique()
    assert len(s) == n_runs * metrics
    assert cd.PRIMARY_METRIC in set(s["metric"])
    assert {"design", "draw", "seed", "metric", "best", "median",
            "higher_better"} <= set(s.columns)
    # best >= median for a higher-better metric, by construction.
    hb = s[s["higher_better"]]
    assert (hb["best"] >= hb["median"] - 1e-9).all()


def test_design_ranking_stability_is_square_over_metrics(tree):
    tau = pd.read_csv(tree["written"]["design_ranking_stability"], index_col=0)
    assert tau.shape[0] == tau.shape[1] > 1
    assert list(tau.index) == list(tau.columns)
    assert np.allclose(np.diag(tau.to_numpy(dtype=float)), 1.0)
    assert cd.PRIMARY_METRIC in tau.columns
    off = tau.to_numpy(dtype=float)[~np.eye(len(tau), dtype=bool)]
    assert np.nanmin(off) >= -1.0 and np.nanmax(off) <= 1.0


def test_variance_components_draw_is_the_unit_of_analysis(tree):
    vc = _read(tree, "design_variance_components")
    anova = vc[(vc["method"] == "anova") & (vc["statistic"] == "best")]
    assert len(anova) == 3
    comps = list(anova["component"])
    assert comps[0].startswith("design")
    assert comps[1].startswith("draw(design)")
    assert comps[2].startswith("seed(draw)")

    n_designs = len(tree["designs"])
    n_draws = n_designs * len(DRAWS)
    n_obs = n_draws * len(SEEDS)
    assert int(anova.iloc[0]["df"]) == n_designs - 1
    assert int(anova.iloc[1]["df"]) == n_draws - n_designs
    assert int(anova.iloc[2]["df"]) == n_obs - n_draws
    # The design F-test denominator is the DRAW mean-square: F = MS_design / MS_draw.
    f = float(anova.iloc[0]["f_stat"])
    assert f == pytest.approx(float(anova.iloc[0]["ms"]) / float(anova.iloc[1]["ms"]))
    assert np.isfinite(float(anova.iloc[0]["p_value"]))
    # Effective n is the draw count, and the note says so out loud.
    assert f"effective n = {n_draws} draws" in anova.iloc[0]["note"]
    assert int(anova.iloc[1]["n"]) == n_draws

    # statsmodels is installed in this venv, so the MixedLM rows must be present.
    pytest.importorskip("statsmodels")
    mixed = vc[(vc["method"] == "mixedlm") & (vc["statistic"] == "best")]
    assert len(mixed) == 2
    assert mixed["var_component"].notna().all()


###############################################################################
# 3. Raw distributions + degeneracy screen
###############################################################################

def test_performance_distributions_shape(tree):
    perf = _read(tree, "design_performance_quantiles")
    # one row per (design, objective, solution_group)
    assert len(perf) == len(tree["designs"]) * 2 * 2
    assert set(perf["solution_group"]) == {"best", "median"}
    assert {"q05", "q25", "q50", "q75", "q95"} <= set(perf.columns)
    assert (perf["q05"] <= perf["q50"] + 1e-9).all()
    assert (perf["q50"] <= perf["q95"] + 1e-9).all()


def test_degeneracy_flags_table_exists(tree):
    flags = _read(tree, "degeneracy_flags")
    assert list(flags.columns) == ["flag", "objective", "design", "value", "detail"]


def test_saturated_objective_is_flagged(tmp_path):
    """An objective every design satisfices ~always is non-discriminating."""
    root = tmp_path / "sat_outputs"
    designs = campaign_designs()[:3]
    rng = np.random.default_rng(3)
    for design in designs:
        d = root / design / SLUG_BASE / "reeval" / TAG / "seed_00"
        d.mkdir(parents=True)
        records = []
        for sid in range(4):
            for g in range(N_SOW):
                # A is always far above its threshold -> saturated.
                records.append((sid, g, "A", float(rng.uniform(0.95, 1.0))))
                records.append((sid, g, "B", float(rng.uniform(0.0, 1.0))))
        pd.DataFrame(records, columns=["solution_id", "sow_id",
                                       "objective", "value"]).to_csv(
            d / "reeval_raw.csv.gz", index=False, compression="gzip")
        (d / "reeval_raw_meta.json").write_text(
            json.dumps(dict(META, solution_ids=list(range(4)))))
        rob.run(d, metrics=("satisficing_multivariate_sow",
                            "satisficing_univariate_sow",
                            "laplace_mean", "maximin"))
    written = cd.run_comparison(
        formulation=FORMULATION, reeval_tag=TAG, outputs_root=root,
        table_dir=root / "_c", fig_dir=root / "_f")
    flags = pd.read_csv(written["degeneracy_flags"])
    sat = flags[flags["flag"] == "saturated_objective"]
    assert set(sat["objective"]) == {"A"}


###############################################################################
# 4. Attainability
###############################################################################

def test_attainability_has_a_pooled_row(tree):
    a = _read(tree, "design_attainability")
    assert len(a) == len(tree["designs"]) + 1
    assert "POOLED_ALL_DESIGNS" in set(a["design"])
    pooled = a[a["design"] == "POOLED_ALL_DESIGNS"].iloc[0]
    assert pooled["n_sow"] == N_SOW          # the attainability unit is the SOW
    assert 0.0 <= pooled["frac_attainable"] <= 1.0
    assert pooled["frac_unwinnable"] == pytest.approx(1 - pooled["frac_attainable"])
    # Pooling across designs can only ADD attainable SOWs.
    per_design = a[a["design"] != "POOLED_ALL_DESIGNS"]
    assert pooled["n_attainable"] >= per_design["n_attainable"].max()
    assert {"unmet__A", "unmet__B"} <= set(a.columns)
    # The per-run artifact the aggregation reads is keyed by sow_id.
    some_run = cd.discover_runs(FORMULATION, TAG, outputs_root=tree["root"])[0]
    per_run = pd.read_csv(some_run.path / "robustness_attainability.csv")
    assert "sow_id" in per_run.columns
    assert list(per_run["sow_id"]) == list(range(N_SOW))


###############################################################################
# Figures
###############################################################################

def test_figures_written(tree):
    for key in ("fig_threshold_sweep", "fig_design_ranking_stability",
                "fig_performance_distributions"):
        p = Path(tree["written"][key])
        assert p.exists() and p.stat().st_size > 0


def test_regret_artifacts_absent_without_a_baseline(tree):
    """No status-quo cube -> no regret tables, and no crash in the satisficing half.

    RQ1 is simply unanswered in that case; the run must say so rather than emit an
    empty table that reads like a measured null.
    """
    assert "design_regret_tolerance_sweep" not in tree["written"]
    assert "design_regret_by_severity" not in tree["written"]
    # No staged utilization factor on the configured E_test -> no utilization tables.
    assert "design_regret_by_utilization" not in tree["written"]
    assert "design_rescoring_by_utilization_band" not in tree["written"]


###############################################################################
# Incumbent-relative regret (RQ1)
###############################################################################
# A second synthetic tree, with a status-quo baseline, using REAL annual-unit
# objective names so the tolerance ladder resolves against the registered
# ANNUAL epsilons rather than being stubbed.

REG_TAG = "etest_synthetic_regret"
REG_OBJS = ["nyc_delivery_reliability_annual", "downstream_flood_exceedance_annual"]
REG_N_SOW, REG_R, REG_N_SOL = 6, 2, 4

REG_META = {
    "is_ensemble": True,
    "obj_names": REG_OBJS,
    "thresholds": {REG_OBJS[0]: 0.87, REG_OBJS[1]: 1.17},
    "kinds": {REG_OBJS[0]: "ge", REG_OBJS[1]: "le"},
    "directions": {REG_OBJS[0]: "maximize", REG_OBJS[1]: "minimize"},
    "sow_labels": list(range(REG_N_SOW)),
    "n_sow": REG_N_SOW,
    "realizations_per_sow": REG_R,
    "substrate": "sow_annual_unit",
}

#: The incumbent, flat across every SOW: reliability 0.87, flood 1.0 ft-days/yr.
REG_BASELINE = (0.87, 1.0)

#: Per-SOW values of a high-regret vs a low-regret SOW. The shortfalls against the
#: incumbent (0.27 reliability, 3.5 ft-days) exceed even k = 10 tolerance
#: rungs on the ANNUAL epsilons (10 * 0.02 = 0.2; 10 * 0.3 = 3.0), so the
#: tolerance sweep cannot saturate and its monotonicity is tested on a live
#: curve.
REG_BAD = (0.60, 4.50)
REG_GOOD = (0.95, 0.40)


def _write_regret_run(out_dir: Path, harmful_sows: int) -> None:
    """One run whose solutions incur regret in ``harmful_sows`` of the SOWs.

    Solution ``sid`` incurs regret in the first ``max(0, harmful_sows - sid)``
    SOWs, so the per-run "best" policy is well defined and designs are
    separable.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for sid in range(REG_N_SOL):
        n_bad = max(0, harmful_sows - sid)
        for sow in range(REG_N_SOW):
            # Worse than the incumbent on BOTH objectives in a high-regret SOW.
            rel, flood = REG_BAD if sow < n_bad else REG_GOOD
            records.append((sid, sow, REG_OBJS[0], rel))
            records.append((sid, sow, REG_OBJS[1], flood))
    pd.DataFrame(records, columns=["solution_id", "sow_id", "objective",
                                   "value"]).to_csv(
        out_dir / "reeval_raw.csv.gz", index=False, compression="gzip")
    (out_dir / "reeval_raw_meta.json").write_text(json.dumps(
        dict(REG_META, solution_ids=list(range(REG_N_SOL)),
             n_solutions=REG_N_SOL, n_realizations=REG_N_SOW * REG_R)))

    bdir = out_dir / "baseline"
    bdir.mkdir(exist_ok=True)
    brecords = [(0, sow, obj, val)
                for sow in range(REG_N_SOW)
                for obj, val in zip(REG_OBJS, REG_BASELINE)]
    pd.DataFrame(brecords, columns=["solution_id", "sow_id", "objective",
                                    "value"]).to_csv(
        bdir / "reeval_raw.csv.gz", index=False, compression="gzip")
    (bdir / "reeval_raw_meta.json").write_text(json.dumps(
        dict(REG_META, solution_ids=[0], n_solutions=1,
             n_realizations=REG_N_SOW * REG_R)))

    # Score it exactly as workflow step 11 would, so the scorecard carries the
    # regret columns the comparison layer and the plane figure read.
    rob.run(out_dir, baseline_dir=bdir,
            metrics=("satisficing_multivariate_sow", "satisficing_univariate_sow",
                     "regret_magnitudes", "regret_frequencies"))


@pytest.fixture(scope="module")
def regret_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("outputs_regret")
    designs = campaign_designs()[:2]
    slug = f"{FORMULATION}_obj2"
    for di, design in enumerate(designs):
        _write_regret_run(
            root / design / slug / "reeval" / REG_TAG / "seed_00",
            harmful_sows=3 - di,          # design 0 incurs regret more often
        )
    runs = cd.discover_runs(FORMULATION, REG_TAG, None, root)
    return {"root": root, "designs": designs, "runs": runs}


def test_regret_sweep_covers_every_run_and_tolerance(regret_tree):
    sweep = cd.regret_tolerance_sweep(regret_tree["runs"])
    assert not sweep.empty
    assert len(sweep) == len(regret_tree["runs"]) * len(cd.REGRET_TAU_GRID)
    assert set(sweep["tau_k"]) == set(float(k) for k in cd.REGRET_TAU_GRID)
    assert ((sweep["best"] >= 0) & (sweep["best"] <= 1)).all()


def test_no_harm_frequency_is_monotone_in_the_tolerance(regret_tree):
    """A wider tolerance cannot make FEWER states of the world low-regret."""
    sweep = cd.regret_tolerance_sweep(regret_tree["runs"])
    for (design, draw, seed), g in sweep.groupby(["design", "draw", "seed"]):
        g = g.sort_values("tau_k")
        assert (g["best"].diff().dropna() >= -1e-12).all(), (
            f"{design} draw={draw} seed={seed} is non-monotone in tau")


def test_regret_separates_designs_at_zero_tolerance(regret_tree):
    """The design that incurs regret in fewer SOWs must score higher.

    Design 0's best policy incurs regret in 0 SOWs (sid 3 of a 3-SOW regret
    run), as does design 1's -- so the discriminating statistic here is the
    MEDIAN over the run's policies, which is exactly why both are carried.
    """
    sweep = cd.regret_tolerance_sweep(regret_tree["runs"])
    at0 = sweep[sweep["tau_k"] == 0.0].set_index("design")
    d0, d1 = regret_tree["designs"][0], regret_tree["designs"][1]
    assert at0.loc[d1, "median"] > at0.loc[d0, "median"]


def test_tolerance_ladder_uses_the_registered_annual_epsilons(regret_tree):
    """tau must scale each objective by ITS OWN annual-unit just-noticeable
    difference (ENSEMBLE_OBJECTIVES epsilons -- the search calibration)."""
    from src.objectives_ensemble import ENSEMBLE_OBJECTIVES
    tau = rob.tau_ladder(REG_OBJS, k=2.0)
    assert tau[REG_OBJS[0]] == pytest.approx(
        2 * ENSEMBLE_OBJECTIVES[REG_OBJS[0]].epsilon)
    assert tau[REG_OBJS[1]] == pytest.approx(
        2 * ENSEMBLE_OBJECTIVES[REG_OBJS[1]].epsilon)
    # The fixture's shortfalls (0.27 reliability, 3.5 ft-days) are larger than
    # even k = 10 on the annual epsilons, so the sweep must NOT forgive them
    # everywhere -- otherwise this suite would be asserting monotonicity on a
    # saturated curve.
    sweep = cd.regret_tolerance_sweep(regret_tree["runs"])
    assert sweep[sweep["tau_k"] == float(max(cd.REGRET_TAU_GRID))]["median"].min() < 1.0


###############################################################################
# NYC entitlement-utilization re-scoring (the utilization leg of Text S10)
###############################################################################

U_SLUG = "etest_synthetic_regret_u"
#: One nominal u per regret-tree SOW, spread so the three bands hold two SOWs
#: each and the ten equal-width bins are hit at 0, 1, 3, 5, 7, 9.
U_BY_SOW = np.array([0.46, 0.55, 0.65, 0.75, 0.85, 0.99])


def _stage_utilization(root: Path, slug: str, u, r: int = REG_R,
                       with_u: bool = True) -> Path:
    """A metadata-only staged E_test carrying (or lacking) the utilization keys."""
    d = root / slug
    d.mkdir(parents=True, exist_ok=True)
    n_theta, n = len(u), len(u) * r
    payload = {
        "realization_ids": np.arange(n),
        "theta_params": np.repeat(np.column_stack([
            np.linspace(-0.2, 0.2, n_theta), np.full(n_theta, 0.2),
            np.full(n_theta, 0.1)]), r, axis=0),
        "theta_param_names": np.array(["m", "r1", "r2"]),
        "mean_factor_a": np.ones((n, 12)),
        "n_forcing_profiles": n_theta, "realizations_per_profile": r,
    }
    if with_u:
        payload["demand_utilization"] = np.repeat(np.asarray(u, float), r)
        payload["demand_scale_k"] = np.repeat(np.ones(n_theta), r)
        payload["demand_scale_clipped"] = np.repeat(np.zeros(n_theta, bool), r)
    np.savez(d / "forcing_profiles.npz", **payload)
    return d


class _USpec:
    inflow_type = U_SLUG


@pytest.fixture
def staged_u(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage_utilization(tmp_path, U_SLUG, U_BY_SOW)
    return tmp_path


def test_utilization_band_rescoring_shape_and_counts(regret_tree, staged_u):
    from src.demand_utilization import UTILIZATION_BAND_LABELS

    bands = cd.rescoring_by_utilization_band(regret_tree["runs"], _USpec())
    assert len(bands) == len(regret_tree["runs"]) * 3
    assert set(bands["band"]) == set(UTILIZATION_BAND_LABELS)
    assert (bands.groupby(["design", "draw", "seed"])["n_sow"].sum() == REG_N_SOW).all()
    assert (bands["n_sow"] == 2).all()                       # two SOWs per band
    assert bands["sat_best"].between(0, 1).all()
    assert bands["no_harm_tau_best"].notna().all()           # baselines staged
    assert bands["no_harm_tau_median"].between(0, 1).all()
    assert (bands["u_lo"] < bands["u_hi"]).all()


def test_regret_by_utilization_is_hand_computable(regret_tree, staged_u):
    by_u = cd.regret_by_utilization(regret_tree["runs"], _USpec(), n_bins=10)
    runs = regret_tree["runs"]
    assert len(by_u) == len(runs) * 6                        # six populated bins
    assert sorted(by_u["u_bin"].unique()) == [0, 1, 3, 5, 7, 9]
    assert (by_u["n_sow"] == 1).all()
    for name in REG_OBJS:
        for pre in ("regret_mean", "gain_mean", "regret_mean_best", "gain_mean_best"):
            assert f"{pre}__{name}" in by_u.columns

    # designs[1] was written with harmful_sows = 2: solutions 0 and 1 incur
    # regret in SOW 0 (reliability shortfall 0.87 - 0.60 = 0.27), solutions 2
    # and 3 do not, so the median over solutions in bin 0 (SOW 0) is 0.135, and
    # the max-robustness policy (solution 2, the first fully satisficing one)
    # carries zero regret there. In the last bin (SOW 5) every policy gains
    # 0.95 - 0.87 on reliability and 1.0 - 0.4 on flood.
    d1 = by_u[by_u["design"] == regret_tree["designs"][1]].set_index("u_bin")
    rel, flood = REG_OBJS
    assert d1.loc[0, f"regret_mean__{rel}"] == pytest.approx(0.135)
    assert d1.loc[0, f"regret_mean_best__{rel}"] == 0.0
    assert d1.loc[0, "best_solution_id"] == 2
    assert d1.loc[9, f"regret_mean__{rel}"] == 0.0
    assert d1.loc[9, f"gain_mean__{rel}"] == pytest.approx(0.08)
    assert d1.loc[9, f"gain_mean__{flood}"] == pytest.approx(0.6)
    assert d1.loc[9, "sat_best"] == 1.0 and d1.loc[9, "no_harm_tau_best"] == 1.0
    assert d1.loc[0, "sat_best"] == 1.0                      # solutions 2, 3 pass


def test_utilization_rescoring_skips_a_legacy_staging_with_a_warning(regret_tree,
                                                                     tmp_path,
                                                                     monkeypatch):
    import config
    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage_utilization(tmp_path, U_SLUG, U_BY_SOW, with_u=False)
    with pytest.warns(UserWarning, match="utilization"):
        assert cd.rescoring_by_utilization_band(regret_tree["runs"], _USpec()).empty
    with pytest.warns(UserWarning, match="utilization"):
        assert cd.regret_by_utilization(regret_tree["runs"], _USpec()).empty


def test_utilization_rescoring_never_aligns_by_position(regret_tree, tmp_path,
                                                        monkeypatch):
    import config
    monkeypatch.setattr(config, "STAGED_ENSEMBLE_DIR", tmp_path)
    _stage_utilization(tmp_path, U_SLUG, U_BY_SOW[:5])      # 5 SOWs vs a 6-SOW cube
    with pytest.warns(UserWarning, match="aligned by position"):
        assert cd.rescoring_by_utilization_band(regret_tree["runs"], _USpec()).empty


def test_run_comparison_writes_the_utilization_tables(regret_tree, staged_u,
                                                      tmp_path, monkeypatch):
    monkeypatch.setattr(cd.config, "REEVAL_ENSEMBLE_SPEC", _USpec())
    written = cd.run_comparison(
        formulation=FORMULATION, reeval_tag=REG_TAG, outputs_root=regret_tree["root"],
        table_dir=tmp_path / "tables", fig_dir=tmp_path / "figs")
    bands = pd.read_csv(written["design_rescoring_by_utilization_band"])
    by_u = pd.read_csv(written["design_regret_by_utilization"])
    assert len(bands) == len(regret_tree["runs"]) * 3
    assert len(by_u) == len(regret_tree["runs"]) * 6


def test_severity_decomposition_skips_when_no_forcing_is_staged(regret_tree):
    """No staged forcing profiles -> an empty frame and a warning, never a guess."""
    class _Spec:
        inflow_type = "definitely_not_a_staged_ensemble"
    with pytest.warns(UserWarning):
        out = cd.regret_by_severity(regret_tree["runs"], _Spec())
    assert out.empty


def test_plane_points_pair_both_axes_from_the_same_policy(regret_tree):
    """Robustness and low-regret must be read off ONE policy or the claim is empty."""
    loaded = cd.load_runs(regret_tree["runs"])
    pts = cd.regret_plane_points(loaded)
    assert not pts.empty
    assert {"design", "draw", "seed", "solution_id",
            "sat_multivariate_sow", "no_harm_freq_tau"} <= set(pts.columns)
    assert len(pts) == len(regret_tree["runs"]) * REG_N_SOL
    assert pts["solution_id"].nunique() == REG_N_SOL
    assert ((pts["no_harm_freq_tau"] >= 0) & (pts["no_harm_freq_tau"] <= 1)).all()


def test_regret_figures_render(regret_tree, tmp_path):
    from src.plotting import regret_summary as rs

    loaded = cd.load_runs(regret_tree["runs"])
    plane = rs.plot_regret_robustness_plane(
        cd.regret_plane_points(loaded), tmp_path / "plane", baseline_x=0.5)
    sweep = rs.plot_regret_tolerance_sweep(
        cd.regret_tolerance_sweep(regret_tree["runs"]), tmp_path / "sweep")
    decomp = rs.plot_regret_decomposition(
        regret_tree["runs"][0].path, tmp_path / "decomp")
    for p in (plane, sweep, decomp):
        assert Path(p).exists() and Path(p).stat().st_size > 0


def test_pareto_frontier_keeps_only_non_dominated_points():
    from src.plotting.regret_summary import pareto_frontier
    # (0.9, 0.1) and (0.5, 0.9) are both non-dominated; (0.4, 0.05) is dominated.
    x = np.array([0.9, 0.5, 0.4, np.nan])
    y = np.array([0.1, 0.9, 0.05, 0.5])
    keep = set(pareto_frontier(x, y).tolist())
    assert keep == {0, 1}
