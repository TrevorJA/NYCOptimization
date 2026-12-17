"""
tests/test_terminology.py - Guards against retired methods and terminology lingering.

Two checks: (1) RETIRED_TERMS must not appear as live claims in the method
surface (a line may name one only with a negation marker within
_NEGATION_WINDOW lines); (2) METRIC_CONTRACT declares every scorecard column's
prefix semantics and higher-is-better orientation. Add a retired term here in
the same commit that retires it.
"""

import re
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import src.robustness as rob


# ---------------------------------------------------------------------------
# 1. Retired terminology
# ---------------------------------------------------------------------------

#: Term -> what replaced it (shown in the failure message so the fix is obvious).
RETIRED_TERMS: dict[str, str] = {
    "master ensemble": "candidate pool (search side) or test ensemble (re-eval)",
    "simulated annealing": "deterministic LHS + nearest-neighbour snap "
                           "(the annealer was never implemented)",
    "support_points": "deleted from the campaign",
    "fixed_probabilistic_short": "monte_carlo",
    "fixed_probabilistic_long": "deleted from the campaign",
    # The i.i.d. control is the Monte Carlo Sampling design: N realizations
    # drawn independently from the stationary generator and held fixed across
    # the search (the sample average approximation). "Monte Carlo" names this
    # design only; the hazard-filling candidate pool is "drawn i.i.d.", and
    # E_test estimator noise is "sampling noise".
    "fixed_probabilistic": "monte_carlo (the Monte Carlo Sampling design, MC)",
    "resampled_probabilistic": "monte_carlo_resampled",
    "probabilistic sampling": "Monte Carlo sampling (the Monte Carlo Sampling "
                              "design, MC)",
    "fixedprob": "monte_carlo (workflow/envs/ffmp_async_obj8_monte_carlo_*.env)",
    "regret_from_best": "deleted -- set-relative and design-coupled",
    # The name stays retired although incumbent-relative regret is computed:
    # Herman et al. (2015)'s R1 is regret from a baseline STATE OF THE WORLD,
    # while the live metric is regret from the incumbent POLICY per SOW.
    "regret_from_baseline": "incumbent_advantage + regret_magnitudes / "
                            "regret_frequencies (regret from the incumbent POLICY, "
                            "per SOW) -- the old name conflated that with Herman's "
                            "R1, regret from a baseline STATE OF THE WORLD",
    "overfitting gap": "deleted -- undefined in Brodeur (2020) and invalid "
                       "under a measure change",
    "ensemble objective-sensitivity experiment":
        "framing-convention diagnostics (framing_convention_diagnostics.md; "
        "cube reductions of the epsilon-calibration policy populations + the "
        "satisfaction-factor sweep)",
    "ensemble_objective_sensitivity":
        "framing_convention_analysis.py / satisfaction_factor_{run,figures}.py "
        "over the epsilon-calibration cubes (the retired experiment's scripts, "
        "launchers, and ENS_* config are deleted)",
    "nested axis sets":
        "the two diagnostic axis sets: campaign (config.HAZARD_SELECTION_AXES) "
        "vs the full retained set (the m4/m6 nestings are deleted)",
    "nyc_drought_factor":
        "nyc_allocation_reduction_* (stage-wise ADDITIONAL reduction DVs, "
        "decoded to delivery factors by cumulative subtraction from 1.0). "
        "Pywr-DRB's model-side drought_factor_delivery_* / "
        "{level}_factor_delivery_* parameter names are unaffected.",
    "nj_drought_factor":
        "nj_allocation_reduction_* (see nyc_drought_factor)",
    # Conservation releases are fixed at the FFMP baseline, and the flow-target
    # variables are stage-wise reductions in the form of the diversion
    # reductions (decision_variables.md).
    "mrf_profile_scale":
        "nothing: conservation releases are held at the FFMP baseline "
        "schedules (Table 4a base rates x default daily profiles)",
    "mrf_target_scale":
        "{montague,trenton}_flow_target_reduction_* (stage-wise ADDITIONAL "
        "reduction DVs, decoded to monthly flow-target factors by cumulative "
        "subtraction from 1.0)",
    "delivery_monotonicity":
        "deleted -- monotonicity is structural under the non-negative "
        "allocation-reduction DVs; flood_zone_ordering is the only DV-space "
        "Borg constraint",
    # Whole-trace / realization-unit robustness machinery, replaced by the
    # per-SOW annual-unit objective substrate.
    "improvement_vs_baseline":
        "the incumbent-advantage regret family (regret_mean__/gain_mean__ are "
        "its one-sided halves, natural units, SOW unit)",
    "vs_baseline":
        "the incumbent-advantage regret family (regret_mean__/gain_mean__ are "
        "its one-sided halves, natural units, SOW unit)",
    "within_sow_agg":
        "retired: pooling each SOW's unit-years through the §2 unit operator "
        "IS the within-state collapse",
    "collapse_within_sow":
        "retired: pooling each SOW's unit-years through the §2 unit operator "
        "IS the within-state collapse",
    "satisficing_from_raw":
        "persist-time per-SOW pooling (reeval_core.sow_objective_matrix)",
    "SatisficingAgg":
        "AnnualUnitObjective.sat_threshold/sat_kind + robustness._satisfy",
    # Criterion sets are explicit subsets (1-3 thresholded objectives, others
    # unconstrained); the all-axes conjunction is the reference_all8 set only.
    "deviations from the adopted vector":
        "CriterionSet.criteria (an explicit member-axis subset; non-member "
        "axes non-binding at +/-inf), src/satisficing_criteria.py",
    "all eight focal criteria":
        "all criteria in the focal set (subset criterion sets threshold 1-3 "
        "axes; the all-axes conjunction is the reference_all8 set only)",
    "all eight criteria jointly":
        "all criteria in the set jointly (see reference_all8 for the "
        "all-axes reference conjunction)",
    # Hazard-metric names follow the drought literature: magnitude = cumulative
    # deficit (McKee et al. 1993), severity = the minimum index value (McKee's
    # peak intensity); the flood axis is peak discharge. The termination rate is
    # adapted from Parry et al. (2016); the development rate applies the same
    # construction to the onset side (minimum over elapsed phase months).
    "drought_onset_rate": "drought_development_rate (severity / development-phase months)",
    "drought_recovery_rate": "drought_termination_rate (severity / termination-phase months)",
    "onset rate": "development rate (the onset-side counterpart of the termination rate)",
    "recovery rate": "termination rate (adapted from Parry et al., 2016)",
    "drought_peak_depth": "drought_severity (peak SSI-based deficit)",
    "peak depth": "drought severity (peak SSI-based deficit)",
    "drought_deficit_volume": "drought_magnitude (cumulative SSI deficit)",
    "deficit volume": "drought magnitude (cumulative SSI deficit)",
    "flood_peak_magnitude": "flood_peak_discharge (window max daily flow / "
                            "reference mean)",
    "peak magnitude": "peak discharge (window max daily flow / reference mean)",
    # The annual unit is the FFMP operating year (Jun-May) on December-start
    # realizations, so hazard metrics and objectives score the identical
    # [Jun 1 year 1, May 31 year L] window.
    "water_year_unit_slices":
        "ffmp_year_unit_slices (complete Jun 1 - May 31 FFMP operating years)",
    "water-year unit":
        "FFMP-year unit (Jun 1 - May 31, the FFMP operating year; "
        "objectives_ensemble.ffmp_year_unit_slices)",
    # The hazard-filling selection's tail share (min per-axis share above the
    # pool P90, seed-mean convention) is reported against the 0.10 i.i.d.
    # share as a property of the selector; no pass/fail threshold exists.
    "adequacy gate":
        "the reported min per-axis tail share (no threshold; "
        "hazard_selector_diagnostics.md §4 block D)",
    "adequacy criterion":
        "the reported min per-axis tail share (no threshold)",
    "adequacy threshold":
        "the reported min per-axis tail share (no threshold)",
    "TAIL_CRITERION":
        "deleted (ESD_TAIL_QUANTILES keeps the quantiles; TAIL_NULL_SHARE is "
        "the 0.10 i.i.d. reference; no threshold constant exists)",
    # Campaign design (campaign_design.md): N = 300, one search draw per
    # design, the seed as the unit of analysis, seed-indexed NFE, 12-node
    # geometry, the measured cost basis, and no resume.
    "K = 3":
        "K = 1 search draw per design (d0); draw d1 is staged only for "
        "the SI draw-sensitivity re-evaluation (campaign_design.md §1)",
    "K=3":
        "K = 1 search draw per design (campaign_design.md §1)",
    "33,400":
        "the measured basis: 21,850 SU per N = 100 / 500k search, ~68k at "
        "N = 300 (campaign_design.md §6); 33,400 was the refuted model basis",
    "32.6 h":
        "the measured 21.3 h per N = 100 / 500k search on 8 x 128 "
        "(campaign_design.md §6)",
    "1,021 ranks":
        "1,533 ranks (4 x 382 + 5) on 12 nodes (moea_config.production)",
    "750,000-SU allocation":
        "the ~600k SU remaining balance the campaign is budgeted against "
        "(campaign_design.md §6)",
    "resumes from the last snapshot":
        "nothing: there is no resume; every search is sized to finish in one "
        "job and seed 1's equal-NFE result is its runtime snapshot "
        "(campaign_design.md §3)",
    "restart from runtime snapshots":
        "nothing: there is no resume (campaign_design.md §3)",
    "restart from the periodic runtime snapshots":
        "nothing: there is no resume (campaign_design.md §3)",
    "one search evaluation":
        "the per-SOW precision argument in its own terms (src/etest.py "
        "SIZING; campaign_design.md §5)",
    "entire search evaluation":
        "the per-SOW precision argument in its own terms (src/etest.py SIZING)",
    # NYC demand is the time-dynamic extrapolated diversion series everywhere
    # (config.nyc_demand_source); a constant 800 MGD NYC demand is never used
    # and the env knob that could select one is gone (2026-11-03).
    "NYCOPT_NYC_NJ_DEMAND_SOURCE":
        "nothing: config.nyc_demand_source(is_ensemble) + config.NJ_DEMAND_SOURCE "
        "are fixed; there is no demand env knob",
    "constant Decree demands":
        "the time-dynamic extrapolated NYC demand (per realization, 800 MGD "
        "monthly-mean cap); only NJ is a constant Decree quantity",
    "held constant at the Decree maxima":
        "the time-dynamic extrapolated NYC demand; only NJ is a constant Decree "
        "quantity",
    # E_test carries the NYC entitlement-utilization factor u as its fourth
    # deeply uncertain axis (src/demand_utilization.py); the statements that
    # the re-evaluation ensemble carries no demand factor are retired.
    "samples no demand factor":
        "the NYC entitlement-utilization axis u in [0.45, 1.0], the fourth deeply "
        "uncertain factor of E_test (src/demand_utilization.py; "
        "forcing_parameterization.md 'Demand-utilization axis')",
    "no demand-growth axis":
        "the NYC entitlement-utilization axis u in [0.45, 1.0], the fourth deeply "
        "uncertain factor of E_test (src/demand_utilization.py; "
        "forcing_parameterization.md 'Demand-utilization axis')",
}

#: A line may name a retired term if it is explicitly disclaiming it.
_NEGATION = re.compile(
    r"\b(no|not|never|non-|deleted|retired|removed|abandoned|excluded|absent|"
    r"without|superseded|instead of|rather than|used to|no longer|gone|banned|"
    r"deliberately|previously)\b",
    re.IGNORECASE,
)

#: Lines to look at around a hit when deciding whether it is disclaimed. A
#: disclaimer routinely wraps: "Deliberately absent: ... and the search-vs-test\n
#: overfitting gap (undefined in Brodeur 2020...)". Scoping the negation check to
#: the hit's own line would flag that as a live claim.
_NEGATION_WINDOW = 2

#: The method surface a reader would trust. Scratch/temporary code is exempt.
_SCAN_GLOBS = (
    "src/**/*.py",
    "config.py",
    "scripts/main/*.py",
    "workflow/**/*.sh",
    "workflow/envs/*.env",
    "docs/notes/methods/**/*.md",
    "docs/notes/code_glossary.md",
    "docs/research_project_summary.md",
)

#: This file necessarily names every retired term.
_EXEMPT = {Path(__file__).name}


def _scan_files() -> list[Path]:
    seen: list[Path] = []
    for pattern in _SCAN_GLOBS:
        for p in PROJECT_DIR.glob(pattern):
            if p.is_file() and p.name not in _EXEMPT:
                seen.append(p)
    return seen


@pytest.mark.parametrize("term,replacement", sorted(RETIRED_TERMS.items()))
def test_retired_term_is_not_a_live_claim(term, replacement):
    """A retired term may only appear inside an explicit disclaimer."""
    offenders: list[str] = []
    for path in _scan_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if term.lower() not in line.lower():
                continue
            lo = max(0, i - _NEGATION_WINDOW)
            hi = min(len(lines), i + _NEGATION_WINDOW + 1)
            if _NEGATION.search("\n".join(lines[lo:hi])):
                continue  # disclaimed ("we do NOT do this"), possibly across lines
            rel = path.relative_to(PROJECT_DIR)
            offenders.append(f"  {rel}:{i + 1}: {line.strip()[:110]}")

    assert not offenders, (
        f"\n'{term}' is retired -- use: {replacement}.\n"
        f"It may only appear in an explicit 'we do NOT do this' disclaimer.\n"
        + "\n".join(offenders)
    )


# ---------------------------------------------------------------------------
# 2. Metric name / semantics invariants
# ---------------------------------------------------------------------------

#: column prefix -> (what the cells contain, higher_is_better)
#: Every metric column must be reachable from this table, so a new metric cannot
#: be added without declaring what it means.
METRIC_CONTRACT = {
    # ONE metric currency: every column is a transformation of the per-SOW
    # annual-unit objective values, and the SOW is the only scoring unit.
    "sat_multivariate_sow": ("fraction of SOWs whose per-SOW annual-unit objective "
                             "vector meets ALL criteria jointly [PRIMARY]", True),
    "sat_uni_sow__": ("fraction of SOWs whose per-SOW annual-unit objective meets "
                      "one criterion", True),
    "laplace__": ("mean SOW performance, natural units, own direction", None),
    "maximin__": ("worst SOW performance, natural units, own direction", None),
    # Incumbent-relative regret. The magnitude columns are in each objective's OWN
    # natural units and are never compared across objectives; the frequency columns
    # are unit-free and are what the cross-objective comparison actually uses.
    "regret_mean__": ("mean shortfall vs the incumbent over SOWs, natural units",
                      False),
    "regret_q90__": ("90th-percentile shortfall vs the incumbent over SOWs, "
                     "natural units", False),
    "regret_cond__": ("mean shortfall GIVEN a shortfall, natural units; NaN when "
                      "the policy is never worse than the incumbent", False),
    "gain_mean__": ("mean improvement over the incumbent, natural units; the "
                    "degeneracy companion to regret", True),
    "harm_freq__": ("fraction of SOWs in which this objective is worse than the "
                    "incumbent", False),
    "party_harm_freq__": ("fraction of SOWs in which ANY objective of this Decree "
                          "party is worse than the incumbent (a disjunction, never "
                          "a sum)", False),
    "no_harm_freq": ("fraction of SOWs in which NO objective is degraded (beyond "
                     "tolerance, for the _tau column)", True),
    "n_degraded_mean": ("mean number of objectives simultaneously worse than the "
                        "incumbent", False),
}


def _fixture_cube(tmp_path, worse_than_baseline: bool = False):
    """A tiny two-objective per-SOW cube plus a status-quo baseline."""
    import json

    import pandas as pd

    meta = {
        "is_ensemble": True,
        "obj_names": ["A", "B"],
        "thresholds": {"A": 0.9, "B": 10.0},
        "kinds": {"A": "ge", "B": "le"},
        "directions": {"A": "maximize", "B": "minimize"},
        "sow_labels": [0, 1],
        "realizations_per_sow": 2,
        "substrate": "sow_annual_unit",
    }

    def write(d, records):
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records, columns=["solution_id", "sow_id",
                                       "objective", "value"]).to_csv(
            d / "reeval_raw.csv.gz", index=False, compression="gzip")
        (d / "reeval_raw_meta.json").write_text(json.dumps(meta))

    write(tmp_path, [
        (0, 0, "A", 0.95), (0, 0, "B", 5.0),
        (0, 1, "A", 0.85), (0, 1, "B", 8.0),
        (1, 0, "A", 0.92), (1, 0, "B", 12.0),
        (1, 1, "A", 0.99), (1, 1, "B", 9.0),
    ])
    # A status quo that is either dominated (default) or dominant.
    b = (1.00, 1.0) if worse_than_baseline else (0.80, 15.0)
    write(tmp_path / "baseline", [
        (0, 0, "A", b[0]), (0, 0, "B", b[1]),
        (0, 1, "A", b[0]), (0, 1, "B", b[1]),
    ])
    return rob.load_raw(tmp_path), rob.load_raw(tmp_path / "baseline")


def test_every_scorecard_column_declares_its_meaning(tmp_path):
    """No metric column may exist without an entry in METRIC_CONTRACT."""
    raw, baseline = _fixture_cube(tmp_path)
    scorecard, _ = rob.score_robustness(raw, baseline, metrics=rob._DEFAULT_METRICS)
    for col in scorecard.columns:
        assert any(col.startswith(p) for p in METRIC_CONTRACT), (
            f"scorecard column '{col}' has no METRIC_CONTRACT entry -- declare "
            f"what its cells contain and whether higher is better."
        )


def test_higher_better_flags_match_the_contract(tmp_path):
    """A wrong orientation flag silently inverts an objective in every ranking."""
    raw, baseline = _fixture_cube(tmp_path)
    _, higher_better = rob.score_robustness(
        raw, baseline, metrics=rob._DEFAULT_METRICS)
    for col, flag in higher_better.items():
        for prefix, (_meaning, expected) in METRIC_CONTRACT.items():
            if col.startswith(prefix) and expected is not None:
                assert flag is expected, (
                    f"'{col}' is declared higher_better={flag}, contract says "
                    f"{expected}."
                )


def test_gain_and_regret_are_the_one_sided_halves_of_the_advantage(tmp_path):
    """gain_mean__ / regret_mean__ split the SIGNED incumbent advantage in two.

    The retired baseline-improvement metric shipped with the exact bug this
    guards: a name promising 'improvement' over a number that clipped it away.
    Its signed information now lives in the two one-sided halves, so the names
    must track the sign: a policy that DOMINATES the status quo carries all of
    its signal in gain (regret exactly 0), and a policy the status quo
    dominates carries all of it in regret (gain exactly 0). Anything else means
    a column is reporting the opposite of what its name says.
    """
    raw_good, base_good = _fixture_cube(tmp_path / "good")
    dom = rob.regret_magnitudes(raw_good, base_good)
    gain_cols = [c for c in dom.columns if c.startswith("gain_mean__")]
    regret_cols = [c for c in dom.columns if c.startswith("regret_mean__")]
    assert gain_cols and regret_cols
    assert (dom[gain_cols].to_numpy() > 0).all(), (
        "policies that beat the status quo must carry POSITIVE gain"
    )
    assert (dom[regret_cols].to_numpy() == 0).all(), (
        "a dominating policy has NO shortfall; regret must be exactly 0"
    )

    raw_bad, base_bad = _fixture_cube(tmp_path / "bad", worse_than_baseline=True)
    sub = rob.regret_magnitudes(raw_bad, base_bad)
    assert (sub[regret_cols].to_numpy() > 0).all(), (
        "policies the status quo dominates must carry POSITIVE regret, not be "
        "clipped to 0 -- clipping destroys the discrimination the family exists for"
    )
    assert (sub[gain_cols].to_numpy() == 0).all(), (
        "a dominated policy has NO improvement; gain must be exactly 0"
    )
