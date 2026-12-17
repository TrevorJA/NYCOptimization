"""
scenario_design.py - Figure sequence of the scenario-design paper.

Hazard filling against Monte Carlo sampling and the historical record
(``papers/scenario_design/``). Tuple order is render order. Every cross-design
robustness panel shows E_test re-evaluated quantities only; search-time
objectives are shown per design and never compared across designs. Main-text
numbers pick up after the methods figures (1 basin map, 2 experimental design,
3 forcing space) and are provisional until the sequence is settled
(``papers/scenario_design/figure_plan.md``).
"""

from __future__ import annotations

from src.figures.registry import FigureSpec, lazy

FIGURES: tuple[FigureSpec, ...] = (
    # ------------------------------------------------------------------- main
    FigureSpec(
        name="network_schematic",
        builder=lazy("src.plotting.network_schematic",
                     "build_network_schematic"),
        tier="main", number=1, section="2",
        kind="network_schematic", needs=frozenset({"rasterizer"}),
        caption="Schematic of the Pywr-DRB components the re-optimization "
                "acts on: NYC reservoirs, diversions, flow-target and "
                "flood gauges (SVG + PNG).",
    ),
    FigureSpec(
        name="forcing_space",
        builder=lazy("src.plotting.forcing_figure", "build_forcing_space"),
        tier="main", number=3, section="2",
        kind="forcing_space", needs=frozenset({"ensemble", "fdc_cache"}),
        caption="Construction of the deeply uncertain forcing space "
                "(harmonic model, CMIP6 fits, sampled box, flow duration "
                "curves).",
    ),
    FigureSpec(
        name="ensemble_composition",
        builder=lazy("src.plotting.ensemble_composition",
                     "fig_ensemble_composition"),
        tier="main", number=4, section="4.1",
        kind="ensemble_composition", needs=frozenset({"hazard_images"}),
        caption="Realized hazard-space composition of the MC and HF search "
                "ensembles vs the candidate pool and the historical record.",
    ),
    FigureSpec(
        name="pareto_set_parallel_axes",
        builder=lazy("src.plotting.pareto_parallel",
                     "fig_pareto_parallel_axes", adapt=True),
        tier="main", number=5, section="4.2",
        kind="parallel_coords", needs=frozenset({"cube"}),
        caption="Each design's Pareto-approximate set on parallel axes, "
                "colored by one search objective (objective results only; "
                "no robustness).",
    ),
    FigureSpec(
        name="criteria_robustness",
        builder=lazy("src.plotting.criteria_robustness",
                     "fig_criteria_robustness"),
        tier="main", number=6, section="4.3",
        kind="criteria", needs=frozenset({"criteria_scorecard"}),
        caption="Robustness rankings: each design's policies sorted by "
                "E_test satisficing robustness under each criterion set.",
    ),
    FigureSpec(
        name="regret_vs_incumbent",
        builder=lazy("src.plotting.regret_headline",
                     "fig_regret_vs_incumbent"),
        tier="main", number=7, section="4.4",
        kind="robustness", needs=frozenset({"criteria_scorecard",
                                            "figure_tables"}),
        caption="All-Parties robustness vs regret frequency against the "
                "FFMP incumbent (RQ1 headline); per-design non-dominated "
                "frontier and the incumbent's own robustness as reference.",
    ),
    FigureSpec(
        name="robustness_regret_surfaces",
        builder=lazy("src.plotting.factor_map_surfaces",
                     "fig_robustness_regret_surfaces"),
        tier="main", number=8, section="4.3",
        kind="factor_maps", needs=frozenset({"factor_mapping"}),
        caption="Boosted-tree surfaces over the DU forcing space for each "
                "design's max-robustness/min-regret policy: All-Parties "
                "success/failure probability (top, + incumbent) and "
                "high/low regret vs the incumbent (bottom).",
    ),
    # Three candidates for main-text slot 9 (distinct stems); see papers/scenario_design/TODO.md.
    FigureSpec(
        name="regret_surfaces",
        builder=lazy("src.plotting.factor_map_surfaces",
                     "fig_regret_surfaces"),
        tier="main", number=9, section="4.4",
        kind="regret_map", needs=frozenset({"factor_mapping"}),
        caption="Regret over the DU space for the SAME compromise policies "
                "as fig 8 (candidate A).",
        per_focal=True,
    ),
    FigureSpec(
        name="regret_surfaces_worst",
        builder=lazy("src.plotting.factor_map_surfaces",
                     "fig_regret_surfaces_worst"),
        tier="main", number=9, section="4.4",
        kind="regret_map", needs=frozenset({"factor_mapping"}),
        caption="Regret over the DU space for each design's MOST-regretting "
                "Pareto policy (candidate B).",
        per_focal=True,
    ),
    FigureSpec(
        name="regret_exposure",
        builder=lazy("src.plotting.factor_map_surfaces",
                     "fig_regret_exposure"),
        tier="main", number=9, section="4.4",
        kind="regret_map", needs=frozenset({"factor_mapping"}),
        caption="Per-SOW share of each design's WHOLE front that stays "
                "low-regret (candidate C; no policy selected).",
        per_focal=True,
    ),
    # --------------------------------------------------------------------- si
    FigureSpec(
        name="satisficing_decomposition",
        builder=lazy("src.plotting.satisficing_diagnostics",
                     "fig_satisficing_decomposition", adapt=True),
        tier="si", number=1, section="4.3", kind="satisficing",
        needs=frozenset({"cube", "scorecard"}),
        caption="Univariate satisficing decomposition per objective axis.",
    ),
    FigureSpec(
        name="conjunction_collapse",
        builder=lazy("src.plotting.satisficing_diagnostics",
                     "fig_conjunction_collapse", adapt=True),
        tier="si", number=2, section="4.3", kind="satisficing",
        needs=frozenset({"cube", "scorecard"}),
        caption="Joint satisficing collapse as axes are conjoined.",
    ),
    FigureSpec(
        name="threshold_response",
        builder=lazy("src.plotting.satisficing_diagnostics",
                     "fig_threshold_response", adapt=True),
        tier="si", number=3, section="4.3", kind="satisficing",
        needs=frozenset({"cube", "scorecard"}),
        caption="Satisficing response to threshold placement per axis.",
    ),
    FigureSpec(
        name="attainability_blockers",
        builder=lazy("src.plotting.satisficing_diagnostics",
                     "fig_attainability_blockers", adapt=True),
        tier="si", number=4, section="4.3", kind="satisficing",
        needs=frozenset({"cube", "scorecard"}),
        caption="Which axes block attainability across E_test SOWs.",
    ),
    FigureSpec(
        name="pairwise_cosatisficing",
        builder=lazy("src.plotting.satisficing_diagnostics",
                     "fig_pairwise_cosatisficing", adapt=True),
        tier="si", number=5, section="4.3", kind="satisficing",
        needs=frozenset({"cube", "scorecard"}),
        caption="Pairwise co-satisficing structure between axes.",
    ),
    FigureSpec(
        name="criterion_robustness_matrix",
        builder=lazy("src.plotting.criteria_comparison",
                     "fig_criterion_robustness_matrix", adapt=True),
        tier="si", number=6, section="4.3", kind="criteria",
        needs=frozenset({"cube", "scorecard"}),
        caption="Best/median robustness per criterion set and design.",
    ),
    FigureSpec(
        name="criterion_collapse",
        builder=lazy("src.plotting.criteria_comparison",
                     "fig_criterion_collapse", adapt=True),
        tier="si", number=7, section="4.3", kind="criteria",
        needs=frozenset({"cube", "scorecard"}),
        caption="Collapse curves under each criterion set.",
    ),
    FigureSpec(
        name="drought_flood_split",
        builder=lazy("src.plotting.criteria_comparison",
                     "fig_drought_flood_split", adapt=True),
        tier="si", number=8, section="4.3", kind="criteria",
        needs=frozenset({"cube", "scorecard"}),
        caption="Dry-axes vs flood-axis satisficing pincer.",
    ),
    FigureSpec(
        name="robustness_cdf",
        builder=lazy("src.plotting.robustness_comparison",
                     "fig_robustness_cdf_focal", adapt=True),
        tier="si", number=9, section="4.3", kind="robustness_cdf",
        needs=frozenset({"cube", "scorecard"}),
        caption="Exceedance curves of joint focal-set robustness per design.",
        per_focal=True,
    ),
    FigureSpec(
        name="factor_maps_theta",
        builder=lazy("src.plotting.factor_maps",
                     "fig_factor_maps_theta_focal", adapt=True),
        tier="si", number=10, section="4.3", kind="factor_maps",
        needs=frozenset({"cube", "scorecard", "ensemble"}),
        caption="Raw pass/fail labels over the theta forcing space "
                "(the unfitted companion of the surface maps).",
        per_focal=True,
    ),
    FigureSpec(
        name="search_convergence",
        builder=lazy("src.plotting.search_outcomes", "fig_search_outcomes"),
        tier="si", number=11, section="4.2",
        kind="search_outcomes", needs=frozenset(),
        caption="Per-design MOEA runtime convergence (per-design scales; "
                "search-time values are never compared across designs).",
    ),
    # The NYC entitlement-utilization axis of E_test (src.demand_utilization).
    FigureSpec(
        name="demand_utilization_calibration",
        builder=lazy("src.plotting.demand_utilization",
                     "fig_demand_utilization_calibration"),
        tier="si", number=12, section="3.4.1", kind="demand_utilization",
        needs=frozenset({"demand_calibration"}),
        caption="Calibration u(k) of the NYC demand scale on the reference "
                "record and the monthly demand climatology implied at four "
                "utilization levels.",
    ),
    FigureSpec(
        name="demand_utilization_sampling",
        builder=lazy("src.plotting.demand_utilization",
                     "fig_demand_utilization_sampling"),
        tier="si", number=13, section="3.4.1", kind="demand_utilization",
        needs=frozenset({"ensemble", "demand_utilization"}),
        caption="The sampled (e^m, u) and (r1, u) planes of E_test with the "
                "sampling box.",
    ),
    FigureSpec(
        name="demand_utilization_realized",
        builder=lazy("src.plotting.demand_utilization",
                     "fig_demand_utilization_realized"),
        tier="si", number=14, section="3.4.1", kind="demand_utilization",
        needs=frozenset({"demand_realized"}),
        caption="Nominal versus realized NYC entitlement utilization per "
                "E_test SOW (realized: the staged demand series over "
                "complete FFMP years).",
    ),
    FigureSpec(
        name="regret_vs_utilization",
        builder=lazy("src.plotting.demand_utilization",
                     "fig_regret_vs_utilization"),
        tier="si", number=15, section="4.4", kind="demand_utilization",
        needs=frozenset({"regret_by_utilization"}),
        caption="Per-objective regret and gain against the FFMP incumbent "
                "across NYC entitlement-utilization bins (how much of any "
                "re-optimization gain is contingent on demand).",
    ),
    # Single-policy profile (src.plotting.policy_profile): the policy named
    # by NYCOPT_PROFILE_POLICY (default: the FFMP incumbent cube) on E_test.
    # Unnumbered SI figures until adopted; stems carry the policy key.
    FigureSpec(
        name="policy_profile_distributions",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_distributions"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: per-objective CDFs of the per-SOW values with "
                "the adopted threshold.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_satisficing",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_satisficing"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: SOW satisficing fraction per adopted axis and "
                "per criterion set.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_failure_map_volume_utilization",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_failure_map_volume_utilization"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: per-objective pass/fail of every SOW on the "
                "(volume multiplier, utilization) plane; focal joint "
                "criterion last.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_failure_map_volume_seasonality",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_failure_map_volume_seasonality"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: per-objective pass/fail of every SOW on the "
                "(volume multiplier, seasonal amplitude) plane.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_joint_failure_map",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_joint_failure_map"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: logistic-regression factor map of the focal "
                "joint criterion on the (annual mean flow scaling, NYC "
                "allocation usage) and (annual mean flow scaling, seasonal "
                "amplitude) planes, with the member conditions written out.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_joint_failure_map_gbt",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_joint_failure_map_gbt"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: the joint-criterion factor map with a "
                "gradient-boosted classifier in place of the logistic "
                "regression.",
        per_policy=True,
    ),
    FigureSpec(
        name="policy_profile_value_map_volume_utilization",
        builder=lazy("src.plotting.policy_profile",
                     "fig_policy_profile_value_map_volume_utilization"),
        tier="si", number=None, section="4.3", kind="policy_profile",
        needs=frozenset({"profile_cube", "ensemble"}),
        caption="One policy: per-SOW objective values on the (volume "
                "multiplier, utilization) plane; failed-axis count last.",
        per_policy=True,
    ),
)
