"""
ffmp.py - Parameterized FFMP (2017 Flexible Flow Management Program) formulations.

Defines decision variables, bounds, and baselines for the two formulations that
re-optimize the FFMP's rule parameters. They differ only in how the NYC
diversion and the Montague flow target are curtailed across the drought stages:

- ``ffmp_async``: each is curtailed by any amount at any stage, or not at all,
  independently of the other.
- ``ffmp_sync``: both are curtailed at every stage, Montague in the FFMP's
  proportion to NYC.

The current FFMP policy is feasible in both, and every ``ffmp_sync`` policy is
also an ``ffmp_async`` policy. N-zone variable-resolution variants
(``ffmp_N``) are supported beside them.

Salt-front-dependent flow-target adjustment DVs (FFMP-family only) are
merged in conditionally based on `config.SALT_FRONT_PARAM_MODE`. See
`salt_front_dvs.py`.
"""

import numpy as np
from collections import OrderedDict

from .salt_front_dvs import salt_front_dv_specs


###############################################################################
# N-zone interpolation helper
###############################################################################

def _interpolate_factors(default_values, n_target):
    """Linearly interpolate a list of values to n_target points.

    Used to scale default 7-level FFMP drought factor arrays to an arbitrary
    number of drought levels in generate_ffmp_formulation(n_zones).

    Args:
        default_values: List/array of source values.
        n_target: Number of output points.

    Returns:
        List of length n_target.
    """
    x_default = np.linspace(0, 1, len(default_values))
    x_target = np.linspace(0, 1, n_target)
    return list(np.interp(x_target, x_default, default_values))


###############################################################################
# Stage-wise reduction DV specs (diversions and flow targets)
###############################################################################

def _stagewise_reduction_specs(levels, factors, max_total, decimals=None):
    """Build stage-wise reduction DV specs for a run of reduced stages.

    Each DV is the additional fractional reduction applied on entry to its
    stage, so its baseline is the drop of the default factor from the stage
    before (1.0 ahead of the first). Lower bounds are 0.0; upper bounds are
    the baseline increment plus a uniform share of the residual headroom, so
    the summed uppers equal ``max_total``.

    Args:
        levels: Names of the reduced stages, mildest first.
        factors: Default effective factor at each stage.
        max_total: Worst-case cumulative reduction over the stages.
        decimals: Round baselines and uppers to this many places, or None to
            keep full precision (needed where the decoded baseline must
            reproduce a default table exactly).

    Returns:
        OrderedDict of stage name -> DV spec.
    """
    baselines = []
    prev = 1.0
    for factor in factors:
        baselines.append(prev - factor)
        prev = factor
    headroom = (max_total - sum(baselines)) / len(levels)

    def _clean(value):
        return float(value) if decimals is None else round(float(value), decimals)

    return OrderedDict(
        (level, {
            "baseline": _clean(b),
            "bounds": [0.0, _clean(b + headroom)],
            "units": "fraction",
        })
        for level, b in zip(levels, baselines)
    )


###############################################################################
# Downstream flow-target stage-wise reduction DVs
###############################################################################

#: Default FFMP monthly flow-target factor tables (jan..dec) for the seven
#: standard drought levels. Levels 1a-2 are 1.0 (the Decree target applies
#: unmodified) and are never exposed as DVs. Values equal
#: ffmp_reservoir_operation_monthly_profiles.csv digit for digit, so the
#: baselines derived here decode back to the model's own table
#: (tests/test_flow_target_reductions.py).
_DEFAULT_FLOW_TARGET_FACTORS = {
    "montague": np.array([
        [1.0] * 12,                                # level1a
        [1.0] * 12,                                # level1b
        [1.0] * 12,                                # level1c
        [1.0] * 12,                                # level2
        [0.942857143] * 12,                        # level3
        [0.885714286] * 12,                        # level4
        ([0.771428571] * 4 + [0.914285714] * 4     # level5
         + [0.857142857] * 3 + [0.771428571]),
    ]),
    "trenton": np.array([
        [1.0] * 12,
        [1.0] * 12,
        [1.0] * 12,
        [1.0] * 12,
        [0.9] * 12,
        [0.9] * 12,
        [0.9] * 12,
    ]),
}

#: Per-stage upper bounds of the Trenton reductions (L3 / L4 / L5) in
#: ``ffmp_async`` and ``ffmp_sync``: the FFMP baseline increment plus headroom in
#: clean steps, summing to the gauge's maximum total reduction.
_TRENTON_REDUCTION_UPPER = [0.20, 0.10, 0.10]


def _flow_target_reduction_specs(loc, level_names, factor_matrix, uppers=None):
    """Build the stage-wise flow-target reduction DVs of one gauge.

    One DV per drought-affected level (any monthly factor below 1.0), named
    ``{loc}_flow_target_reduction_{level}``. Each is the additional fractional
    reduction of the flow target on entry to that stage, read on the
    month-weighted mean of the level's monthly factor row (every calendar
    month weighted equally). Baselines are the drops of the default row means,
    so the baseline vector reproduces the default table; the decode is
    ``simulation._apply_flow_target_reductions``.

    Args:
        loc: Gauge tag used in DV names ("montague" or "trenton").
        level_names: Drought level names aligned with factor_matrix rows.
        factor_matrix: (n_levels, 12) default monthly factor table.
        uppers: Per-stage upper bounds, or None for the uniform-headroom rule
            of ``_stagewise_reduction_specs``.

    Returns:
        OrderedDict of DV name -> spec, mildest stage first.
    """
    stages = [(level, float(np.mean(row)))
              for level, row in zip(level_names, factor_matrix)
              if np.min(row) < 1.0]
    specs = _stagewise_reduction_specs(
        [level for level, _ in stages], [mean for _, mean in stages],
        FLOW_TARGET_MAX_TOTAL_REDUCTION[loc],
    )
    if uppers is not None:
        for spec, upper in zip(specs.values(), uppers):
            spec["bounds"][1] = upper
    return OrderedDict(
        (f"{loc}_flow_target_reduction_{level.replace('level', 'L')}", spec)
        for level, spec in specs.items()
    )


###############################################################################
# Salt-front DV merge helper
###############################################################################

def _merge_salt_front_dvs(dvs: OrderedDict, n_drought_levels: int = None) -> OrderedDict:
    """Append salt-front DVs to the FFMP DV registry per active config.

    Reads `config.SALT_FRONT_PARAM_MODE` and friends at call time so env
    overrides set in SLURM scripts are honored. Mutates and returns `dvs`.
    No-op when mode == "fixed" (default).

    Args:
        dvs: target DV registry (OrderedDict) to extend in place.
        n_drought_levels: drought-level count of the FFMP variant. When
            provided, the activation-gate DV's allowed levels resolve to the
            top 3 indices of this N-zone config (`[N-2, N-1, N]` for
            n_drought_levels = N+1). When None (stock FFMP), falls back to
            `config.SALT_FRONT_ACTIVATION_LEVEL_OPTIONS` (= `[4, 5, 6]` by
            default — matches the standard 7-level FFMP).
    """
    # Local import to avoid a partial-import cycle (config.py imports from
    # this module at top level).
    from config import (
        SALT_FRONT_PARAM_MODE,
        SALT_FRONT_MULTIPLIER_BOUNDS,
        SALT_FRONT_RM_BAND_BOUNDS,
        SALT_FRONT_ACTIVATION_LEVEL_OPTIONS,
        SALT_FRONT_FIXED_ACTIVATION_LEVEL,
    )
    if n_drought_levels is not None:
        # Top 3 drought-level indices for the active N-zone config. Mirrors
        # the relationship in stock FFMP where [4,5,6] are the top 3 of 7
        # levels (indices 0..6).
        activation_options = list(range(n_drought_levels - 3, n_drought_levels))
        fixed_activation = n_drought_levels - 1
    else:
        activation_options = list(SALT_FRONT_ACTIVATION_LEVEL_OPTIONS)
        fixed_activation = SALT_FRONT_FIXED_ACTIVATION_LEVEL
    extra = salt_front_dv_specs(
        SALT_FRONT_PARAM_MODE,
        multiplier_bounds=SALT_FRONT_MULTIPLIER_BOUNDS,
        rm_band_bounds=SALT_FRONT_RM_BAND_BOUNDS,
        activation_options=activation_options,
        fixed_activation_level=fixed_activation,
    )
    for name, spec in extra.items():
        if name in dvs:
            raise ValueError(
                f"Salt-front DV name '{name}' collides with an existing FFMP DV"
            )
        dvs[name] = spec
    return dvs


###############################################################################
# Rule groups shared by ffmp_async and ffmp_sync
###############################################################################

# --- Flood-zone (L1a/L1b) spill-mitigation release scaling ---
# Season-invariant multipliers on the FFMP Tables 4a-4g flood-zone release
# rows (e.g. L1a Cannonsville = mult x 1500 cfs), applied by
# simulation._apply_flood_release_scaling. Upper bounds are anchored to the
# maximum controlled release observed 2000-2021; the Table 5 combined-discharge
# caps are constants, not decision variables.
FLOOD_RELEASE_ZONES = ["l1a", "l1b"]
_FLOOD_RESERVOIRS = ["cannonsville", "pepacton", "neversink"]
_FLOOD_SCALE_UPPER = {
    ("l1a", "cannonsville"): 1.35,
    ("l1a", "pepacton"): 1.20,
    ("l1a", "neversink"): 1.55,
    ("l1b", "cannonsville"): 2.0,
    ("l1b", "pepacton"): 2.0,
    ("l1b", "neversink"): 2.0,
}
FLOOD_RELEASE_SCALE_SPECS = OrderedDict(
    (
        f"flood_release_scale_{zone}_{res}",
        {
            "baseline": 1.0,
            "bounds": [0.5, _FLOOD_SCALE_UPPER[(zone, res)]],
            "units": "multiplier",
        },
    )
    for zone in FLOOD_RELEASE_ZONES
    for res in _FLOOD_RESERVOIRS
)

# --- Storage-zone boundary shifts (two vertical + one temporal per curve) ---
# Per curve: an additive LOW-plateau shift (zone_vshift_{level}_lower, fraction
# of capacity), an additive HIGH-plateau shift (zone_vshift_{level}_upper) and a
# temporal shift (zone_tshift_{level}, days); applied by
# simulation._apply_zone_shifts. Curves whose refill plateau is at capacity get
# no upper DV. Up-cap on a plateau shift = min(_ZONE_VSHIFT_BOUND, 1 - plateau);
# the lower bound on every vertical shift is -_ZONE_VSHIFT_BOUND.
_ZONE_VSHIFT_BOUND = 0.10
_ZONE_TSHIFT_BOUND = 30.0
#: Curves whose baseline refill plateau is at full capacity: HIGH plateau is
#: fixed at baseline (no zone_vshift_*_upper DV emitted).
_ZONE_UPPER_FIXED = {"level1b", "level1c", "level2"}
#: Per-curve up-cap on the LOW-plateau shift (zone_vshift_*_lower); trimmed only
#: for level1b, whose low plateau (0.975) has 0.025 of headroom to capacity.
_ZONE_VSHIFT_LOWER_CAP = {"level1b": 0.025}


def _zone_shift_specs(levels, lower_cap_by_level, upper_fixed_levels):
    """Build the zone-shift DV specs (vertical + temporal per curve).

    For each curve, adds an additive LOW-plateau shift DV
    (``zone_vshift_{level}_lower``, fraction of capacity), an additive
    HIGH-plateau shift DV (``zone_vshift_{level}_upper``) unless the curve's
    refill plateau is fixed, and a temporal-shift DV (``zone_tshift_{level}``,
    days). Baselines are 0.0 so the curve is unperturbed at the baseline
    vector.

    Args:
        levels: Storage-zone curve names.
        lower_cap_by_level: Per-curve upper-bound override for the LOW-plateau
            shift (defaults to ``_ZONE_VSHIFT_BOUND``).
        upper_fixed_levels: Curves whose refill plateau is fixed at baseline —
            no HIGH-plateau shift DV is emitted for these.

    Returns:
        OrderedDict of DV specs ([lower, upper,] temporal per curve).
    """
    specs = OrderedDict()
    for level in levels:
        specs[f"zone_vshift_{level}_lower"] = {
            "baseline": 0.0,
            "bounds": [-_ZONE_VSHIFT_BOUND,
                       lower_cap_by_level.get(level, _ZONE_VSHIFT_BOUND)],
            "units": "fraction",
        }
        if level not in upper_fixed_levels:
            specs[f"zone_vshift_{level}_upper"] = {
                "baseline": 0.0,
                "bounds": [-_ZONE_VSHIFT_BOUND, _ZONE_VSHIFT_BOUND],
                "units": "fraction",
            }
        specs[f"zone_tshift_{level}"] = {
            "baseline": 0.0,
            "bounds": [-_ZONE_TSHIFT_BOUND, _ZONE_TSHIFT_BOUND],
            "units": "days",
        }
    return specs

#: Worst-case cumulative curtailment (fraction of the Decree allocation)
#: reachable through the diversion-reduction DVs of every formulation.
NYC_MAX_TOTAL_REDUCTION = 0.50
NJ_MAX_TOTAL_REDUCTION = 0.35

#: Worst-case cumulative reduction of each gauge's flow target (fraction of
#: the normal target) reachable through the flow-target reduction DVs, read on
#: the row mean of the deepest stage. ``ffmp_sync`` reaches less at Montague,
#: where the reduction is tied to NYC's.
MONTAGUE_MAX_TOTAL_REDUCTION = 0.45
TRENTON_MAX_TOTAL_REDUCTION = 0.40
FLOW_TARGET_MAX_TOTAL_REDUCTION = {
    "montague": MONTAGUE_MAX_TOTAL_REDUCTION,
    "trenton": TRENTON_MAX_TOTAL_REDUCTION,
}

# NOTE: The conservation releases, the Montague/Trenton baseline flow targets, and
# the NYC diversion cap are NOT decision variables. The conservation releases are
# held at the FFMP baseline: the Table 4a base rates (122.8/64.63/48.47 MGD) times
# the default daily factor profiles. The targets and cap are 1954 Decree
# quantities fixed at config.MONTAGUE_DECREE_TARGET_MGD, TRENTON_DECREE_TARGET_MGD,
# and NYC_DECREE_DIVERSION_CAP_MGD.

_STANDARD_LEVELS = ["level1a", "level1b", "level1c", "level2",
                    "level3", "level4", "level5"]

#: NJ stage-wise allocation reductions: the additional fractional reduction on
#: entry to the stage. Baselines reproduce the FFMP factors (0.90/0.80 at L4/L5);
#: uppers sum to NJ_MAX_TOTAL_REDUCTION.
_NJ_REDUCTION_SPECS = OrderedDict({
    "nj_allocation_reduction_L4": {
        "baseline": 0.10, "bounds": [0.0, 0.20], "units": "fraction"},
    "nj_allocation_reduction_L5": {
        "baseline": 0.10, "bounds": [0.0, 0.15], "units": "fraction"},
})

_ZONE_SHIFT_SPECS = _zone_shift_specs(
    ["level1b", "level1c", "level2", "level3", "level4", "level5"],
    _ZONE_VSHIFT_LOWER_CAP, _ZONE_UPPER_FIXED,
)

_TRENTON_REDUCTION_SPECS = _flow_target_reduction_specs(
    "trenton", _STANDARD_LEVELS, _DEFAULT_FLOW_TARGET_FACTORS["trenton"],
    uppers=_TRENTON_REDUCTION_UPPER,
)


###############################################################################
# NYC and Montague curtailment: synchronous and asynchronous
###############################################################################

#: Drought stages at which diversions and flow targets are curtailed.
CURTAILMENT_STAGES = ("L3", "L4", "L5")

#: Total fractional reduction in force at each stage under the current FFMP. The
#: Montague values are read on the month-weighted mean of the monthly factor row.
FFMP_TOTAL_REDUCTIONS = {
    "nyc": (0.15, 0.30, 0.35),
    "montague": tuple(
        1.0 - float(np.mean(row))
        for row in _DEFAULT_FLOW_TARGET_FACTORS["montague"][4:]),
}

#: Montague reduction per unit of NYC reduction at each stage under the current
#: FFMP; ``ffmp_sync`` holds these ratios.
SYNC_MONTAGUE_RATIOS = tuple(
    m / n for m, n in zip(FFMP_TOTAL_REDUCTIONS["montague"],
                          FFMP_TOTAL_REDUCTIONS["nyc"]))

#: Smallest NYC step ``ffmp_sync`` allows at a stage: the FFMP's own smallest step.
SYNC_MIN_NYC_STEP = 0.05
#: Largest NYC step at L3 / L4 / L5 in ``ffmp_sync``, summing to
#: NYC_MAX_TOTAL_REDUCTION.
_SYNC_NYC_STEP_UPPER = (0.20, 0.20, 0.10)


def async_curtailment_values(party: str, totals) -> dict:
    """``ffmp_async`` variable values giving a party these total reductions.

    Args:
        party: ``"nyc"`` or ``"montague"``.
        totals: Total reduction in force at L3, L4 and L5 (non-decreasing).

    Returns:
        Dict of DV name -> value. A fraction of a zero reduction is set to 0.
    """
    l3, l4, l5 = totals
    return {
        f"{party}_total_reduction": l5,
        f"{party}_reduction_fraction_L4": l4 / l5 if l5 > 0.0 else 0.0,
        f"{party}_reduction_fraction_L3": l3 / l4 if l4 > 0.0 else 0.0,
    }


def _async_curtailment_specs(party: str, max_total: float) -> OrderedDict:
    """``ffmp_async`` DV specs of one party.

    The total reduction is the one in force at L5; each fraction is the share of
    the next stage's reduction already in force. Reductions therefore never fall
    as drought worsens, and the full depth is reachable at any stage.

    Args:
        party: ``"nyc"`` or ``"montague"``.
        max_total: Upper bound of the total reduction.

    Returns:
        OrderedDict of DV name -> spec, baselines at the current FFMP.
    """
    baseline = async_curtailment_values(party, FFMP_TOTAL_REDUCTIONS[party])
    return OrderedDict(
        (name, {
            "baseline": value,
            "bounds": [0.0, max_total if name.endswith("total_reduction") else 1.0],
            "units": "fraction",
        })
        for name, value in baseline.items()
    )


def _async_totals(params: dict) -> dict:
    """Total reductions by party and stage from ``ffmp_async`` parameters."""
    totals = {}
    for party in ("nyc", "montague"):
        l5 = params[f"{party}_total_reduction"]
        l4 = params[f"{party}_reduction_fraction_L4"] * l5
        l3 = params[f"{party}_reduction_fraction_L3"] * l4
        totals[party] = (l3, l4, l5)
    return totals


def _sync_totals(params: dict) -> dict:
    """Total reductions by party and stage from ``ffmp_sync`` parameters."""
    nyc = tuple(np.cumsum(
        [params[f"nyc_allocation_reduction_{stage}"]
         for stage in CURTAILMENT_STAGES]).tolist())
    return {
        "nyc": nyc,
        "montague": tuple(r * n for r, n in zip(SYNC_MONTAGUE_RATIOS, nyc)),
    }


# Formulation specifications. "decision_variables" maps each DV name to
# {"baseline", "bounds", "units"}; "curtailment" decodes the NYC and Montague
# total reductions from a parameter dict.
FFMP_ASYNC = {
    "description": "FFMP rule structure, asynchronous NYC and Montague curtailment",
    "decision_variables": OrderedDict({
        **_async_curtailment_specs("nyc", NYC_MAX_TOTAL_REDUCTION),
        **_NJ_REDUCTION_SPECS,
        **_ZONE_SHIFT_SPECS,
        **FLOOD_RELEASE_SCALE_SPECS,
        **_async_curtailment_specs("montague", MONTAGUE_MAX_TOTAL_REDUCTION),
        **_TRENTON_REDUCTION_SPECS,
    }),
    "curtailment": _async_totals,
}

FFMP_SYNC = {
    "description": "FFMP rule structure, synchronous NYC and Montague curtailment",
    "decision_variables": OrderedDict({
        **{f"nyc_allocation_reduction_{stage}": {
            "baseline": baseline,
            "bounds": [SYNC_MIN_NYC_STEP, upper],
            "units": "fraction",
        } for stage, baseline, upper in zip(
            CURTAILMENT_STAGES, (0.15, 0.15, 0.05), _SYNC_NYC_STEP_UPPER)},
        **_NJ_REDUCTION_SPECS,
        **_ZONE_SHIFT_SPECS,
        **FLOOD_RELEASE_SCALE_SPECS,
        **_TRENTON_REDUCTION_SPECS,
    }),
    "curtailment": _sync_totals,
}

###############################################################################
# Formulation factory
###############################################################################

def generate_ffmp_formulation(n_zones: int) -> dict:
    """Generate an FFMP formulation with N storage zones.

    The variant has:
    - N storage zone boundary curves are optimized (zone_1..zone_N)
    - N+1 drought levels (zone_0=normal, zone_1..zone_N=drought)
    - Allocation-reduction DVs only included for levels where the
      interpolated factor baseline is < the unconstrained threshold
      (< 100 for NYC, < 1.0 for NJ)
    - Flow-target reduction DVs only included for levels whose interpolated
      monthly factor row falls below 1.0 in any month
    - N=6 is equivalent to the standard 7-level FFMP in zone count

    Args:
        n_zones: Number of storage zone boundary curves.

    Returns:
        Dict with "description" and "decision_variables" keys.
    """
    # Default 7-level baselines for interpolation
    default_nyc_factors = [1_000_000, 1_000_000, 1_000_000, 1_000_000,
                           0.85, 0.70, 0.65]
    default_nj_factors = [1.0, 1.0, 1.0, 1.0, 1.0, 0.90, 0.80]

    interp_nyc = _interpolate_factors(default_nyc_factors, n_zones + 1)
    interp_nj = _interpolate_factors(default_nj_factors, n_zones + 1)

    drought_levels = ["zone_0"] + [f"zone_{i+1}" for i in range(n_zones)]
    storage_levels = [f"zone_{i+1}" for i in range(n_zones)]

    dvs = OrderedDict()

    # Conservation releases are fixed at the interpolated FFMP baseline (as in
    # the base formulation); Montague/Trenton baseline targets and the NYC
    # diversion cap are Decree-fixed (not DVs).

    # Zone shifts (N curves): a LOW-plateau shift, a HIGH-plateau shift where
    # the refill plateau is below capacity, and one temporal shift per curve.
    # The top three storage curves (flood-zone boundaries) refill to ~1.0, so
    # their refill plateaus are FIXED at baseline (no HIGH-plateau DV — same
    # rule as the base formulation's level1b/level1c/level2) and the topmost
    # curve's LOW-plateau up-cap is trimmed to 0.025, mirroring level1b's
    # headroom to capacity.
    _lower_cap = {storage_levels[0]: 0.025}
    _upper_fixed = set(storage_levels[:3])
    dvs.update(_zone_shift_specs(storage_levels, _lower_cap, _upper_fixed))

    # NYC / NJ stage-wise allocation reductions on the variant's interpolated
    # baselines (decoded in simulation._apply_nzone_ffmp_params). DVs exist
    # for the constrained levels only; uppers = baseline increment + uniform
    # residual headroom so the worst-case cumulative curtailment matches the
    # party's envelope.
    def _reduction_specs(interp, gate, max_total):
        constrained = [(lvl, min(float(v), 1.0))
                       for lvl, v in zip(drought_levels, interp) if v < gate]
        return _stagewise_reduction_specs(
            [lvl for lvl, _ in constrained],
            [factor for _, factor in constrained],
            max_total, decimals=6,
        )

    for level, spec in _reduction_specs(
            interp_nyc, 100, NYC_MAX_TOTAL_REDUCTION).items():
        dvs[f"nyc_allocation_reduction_{level}"] = spec
    for level, spec in _reduction_specs(
            interp_nj, 1.0, NJ_MAX_TOTAL_REDUCTION).items():
        dvs[f"nj_allocation_reduction_{level}"] = spec

    # Flood-zone spill-mitigation release scaling (same DV names across all
    # N-zone variants; mapped to the two flood levels — indices below
    # flood_conservation_boundary=2 — at apply time).
    dvs.update(FLOOD_RELEASE_SCALE_SPECS)

    # Stage-wise flow-target reductions: interpolate the default 7-level
    # monthly factor tables to N+1 levels (per month, matching pywrdrb's
    # from_n_zones interpolation) and expose one DV per drought-affected
    # zone, with the headroom split uniformly across the gauge's stages.
    x_def = np.linspace(0, 1, 7)
    x_tgt = np.linspace(0, 1, n_zones + 1)
    for loc in ("montague", "trenton"):
        default_matrix = _DEFAULT_FLOW_TARGET_FACTORS[loc]  # (7, 12)
        interp_matrix = np.column_stack([
            np.interp(x_tgt, x_def, default_matrix[:, m]) for m in range(12)
        ])  # (n_zones + 1, 12)
        dvs.update(_flow_target_reduction_specs(loc, drought_levels, interp_matrix))

    # Merge salt-front DVs (no-op when SALT_FRONT_PARAM_MODE == "fixed").
    # Safe to call here because generate_ffmp_formulation runs after module
    # import has completed, so the config-import in _merge_salt_front_dvs
    # doesn't trigger a partial-import cycle.
    # Pass n_drought_levels so the activation-gate DV (when active) resolves
    # to the top 3 indices of THIS N-zone config rather than the default
    # 7-level [4,5,6].
    _merge_salt_front_dvs(dvs, n_drought_levels=n_zones + 1)

    return {
        "description": f"Parameterized FFMP with {n_zones}-zone storage curves",
        "decision_variables": dvs,
    }
