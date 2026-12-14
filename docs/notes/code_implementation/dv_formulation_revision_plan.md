# Plan: decision-variable revision (fixed conservation releases, stage-wise flow-target reductions)

**Status:** implemented locally 2026-12-14 (code, tests, notes, manuscript text), with the
plain cap of Section 3 on the Montague L5 row and `ffmp` replaced in place. The cluster steps
of Section 7 are open (`TODO.md`, rerun chain item 1b). Written 2026-12-14 against commit
`51f4ef8`.
**Scope:** the `ffmp` formulation and its `ffmp_N` variants. Objectives, epsilons, ensembles
and the re-evaluation method are unchanged.

This plan states what changes and why, where the change lands, and how to verify it. It does
not prescribe the implementation. Read the code named in Section 5 before editing; several
details there (the `ffmp_N` interpolation, the plotting modules, the stored `.set` readers)
need judgment that this plan leaves open.

## 1. Why the formulation changes

Two patterns in the historic-design results trace to the formulation, not to the search.

**Conservation releases sit at their lower bound.** The four `mrf_profile_scale_{season}`
variables (bounds [0.8, 2.6]) settle at 0.8. Conservation releases are credited one-for-one
against the directed release to Montague (`TotalReleaseNeededForDownstreamMRF` in Pywr-DRB
`parameters/ffmp.py`), so when the Montague target binds the scale changes nothing, and when
it does not bind the release only lowers storage. No active objective rewards these releases.
The 0.8 bound is also below the negotiated floor: the model baseline is FFMP Table 4a, which
Appendix A Section 5.b calls the "drought neutral minimum releases", and the scale also
multiplies the L3 to L5 rows, which the FFMP fixes in Table 3.

**Flow-target curtailment is not monotone and is parameterized unlike the diversions.** The
six `mrf_target_scale_{montague,trenton}_{level}` variables are independent per-level
multipliers capped at an effective factor of 1.0. A policy can cut a flow target more at L3
than at L4, and the 1.15 scale cap forces a residual Montague cut at L5 (0.771 × 1.15 = 0.887
for December to April) that the search did not choose. The NYC and NJ diversion variables are
already stage-wise increments and monotone by construction.

FFMP source for every table cited here: `docs/Appendix_A_FFMP-20180716-Final.pdf` (Table 1 and
Table 2 on p. 7, Table 3 on p. 8, Section 5.b on p. 12, Tables 4a to 4g on pp. 14 to 20). The
PDF is password-protected for some readers; `pdftotext -layout` extracts it.

## 2. Decisions taken

1. Conservation releases are fixed at the FFMP baseline and are not decision variables. The
   four `mrf_profile_scale_*` variables are removed.
2. Flow-target factors become stage-wise reductions, in the same form as the diversion
   reductions: each variable is the additional fractional reduction of the Decree target on
   entry to a drought stage, and the effective factor is 1 minus the running sum.
3. The lower bound of every flow-target reduction is 0.0.
4. The Montague L5 row is seasonal. Its variable acts on the row mean, and the FFMP's
   seasonal shape is kept.
5. The maximum total reduction per gauge is the depth the current bounds allow, rounded:
   0.45 at Montague and 0.40 at Trenton, split across stages as in Section 4.

Deliberately not included: any minimum curtailment per stage, any constraint on zone
separation (zones may collapse), any new objective, any post-processing metric.

## 3. Target formulation

| Group | Before | After |
|---|---|---|
| NYC allocation reductions | 3 | 3 (unchanged) |
| NJ allocation reductions | 2 | 2 (unchanged) |
| Storage-zone shifts | 15 | 15 (unchanged) |
| Flood-zone release scales | 6 | 6 (unchanged) |
| Conservation-release seasonal scales | 4 | 0 (fixed at baseline) |
| Flow-target variables | 6 multipliers | 6 stage-wise reductions |
| **Total** | **36** | **32** |

**Flow-target reductions.** One variable per gauge per drought stage (L3, L4, L5). With
cumulative reduction `R_k` at stage `k`:

- L3 and L4 rows are flat in the FFMP, so the monthly factor is `1 − R_k` in every month.
- Trenton L5 is flat in the model's table and follows the same rule.
- Montague L5 is seasonal. `1 − R_5` is the row mean and the default row supplies the shape.
  A multiplicative shape (`factor_m = (1 − R_5) × default_m / mean(default)`) keeps every
  monthly factor within the current reach at the depth cap; an additive shape does not. The
  effective factor stays capped at 1.0. Confirm the choice against the baseline-reproduction
  test and state the convention (month-weighted or day-weighted mean) in the note.

Monotonicity then holds for the row mean. In May to August the Montague L5 factor can exceed
L4, as it does in the FFMP itself (Table 2 gives 1,600 cfs against 1,550 cfs at L4), and that
is intended: the baseline must be reproduced exactly.

Baseline reductions that reproduce the FFMP:

| Gauge | L3 | L4 | L5 |
|---|---|---|---|
| Montague | 0.0571 | 0.0571 | 0.0452 (row mean 0.8857 to 0.8405) |
| Trenton | 0.10 | 0.0 | 0.0 |

Trenton's L4 and L5 baselines sit on the lower bound. The statement in
`decision_variables.md` that every baseline increment is interior applies to the diversions
only.

Variable names should parallel `{nyc,nj}_allocation_reduction_*`. The names
`mrf_profile_scale_*` and `mrf_target_scale_*` are retired and must be purged everywhere
(project rule; see `tests/test_terminology.py` for how retired terms are guarded).

## 4. Bounds

Every reduction has lower bound 0.0. Upper bounds:

| Gauge | L3 | L4 | L5 | Maximum total reduction | Flow at that depth |
|---|---|---|---|---|---|
| Montague | 0.15 | 0.15 | 0.15 | 0.45 | about 963 cfs (row mean) |
| Trenton | 0.20 | 0.10 | 0.10 | 0.40 | 1,800 cfs |

The totals are the depth the current bounds allow, rounded. The current bounds are a scale in
[0.65, 1.15] on each default row, so the deepest reachable factor is 0.65 × default: a total
reduction of 0.4537 at Montague (L5 row mean) and 0.415 at Trenton. For comparison, the FFMP's
own deepest values are 1,100 cfs at Montague and 2,500 cfs at Trenton.

The per-stage split follows the diversion rule already in `src/formulations/ffmp.py`: upper =
baseline increment + headroom, with the summed uppers equal to the maximum total.

**Consequence to accept knowingly.** The total depth is preserved, but it is reachable only
at L5. Under the current multipliers each level reaches its full depth independently; under
stage-wise reductions the cut available at L3 is about 0.15 at Montague (0.387 now) and 0.20
at Trenton (0.415 now). This is inherent to the stage-wise form and mirrors the NYC variables
(0.20 / 0.40 / 0.50 cumulative).

`ffmp_N` applies the same rule to its interpolated rows, with the headroom split uniformly
across its drought-affected zones, as `_reduction_specs` does for the diversions.

## 5. Where the change lands

Investigate each before editing; this list comes from a name search and is a starting point.

- `src/formulations/ffmp.py`: the variable registry for `ffmp` and `generate_ffmp_formulation`,
  the flow-target helper and its bounds constant, per-gauge maximum-reduction constants
  beside the NYC and NJ ones, and the docstrings that state the variable count.
- `src/simulation.py`: remove the conservation-release scaling and its season table if nothing
  else uses it; rewrite the flow-target apply function as a decode of stage-wise reductions;
  both `_apply_ffmp_params` and `_apply_nzone_ffmp_params`. `_apply_flood_release_scaling`
  documents an ordering dependency on the removed function.
- `tests/test_flood_release_dvs.py` and any test that asserts the count of 36, the bin-edge
  property of the seasonal scales, or baseline reproduction.
- Plotting and analysis that name the retired variables or group variables by name:
  `src/plotting/{policy_rules,drought_curtailment,policy_dynamics,dv_distributions}.py`.
- `scripts/supplemental/objective_dynamics_figures.py` and
  `ensemble_objective_dynamics_figures.py`: the contrast policy sets the flow-target scale to
  0.80 at every level, which the new bounds cannot express at L3. Redefine it.
- Anything that reads stored `.set` files by variable name or column count.
- Pywr-DRB should need no change: the apply functions write the monthly and daily factor
  tables on `NYCOperationsConfig`. Confirm.

## 6. Verification

- The baseline vector reproduces the default monthly flow-target table and the default daily
  release profiles exactly, for `ffmp` and for each `ffmp_N`.
- The all-upper-bound vector gives the depth in Section 4.
- The decoded row means are non-increasing across stages for random in-bounds vectors.
- The baseline policy is unchanged, so its objective values must equal the existing step-06
  baseline. If they do, the baselines and the current-FFMP E_test cube are not superseded by
  this change; confirm by equality on one run before relying on it.
- Full test suite, then the smoke search (`workflow/submit_smoke.sh`).

## 7. Consequences on the cluster

- Step 00 must be rerun: the problem JARs take the variable count from
  `src.formulations.get_n_vars` at build time.
- The HIST seed-1 and seed-2 searches (about 13,500 SU together) ran under 36 variables and
  are superseded. So is the convergence reading planned on them.
- The slug `ffmp_obj8` does not encode the variable count. Archive
  `outputs/historic/ffmp_obj8` (sets, runtime files, metrics, figures) before any rerun,
  following the pattern in `archive/README.md`.
- No matched-design search has run yet (`TODO.md` Section 2), so only the HIST cells are
  repeated. Make the change before those searches are submitted.
- `TODO.md` needs an item for the rerun and a correction to the rerun-chain state, which says
  the problem JARs are current.

## 8. Documents to update with the code

- `docs/notes/methods/decision_variables.md`: the variable table, the bounds rationale
  (the conservation-scale and flow-target-scale entries, and the "zero reductions are
  reachable by design" passage as it now applies to flow targets), the season-window and
  flood-scaling paragraphs that mention the removed scales.
- The manuscript decision-variable table, count and Section 3.2.1 text; the limitation that
  conservation releases are held at the negotiated schedules and not re-optimized.
- `docs/manuscript/figure_sequence_plan.md`: the "minimum daily release" panel is no longer a
  decision-variable group.
- `.claude/CLAUDE.md` and `docs/research_project_summary.md` where they state 36 variables.
- `docs/notes/terminology.md` for the new variable group.
- Notes that quote the retired variables from superseded archives
  (`transfer_evaluation.md`, `objective_dynamics_diagnostics.md`).

## 9. Open and deferred

- **Synchronous versus asynchronous curtailment** (definitions not settled). A second
  formulation may be run alongside this one to measure what the expectation that all parties
  curtail together costs in Pareto performance and robustness. The formulation in this plan is
  monotone and independent: each party's reductions accumulate across stages, but one party's
  may be zero at a stage where another's is not. Which label it carries, and what the other
  formulation is, must be fixed before implementation, because it decides what is built first.
  Questions to settle: how synchrony is defined so that it holds by construction; whether the
  comparison varies synchrony alone or also monotonicity; whether the FFMP baseline stays
  feasible (New Jersey is not reduced at L3 and Trenton is not reduced further at L4, Table 1);
  which designs the second formulation is run on and at what search cost; and how the
  comparison sits beside the study's scenario-design question. The formulation name is part of
  the slug, so two registered formulations get separate output trees and separate JARs.
- **Seasonal flow-target profiles** (possible later extension): variables that reshape the
  monthly rows, in place of the single row-mean reduction at Montague L5.
