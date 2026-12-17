# Plan: synchronous and asynchronous curtailment formulations

**Status:** Sections 2 and 3 are implemented locally (2026-12-16) except item 7 and the
loading of both formulations in cube-backed figures, which wait for the figure plan. Open:
the scenario-design manuscript's variable table, the figure plan, and the cluster steps of
Section 5. Purpose and interpretation: `papers/ffmp_reoptimization/scope.md`.
The synchronous rule is provisional; its open questions are in
`papers/ffmp_reoptimization/TODO.md` (R0), and no search is submitted before they are settled.

## 1. Outcome

Two registered formulations replace `ffmp`:

| Name | Variables | Used by |
|---|---|---|
| `ffmp_async` | 32 | Both papers |
| `ffmp_sync` | 29 | FFMP re-optimization paper only, `historic` design |

`ffmp` is retired as a formulation name. "FFMP" then means only the current policy. The current
`ffmp` limits the L3 reduction to 0.20 for NYC and 0.15 for Montague, so it matches neither
formulation. Objectives, epsilons, ensembles and the re-evaluation method do not change.

Implement this before any search is submitted for either paper.

## 2. Decision variables

NJ reductions (2), Trenton flow-target reductions (3), rule-curve shifts (15) and flood-release
scales (6) are shared by both formulations and keep their current form and bounds: 26 variables.
`R_k` is the total reduction at stage `k`.

**`ffmp_async`: 26 + 6.** Three variables each for NYC and Montague:

    R_L5 = D,  R_L4 = f4 * R_L5,  R_L3 = f3 * R_L4

| Variable | Bounds | FFMP value, NYC | FFMP value, Montague |
|---|---|---|---|
| `D`, total reduction | NYC [0, 0.50]; Montague [0, 0.45] | 0.35 | 0.1595 |
| `f4`, fraction of the L5 reduction reached at L4 | [0, 1] | 0.8571 | 0.7164 |
| `f3`, fraction of the L4 reduction reached at L3 | [0, 1] | 0.50 | 0.50 |

Reductions are monotone by construction, the full depth is reachable at any stage, and the
maximum total reductions are unchanged.

**`ffmp_sync`: 26 + 3.** NYC keeps its stage-wise steps with a nonzero lower bound. Montague has
no variables of its own:

    R_NYC,k = sum of NYC steps to stage k
    R_Montague,k = rho_k * R_NYC,k

| | L3 | L4 | L5 |
|---|---|---|---|
| NYC step bounds | [0.05, 0.20] | [0.05, 0.20] | [0.05, 0.10] |
| `rho_k` (FFMP Montague / NYC total reduction) | 0.3810 | 0.3810 | 0.4558 |
| Resulting Montague total reduction | 0.019 to 0.076 | 0.038 to 0.152 | 0.068 to 0.228 |

Compute `rho_k` from the default tables rather than typing it in. The ratios do not fall across
stages, so Montague is monotone too. The FFMP's L5 step (0.05) sits on its lower bound.

**Montague L5 is seasonal.** Both formulations keep the existing decode (row mean `1 - R_L5`,
FFMP seasonal shape, monthly factor capped at 1.0). In `ffmp_sync`, when the NYC total at L5 is
below about 0.177, the cap holds the May to August target at 1,750 cfs. The synchrony
requirement is therefore defined on the annual mean reduction, not on every month.

## 3. Code changes

1. **Registry** (`src/formulations/ffmp.py`, `__init__.py`): build both from one shared
   variable block. Remove the `ffmp` entry and the `name="ffmp"` defaults, so a caller that
   names no formulation fails. Extend the salt-front merge, which tests for `ffmp` by name.
2. **Decode** (`src/simulation.py`): one function turns a parameter dict into NYC and Montague
   total reductions by formulation; the existing table-writing code consumes them.
   `dvs_to_config` and `_constraint_defaults` dispatch on the name.
3. **Name parsing**: `src/simulation.py` calls `int()` on whatever follows `ffmp_` and would
   crash on the new names. Use one helper that recognizes `ffmp_{digits}` only.
4. **Diagnostics** (`src/diagnostics.py`): register `drb_ffmp_async` and `drb_ffmp_sync`, and
   remove `ffmp`. `problem_name_for` falls back to shorter tokens, so while `ffmp` remains, an
   unregistered `ffmp_sync` slug resolves silently to the wrong variable count.
5. **Workflow**: `09_run_diagnostics.sh` hardcodes `derive_slug('ffmp')`. Rename the
   `ffmp_obj8_*` env files, add one for `ffmp_sync` on `historic`, and let
   `submit_production_search.sh` take the formulation. About 30 workflow scripts name
   `ffmp_obj8`; check each.
6. **Current FFMP policy outputs**: the step-06 baseline and its E_test cube are named by
   formulation. Both formulations decode the same policy, so store it once under a name that
   does not depend on the formulation.
7. **Papers** (`src/papers.py`): add `formulations` beside `designs`: both for
   `ffmp_reoptimization`, `ffmp_async` for `scenario_design`. Cube-backed figures load
   (design, formulation) pairs.
8. **Plotting and analysis**: modules that read the reduction variables by name
   (`drought_curtailment`, `dv_distributions`, `policy_dynamics`, the objective-dynamics
   scripts) should read decoded total reductions instead, so both formulations share an axis.

**`ffmp_N`:** keeps its name and stage-wise steps. It is a conditional SI extension; align it
with `ffmp_async` only if it is run.

## 4. Verification

- Both baseline vectors reproduce the default delivery factors and monthly flow-target table.
  The `ffmp_async` products may differ from the table in the last floating-point digit, so
  test to 1e-12 and confirm that the step-06 objective values are equal before reusing any
  existing current-FFMP output.
- For random in-bounds vectors: total reductions never fall across stages in either
  formulation; in `ffmp_sync`, both parties' mean reductions rise at every stage and hold the
  FFMP ratio.
- Nesting: random `ffmp_sync` policies convert to in-bounds `ffmp_async` vectors that decode to
  the same tables. After the searches, use the same conversion to check for search error: no
  synchronous policy should dominate the merged asynchronous set.
- `ffmp_async` can express a 0.50 NYC cut at L3 with Montague at zero, and the reverse at 0.45.
- Full test suite, then one smoke search per formulation.

## 5. Order of work

1. Registry, decode, name parsing and tests (local).
2. Diagnostics, workflow, env files, baseline naming, papers registry (local).
3. Documents: `decision_variables.md`, the scenario-design manuscript's variable table and
   bounds text, `papers/README.md` (the papers no longer share one formulation), `CLAUDE.md`
   (formulation names; the scope guard should allow this comparison), `code_glossary.md`,
   `docs/terminology.md`, and the retired name in `tests/test_terminology.py`.
4. `papers/ffmp_reoptimization/figure_plan.md`, rebuilt around the two formulations and without
   the regret figure.
5. Cluster: archive `outputs/historic/ffmp_obj8`, rebuild the JARs (step 00), smoke both, then
   submit the `historic` searches.
