# Synchronous and asynchronous phased reductions: formulation and justification

**Status:** final formulation, confirmed by the author and implemented (2026-12-17) in
`src/formulations/ffmp.py` and `src/simulation.py`. Both papers use this `ffmp_async`. The bounds
and names of every variable are in `docs/notes/methods/decision_variables.md`. Purpose, research questions and interpretation: `papers/ffmp_reoptimization/scope.md`.

## 1. The rule being studied

FFMP Table 1 ("Interstate Operation Formula for Diversions and Flow Objectives") sets the
allowable NYC diversion and the Montague flow objective by storage condition. The same combined
storage in the three NYC reservoirs triggers both.

| Storage condition | NYC diversion (mgd) | Reduction from 800 | Montague flow target (cfs) | Reduction from 1,750 |
|---|---|---|---|---|
| Normal (L1, L2) | 800 | | 1,750 | |
| Drought Watch (L3) | 680 | 15 % | 1,650 | 5.7 % |
| Drought Warning (L4) | 560 | 30 % | 1,550 | 11.4 % |
| Drought Emergency (L5) | 520 | 35 % | 1,471 (annual mean) | 16.0 % |

The Montague L5 target depends on season and salt-front location (FFMP Table 2: 1,100 to 1,650
cfs). Pywr-DRB uses the row for a salt front between river miles 82.9 and 92.5: 1,350 cfs from
December to April, 1,600 from May to August and 1,500 from September to November. Every Montague
L5 value below is the annual mean of the monthly targets.

**Terms.** The regulatory term is *phased reductions* (DRBC Water Code Section 2.5.3, from
Resolution 83-13; Recommendation 3 of the Decree Parties, 1982). "Curtailment" does not occur in the FFMP, in the River Master report
for 1989 or in Kolesar and Serio (2011), and is not used for these rules in prose. *Total
reduction* is the reduction in force at a stage, relative to the Normal value. *Step* is the
further reduction made on entry to a stage.

## 2. Definitions

- **Synchronous (`ffmp_sync`).** On entry to each of L3, L4 and L5, the NYC diversion and the
  Montague flow target are both reduced further, each by at least a minimum step.
- **Asynchronous (`ffmp_async`).** On entry to each stage, either, both or neither is reduced
  further, independently.

In both, a total reduction never decreases as storage falls to a more severe stage. The
formulations have the same variables, the same upper bounds and the same 26 other rule
parameters. **They differ only in the minimum step**, so a difference between their results is
attributable to the requirement that both quantities be reduced at every stage.

## 3. Decision variables

Each variable is a **step**: the further reduction made on entry to one drought stage, in
percent of the 1954 Decree value (800 mgd; 1,750 cfs). NYC and Montague have three each, in both formulations. The total
reduction at a stage is the sum of the steps so far, so it can never decrease.

| Step on entering | NYC, current FFMP | NYC bounds | Montague, current FFMP | Montague bounds |
|---|---|---|---|---|
| Drought Watch (L3) | 15 % | [`s`, 25 %] | 5.7 % | [`s`, 15 %] |
| Drought Warning (L4) | 15 % | [`s`, 20 %] | 5.7 % | [`s`, 15 %] |
| Drought Emergency (L5) | 5 % | [`s`, 10 %] | 4.5 % | [`s`, 10 %] |

The lower bound `s` is **0 in `ffmp_async` and 2.5 % in `ffmp_sync`**. This is the only difference
between the formulations. In `ffmp_async` a step below 2.5 % is applied as zero (Section 5). Every
synchronous vector is also a valid asynchronous vector with the same meaning. The New Jersey and
Trenton variables have the same form.

**What the bounds permit**

| Stage | NYC diversion, current FFMP | Lowest permitted | Montague target, current FFMP | Lowest permitted |
|---|---|---|---|---|
| L3 | 680 mgd | 600 mgd | 1,650 cfs | 1,488 cfs |
| L4 | 560 mgd | 440 mgd | 1,550 cfs | 1,225 cfs |
| L5 | 520 mgd | 360 mgd | 1,471 cfs | 1,050 cfs |

**Reporting.** Figures and text give the resulting diversion limits and flow targets at each stage,
in mgd and cfs.

## 4. Montague target by season in Drought Emergency

The L5 step sets the annual mean of the target. The FFMP's seasonal pattern around that mean enters
with the step. With `s` the L5 step, `s_FFMP` the FFMP's own (4.5 %), `R` the total reduction, `r_m`
the FFMP reduction in month `m` and `r` its annual mean (16.0 %), the reduction in month `m` is

    R_m = R + min(s / s_FFMP, R / r, 1) (r_m - r)

| L4 target (cfs) | L5 step | December to April | May to August | September to November | Annual mean |
|---|---|---|---|---|---|
| 1,550 | 4.5 % (FFMP) | 1,350 | 1,600 | 1,500 | 1,471 |
| 1,550 | 0 % | 1,550 | 1,550 | 1,550 | 1,550 |
| 1,225 | 2.5 % | 1,114 | 1,253 | 1,197 | 1,181 |
| 1,225 | 10 % | 929 | 1,179 | 1,079 | 1,050 |

A zero step keeps the L4 target in every month. A step of at least 4.5 % applies the full FFMP
pattern. The term `R / r` keeps every month at or below 1,750 cfs. On entry to L5 the May to August
target can rise, as it does in the FFMP, but never by more than the FFMP's own 50 cfs.

Synchrony is defined on the annual mean. From May to August the FFMP's own L5 target (1,600 cfs)
is higher than its L4 target (1,550 cfs), so a month-by-month definition would exclude the
current policy.

## 5. Justification

**No fixed ratio.** The Montague to NYC ratio of percentage reductions has not been constant: it
is 0.38 at L3 and L4 and 0.46 at L5 in the FFMP, and the schedules adopted in the 1980 to 1981
drought ranged from about 0.36 to 1.06. What persists across the agreements is that both are
reduced. A fixed ratio would test proportional sharing, which is a different hypothesis.

**Minimum step of 2.5 %.** This is a modeling heuristic for "reduced at every stage", not a
negotiated or estimated value, and no precedent for a minimum step was found in the literature.
The reasons for this size are:

- It is the same percentage for both quantities, so it favors neither.
- It is half of NYC's smallest FFMP step (5 %) and just over half of Montague's (4.5 %).
- It is large enough to be an operational change: 20 mgd and 44 cfs.
- It is small enough to require participation without prescribing size. Using the FFMP's own
  smallest steps would force at least 13.6 % at Montague in L5, against 16.0 % today, and leave
  almost no room below current operations.

**Steps below 2.5 % count as zero in `ffmp_async`.** Montague reliability is scored against
the fixed 1,750 cfs target, so it changes abruptly at zero: with NYC at its FFMP values, reducing
Montague by 0.2 % (3.5 cfs) at every stage lowers annual reliability from 0.987 to 0.883, the same
as a 5 % reduction. Policies that leave Montague unreduced would otherwise lie only on the exact
boundary of a continuous variable, where a search rarely samples. The rule gives 2.5 % one
meaning in both formulations: the smallest reduction recognized as a reduction. Synchronous
policies are unaffected, so nesting is preserved.

**Upper bounds.** Each bound exceeds the current FFMP step by 5 to 10 percentage points, so the
search can go beyond current operations at every stage without proposing a severe reduction at the
mildest one. At Drought Watch, Montague cannot fall below about its present Drought Emergency
average (1,471 cfs). The L3 bounds are a judgment about what is plausible at that stage, and they
may bind: in the earlier searches (Section 7) about 40 % of policies sat at the former NYC limit of
20 % at L3, and 39 % reduced Montague by more than 15 % there. Report how many policies lie at them.

**Maximum total reductions.** In July 1965 DRBC limited the NYC diversion to 335 mgd (58 % below
800, although NYC's entitlement was then 490 mgd), so the NYC limit of 360 mgd (55 %) is within
precedent. The Montague limit of 40 % (1,050 cfs, or 929 cfs from December to April) is slightly wider than
the FFMP itself, whose lowest target is 1,100 cfs (37 %, Table 2, salt front downstream of river
mile 82.9). It stays above the 1,025 cfs (41 %) that DRBC staff considered in 1965. Mark 1,100 cfs
on figures and identify policies beyond it.

**Interpretable variables.** Each variable is a change in one entry of FFMP Table 1. Kolesar and Serio (2011, p. 23) likewise kept the structure of their release rules as
simple as possible to ease implementation.

## 6. Alternatives considered

| Alternative | Reason not adopted |
|---|---|
| Fixed Montague to NYC ratio | Tests proportionality as well as joint reduction; no basis in practice |
| Ratio searched within a band | Same objection; the band limits would be arbitrary |
| Total reduction at L5 with phasing fractions for L4 and L3 | Allows the full reduction at L3, but the variables are hard to interpret and a reduction of that size at Drought Watch is not plausible |
| Total reduction at each stage, searched directly | Needs an ordering rule; only one random vector in six is in order for each quantity |
| Minimum step at the FFMP's smallest steps | Over-constrains Montague (Section 5) |
| Separate storage triggers for NYC and Montague | Replaces the single drought-stage declaration of the FFMP, adds about nine variables, and confounds stage timing with joint reduction |
| On/off variable for each stage | Adds six discrete variables; the 2.5 % rule does the same without them |
| Seasonal pattern of the Montague L5 target as a decision variable | Open (end of Section 7) |

## 7. Supporting evidence

These are diagnostics, not results of the study.

**Phased-reduction screen** (historical record, all other rules at FFMP values;
`scripts/temporary/phased_reduction_screen.py`, local and not tracked by git):

| NYC / Montague reductions | NYC reliability | Montague reliability | Montague deficit (%) | NYC storage, 1st percentile (%) |
|---|---|---|---|---|
| FFMP / none | 0.883 | 0.987 | 4.4 | 3.1 |
| FFMP / minimum steps | 0.883 | 0.883 | 10.0 | 5.1 |
| FFMP / FFMP | 0.883 | 0.870 | 17.8 | 8.1 |
| 50 % at every stage (outside the bounds) / none | 0.844 | 1.000 | 0.0 | 10.6 |
| 50 % at every stage / minimum steps | 0.844 | 0.883 | 8.4 | 15.0 |

Any Montague reduction costs about 0.10 in Montague reliability (four epsilons). Its size then
trades the Montague deficit against NYC storage.

**Existing Pareto sets.** Two earlier historical searches used a retired 36-variable formulation
with independent NYC and Montague reductions. About 4 % of their policies reduce both quantities
by at least 2.5 % at every stage. At Drought Watch, 52 to 55 % reduce NYC only and 9 to 12 %
reduce Montague only. The synchrony requirement is therefore expected to bind.

**Open question: should the seasonal pattern of the Montague L5 target be a decision variable?** The
form considered is one variable, `D`, the May to August target minus the December to April target
(250 cfs in the FFMP), applied around the annual mean that the steps set: December to April
`M - 0.483 D`, September to November `M + 0.117 D`, May to August `M + 0.517 D`. It would be the same
in both formulations (33 variables each). The alternative is to keep the FFMP pattern fixed.

- **Where the target matters.** With FFMP rules, L5 covers 904 days of the historical record: 584 from
  December to April, 123 from May to August (all in 1965) and 197 from September to November. The
  Montague target governs the flow on 18 %, 80 % and 58 % of them.
- **Size of the effect.** Over `D` = 0 to 250 cfs, the Montague deficit changes by up to 1.3 epsilons, mostly
  where NYC reductions are small, and the other objectives by about 0.6 or less. Lower `D` improves
  nearly every objective, so a search would be expected to move toward an equal target in all months.
- **Trenton deficit as the salinity measure.** FFMP Section 2 states that the Trenton flow objectives
  exist "to control salinity intrusion in the Delaware Estuary". The Trenton deficit counts every week
  below 3,000 cfs in any season, so it does register a summer shortfall. It weights all seasons equally.
  With `D` = 0 and FFMP reductions, the lowest 7-day flow in summer 1965 falls from 3,428 to 3,298 cfs and
  stays above 3,000.
- **Range.** FFMP Table 2 uses differences of 50, 250, 250 and 0 cfs, depending on the location of the salt front,
  which the model does not simulate.

## 8. Verification

`tests/test_phased_reductions.py` and `tests/test_flow_target_reductions.py` check that:

- the baseline vector of each formulation reproduces the FFMP tables to 1e-12;
- the two formulations differ only in the lower bound of the six steps, and every current FFMP step
  lies inside its bounds;
- every applied `ffmp_sync` step is at least 2.5 %, and every applied `ffmp_async` step is zero or at
  least 2.5 %;
- every `ffmp_sync` vector is an in-bounds `ffmp_async` vector that decodes to the same tables;
- `ffmp_async` can leave either quantity unreduced in every month while the other is reduced;
- a zero Montague L5 step keeps the L4 target in every month, and entering L5 never raises any month
  by more than 50 cfs.

Objective values of the two baseline vectors agree to well within epsilon, not exactly, because
rounding-level input differences move the Montague deficit by about 0.06 percentage points.

After the searches, no synchronous policy should epsilon-dominate the merged asynchronous set. Any
that does measures search error.

**Still open:** add `formulations` beside `designs` in `src/papers.py`, and load (design,
formulation) pairs in the cube-backed figures, once `figure_plan.md` is rebuilt.

## Sources

- FFMP: `docs/Appendix_A_FFMP-20180716-Final.pdf`, Sections 2 and 4, Tables 1 and 2.
- DRBC Resolution 83-13 (1983), and *Interstate Water Management Recommendations of the Parties to
  the U.S. Supreme Court Decree of 1954* (1982), Recommendation 3, Tables 1 and 2.
- Hogarty, R. A. (1970). *The Delaware River Drought Emergency*, pp. 20 and 24.
- Reports of the River Master: USGS OFR 81-810 and 82-341 (1980 to 1981 schedules, read in the
  literature screen and to be rechecked before citation) and OFR 90-551 (1989).
- Kolesar, P., and Serio, J. (2011). Breaking the deadlock. *Interfaces*, 41(1), 18-34.
