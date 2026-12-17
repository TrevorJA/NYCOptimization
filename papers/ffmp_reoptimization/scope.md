# Scope: FFMP re-optimization paper

Target venue: Journal of Water Resources Planning and Management.

## Contribution

The 2017 Flexible Flow Management Program (FFMP) reduces the allowable New York City (NYC)
diversion and the Montague flow target together at each successive drought stage (Drought Watch,
Drought Warning and Drought Emergency). This paper
quantifies the system performance forgone by that requirement. It re-optimizes the FFMP rule
parameters twice, once with the requirement retained and once with it relaxed, and compares the
two sets of Pareto-approximate policies on the historical record and under deeply uncertain
streamflow and NYC demand.

The two formulations differ in one feature only: whether every drought stage must reduce both
quantities further. The comparison is therefore a constraint relaxation between nested
formulations, and the difference between them is the cost of that requirement, objective by
objective.

## Research questions

1. To what extent can re-optimization of the FFMP rule parameters improve system performance on
   the historical record, relative to current operations, when the NYC diversion and the Montague
   flow target continue to be reduced at every drought stage?
2. What further improvement becomes attainable when the two reductions are decoupled, and how are
   the resulting gains and losses distributed among NYC supply, the downstream flow targets, the
   New Jersey diversion, reservoir storage and flood exposure?
3. How does the synchrony requirement affect the robustness of the Pareto-approximate policies,
   measured as the fraction of deeply uncertain states of the world (SOWs) in which the
   satisficing criteria are met?

Working hypotheses:

- **H1.** Policies exist that retain synchronous reductions and improve on current operations in
  at least one objective without degrading any other beyond its epsilon.
- **H2.** Relaxing synchrony extends the attainable trade-offs mainly through policies that reduce
  the NYC diversion before the Montague flow target, because any Montague reduction lowers
  compliance with the 1,750 cfs target while an early NYC reduction conserves storage for later
  directed releases.
- **H3 (direction open).** The additional freedom may improve robustness, by allowing the less
  costly reduction to be used first, or degrade it, by allowing the search to fit the 1960s
  drought more closely.

## The two formulations

| | Synchronous (`ffmp_sync`) | Asynchronous (`ffmp_async`) |
|---|---|---|
| Definition | On entry to each of Drought Watch (L3), Drought Warning (L4) and Drought Emergency (L5), **both** the NYC diversion and the Montague flow target are reduced further, each by at least a minimum step | At each drought stage, **either, both or neither** is reduced further, independently |
| Minimum step | 2.5 % of the normal value (20 mgd; 44 cfs) | None; a step below 2.5 % is applied as zero |
| Decision variables | The further reduction (step) on entering each stage, searched separately for the two quantities | Same |
| Lowest values permitted (L3 / L4 / L5) | NYC 600 / 440 / 360 mgd; Montague 1,488 / 1,225 / 1,050 cfs | Same |
| Across stages | Total reduction is non-decreasing from L3 to L5 | Same |
| Phased-reduction variables | 6 | 6 |
| All other rule parameters (26) | Searched | Searched identically |

Both formulations have 32 decision variables. Current operations are feasible in both, and every
synchronous policy is also an asynchronous policy. The specification, the interpretation of each
variable and the reasons for each choice are in
`docs/notes/code_implementation/curtailment_formulations_plan.md`.

**What synchronous does not mean.** It does not require equal percentages, equal volumes or a
fixed ratio between the two reductions, and it makes no statement about equal hardship. In both
formulations the same combined NYC storage triggers every stage, so "asynchronous" refers to the
stage at which each quantity is reduced, not to separate triggers or dates.

**Other reductions.** The New Jersey diversion and the Trenton flow target are searched
identically in both formulations and are outside the definition of synchrony. The 2017 FFMP does
not reduce them at every stage: New Jersey is unchanged at L3, and Trenton is reduced once, at L3.

## What the record supports about the origin of the rule

The manuscript separates what the agreements state from how we interpret them.

**Documented**

- The schedule was negotiated. In 1982 the Decree Parties gave "unanimous consent" to "a schedule
  of phased reductions in diversions, releases, and flow objectives", which DRBC adopted as
  Resolution 83-13. The NYC and Montague values of the 2017 FFMP (Table 1) are nearly the same
  (1,650 rather than 1,655 cfs at the first stage). Changes to these rules require the unanimous
  approval of the Decree Parties (Kolesar and Serio, 2011, p. 19).
- The rules evolved by compromise. Kolesar and Serio (2011, p. 22) describe the pre-2007 operating
  rules as "a patchwork of compromises and rule-of-thumb approaches", "based largely on experience
  and intuition". Their subject is the conservation release rules, so cite this for the character
  of the rules in general, not for the drought-stage reductions.
- In July 1965 DRBC found that an equitable apportionment, "giving due weight to the necessity to
  distribute the risks of shortage", required reducing both the releases and the NYC diversion
  (quoted in Hogarty, 1970, p. 24).
- The two have also been adjusted separately by agreement. From February to May 1989, at the
  unanimous request of the Decree Parties, releases to meet the Montague flow objective were
  suspended and NYC reduced its diversion by the equivalent amount (USGS OFR 90-551).

**Not documented, and not to be claimed**

- No source found so far gives a burden-sharing rationale for the individual stage values. In 1982
  NYC joined the recommendation without accepting "any general responsibility under the doctrine
  of equitable apportionment".
- The motives of the parties, the fairness of the schedule, or the acceptability of any
  alternative.

**Wording for the manuscript.** "The FFMP reduces both quantities at each successive drought
stage. We interpret this structure as a requirement of joint participation, and examine what it
costs in system performance." The minimum step is a modeling heuristic that expresses joint
participation. It is not a negotiated value. The Montague flow target is an obligation that serves
several downstream interests, not a party, so gains and losses are attributed to objectives and
not to "parties".

Staggered participation is also a negotiated form of agreement. Under the 2019 Colorado River
Lower Basin Drought Contingency Plan, Arizona and Nevada contribute from a Lake Mead elevation of
1,090 ft and California from 1,045 ft. The asynchronous formulation should be presented as a
different kind of agreement, not as the absence of one.

## Experiment

1. Search both formulations on the historical record with the same objectives, epsilons and NFE,
   and five seeds each at 750k NFE. The ten searches cost about 47,000 to 57,000 SU. Results are
   the merge of all five seeds at 750k NFE.
2. Compare current operations with the synchronous set (the gain from re-optimizing the existing
   form of agreement), and the synchronous with the asynchronous set (the cost of the synchrony
   requirement).
3. Re-evaluate every Pareto-approximate policy of both sets, and the current FFMP policy, on
   E_test. Report satisficing robustness for each stakeholder criterion set and for all criteria
   jointly. Regret is not reported in this paper.
4. Classify each asynchronous policy, stage by stage, as reducing both quantities, NYC only,
   Montague only or neither, using the same 2.5 % step. This shows which form of asynchrony
   produces any gain.

## Limits on interpretation

- **The sign of the search result is fixed by nesting.** Except for search error, the asynchronous
  set cannot be worse on the historical record. The findings are the magnitude of the difference,
  its distribution among the objectives, and its persistence on E_test, where the sign is free.
- **Part of the cost is a property of the Montague reliability objective.** Montague reliability is
  scored against the fixed 1,750 cfs target, so any reduction of the target, however small,
  produces failing weeks while that stage is in force. With the other rules at their FFMP values,
  a 0.2 % Montague reduction lowers annual reliability from 0.99 to 0.88, about the same as a 5 %
  reduction. Every synchronous policy incurs this loss whenever a drought stage is entered. Report
  it as the consequence of departing from the Decree flow at all, and use the Montague deficit
  objective for the cost of the size of the departure. State the threshold wherever reliability is
  reported: on the historical record, the current FFMP has 102 weeks below 1,750 cfs and none below
  the target that the FFMP itself prescribes.
- **A gain can be a transfer.** A larger Montague reduction raises NYC storage at the expense of
  downstream flow. Report the share of synchronous policies that an asynchronous policy
  epsilon-dominates, not only hypervolume.
- **A nominal reduction is not a volume of water.** NYC reductions apply to the allowable 800 mgd,
  while the historical demand series averages 547 mgd. Kolesar and Serio (2011, p. 33) call the
  premise that NYC diverts its full 800 mgd the FFMP's "fundamental shortcoming". Set against demand
  from June 1961 to May 1967, a 5 % reduction (40 mgd) would have been exceeded on 28 % of days and
  lowered the diversion by 26 mgd on average. Report the change in diversion beside the nominal
  reduction. The cost of synchrony should depend on NYC demand, which E_test
  varies.
- **Synchrony is defined on the annual mean at Montague.** The L5 target varies by season, and from
  May to August it is higher than the L4 target in the FFMP itself (1,600 against 1,550 cfs). A
  month-by-month definition would exclude current operations.
- **Rule curves are searched in both formulations**, so the cost is measured after the onset of
  each drought stage has been re-optimized. A policy can also avoid a reduction by entering a
  stage less often.

## Positioning

The literature screen so far has found no study that searches separate stage-by-stage reductions
for several quantities or users, or that measures the cost of joint reductions by relaxing the requirement
within nested formulations. A full review is needed before claiming novelty.

- **Cost of an agreed constraint.** The "price of fairness" (Bertsimas et al., 2011) is the scalar
  analogue. Rival framings (Quinn et al., 2017) support comparing formulations of one problem, but
  are not nested. Arnold et al. (2026, *Nature Water*) quantify efficiency forgone for equity among
  Zambezi hydropower producers.
- **Delaware River Basin policy analysis.** Kolesar and Serio (2011) redesigned the conservation
  releases that became the FFMP. They kept the existing drought curves, judging a challenge to them
  "politically risky" (p. 25 to 26), and did not examine the drought-stage reductions of the NYC
  diversion and the Montague target. This paper addresses that gap.
- **Cooperative regional supply agreements.** Gold et al. (2022) on the stability of agreements;
  Zeff et al. (2016) on cooperative drought adaptation.
- **Shortage policies optimized with Borg.** Alexander (2018, M.S. thesis, University of Colorado)
  searches tiered Lake Mead shortage volumes in aggregate. The division among states is fixed by
  the 2007 rules.
- **Complexity of rationing rules.** Adeloye and Soundharajan (2018) find marginal gains from more
  hedging stages at the Pong reservoir, for aggregate demand. This is an analogy for a small
  effect, not a test of coupling.
- **Vocabulary.** "Synchronous" and "asynchronous" are this study's labels, defined at first use
  beside DRBC's own term, "phased reductions". Avoid confusion with the asynchronous
  parallelization of Borg and with hydrologic synchrony (coincident floods or droughts).
