# Scope: FFMP re-optimization paper

Target venue: Journal of Water Resources Planning and Management.

## Contribution

Drought agreements among parties that share a reservoir system often require every party to
accept a small curtailment at each drought stage. The requirement reflects negotiation and
social compromise. This paper quantifies what it costs in system performance, shows which
party bears that cost, and tests whether it persists under deep uncertainty. The Delaware
River Basin is the case: the FFMP reduces the NYC diversion and the Montague flow target
together at each drought stage.

## Research questions

1. How much can outcomes improve by re-optimizing the FFMP while NYC and Montague are still
   curtailed together at every drought stage?
2. How much more can they improve when the two curtailments are independent in timing and size,
   and which parties gain or lose?
3. Do the differences between the two formulations persist across deeply uncertain streamflow
   and NYC demand?

Question 3 is open in direction. Policies with more freedom may be fitted more closely to the
1960s drought and be less robust.

## The two formulations

The synchronous rule below is provisional and is to be revisited before any search
(`TODO.md`, R0).

| | Synchronous (`ffmp_sync`, 29 variables) | Asynchronous (`ffmp_async`, 32 variables) |
|---|---|---|
| NYC diversion | Curtailed at every drought stage, in steps of 5 to 20 / 5 to 20 / 5 to 10 % at L3 / L4 / L5 | Curtailed by any amount at any stage, or not at all, up to 50 % |
| Montague flow target | Curtailed at every stage, in the FFMP's proportion to the NYC curtailment at that stage | Curtailed by any amount at any stage, or not at all, up to 45 %, independently of NYC |
| Across stages | The total curtailment never falls as drought worsens | Same |
| NJ diversion, Trenton flow target, rule curves, spill mitigation releases | Searched | Searched identically |

- The current FFMP policy is feasible in both formulations.
- The synchronous formulation requires an NYC step of at least 5 % at every stage, the FFMP's
  smallest step, so no synchronous policy can skip a stage.
- Every synchronous policy is also a feasible asynchronous policy.
- New Jersey and Trenton are outside the definition of synchrony because their curtailments
  matter much less to NYC storage. The FFMP does not curtail them in step either: New Jersey
  is not curtailed at L3, and the Trenton target is reduced once, at L3.

Current FFMP curtailments (NYC / Montague, annual mean): 15 / 5.7 % at L3, 30 / 11.4 % at L4,
35 / 16.0 % at L5.

## Experiment

1. Search both formulations on the historical record with the same objectives, epsilons and
   NFE, and five seeds each at 750k NFE. The ten searches cost about 47,000 to 57,000 SU.
   Results are the merge of all five seeds at 750k NFE.
2. Compare current FFMP to synchronous (the gain from re-optimizing the existing agreement)
   and synchronous to asynchronous (the cost of the synchrony requirement).
3. Re-evaluate every Pareto-approximate policy of both sets, and the current FFMP policy, on
   E_test. Report satisficing for each party and for all parties jointly. Regret is not
   reported in this paper.

## Interpretation limits

- **The sign of the search result is partly fixed.** The synchronous policies are a subset of
  the asynchronous ones, so on the historical record the asynchronous front cannot be worse
  except through search error. The findings are the size of the difference, its distribution
  among the parties, and its persistence on E_test.
- **The difference has two sources.** The formulations differ in independence and in
  curtailment size, and the comparison does not separate them. Describe the asynchronous
  policies that dominate synchronous ones by whether they curtail one party alone, curtail
  early and deeply, or both.
- **The cost includes the requirement to curtail.** Only asynchronous policies can skip a stage.
- **A gain can be a transfer.** Montague is scored against a fixed 1,750 cfs, so a deeper
  flow-target reduction helps NYC storage at Montague's expense. Report the share of
  synchronous policies that an asynchronous policy matches or betters in every objective, not
  only hypervolume.
- **A curtailment in the rule is not always a curtailment in water.** NYC reductions apply to
  the 800 MGD allocation while the historical demand series averages about 549 MGD. Report the
  volume saved beside the nominal reduction. The cost of synchrony should therefore depend on
  NYC demand, which E_test varies.
- **Rule curves are searched in both formulations**, so the cost is measured after the timing
  of the drought stages has been re-optimized.

## Positioning

A first search found no direct comparison of synchronous and asynchronous curtailment; a full
review is still needed before claiming novelty. Nearest work to distinguish:

- Cooperative stability of regional supply agreements (Gold et al., 2022).
- Lake Mead shortage policies searched with Borg and CRSS (Alexander, 2018).
- Equity against efficiency in transboundary reservoir operations (Zambezi, 2026).
- Zone-based hedging, where more complex rationing gave marginal gains (Pong reservoir, 2018).
  This is the main precedent for a small effect.

Implementation: `docs/notes/code_implementation/curtailment_formulations_plan.md`.
