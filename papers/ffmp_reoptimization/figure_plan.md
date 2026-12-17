# Figure sequence plan: FFMP re-optimization paper

The planned main-text figure sequence. For each figure: the panels, the data shown, and the purpose of the figure in the manuscript narrative. A figure without a clear purpose does not earn its spot. Maximum 12 figures, ideally closer to 10.

The scenario-design paper's sequence is `../scenario_design/figure_plan.md`; the figures the two papers share are noted in `../README.md`. This is a working plan: the sequence, the results figures in particular, is not settled.

## Reading this plan

**Status labels.**
- *Rendered*: a file exists and is embedded below. Every rendered results figure (ensemble composition onward) was produced before 2026-11-04 from superseded sets and carries retired labels ("Probabilistic Sampling", N = 100, 200 SOWs). They show layout only; no number in them is a finding.
- *Deck draft*: the image exists only inside a rough-draft deck (`docs/presentations/NYCOptimization_figure_sequence_rough_draft_{HF,HIST}.pptx`); the slide is cited.
- *Builder*: a plotting function exists in `src/plotting/` but nothing is rendered.
- *New*: nothing exists.

**Pattern in the literature** (figure captions read from the Zotero PDFs; SI contents not checked). Comparable WRR/EMS/AWR papers run 8 to 10 figures, of which 2 to 4 are conceptual. The usual order is system, design schematic, ensemble characterization, parallel-axis trade-offs, out-of-sample robustness, selected policies (decision variables, then trajectories), scenario discovery. Method-comparison papers (Trindade et al. 2017; Cohen et al. 2021; Zaniolo et al. 2023) put their weight on the robustness comparison and one figure on how the resulting policies differ. System papers with an incumbent rule (Giuliani et al. 2014; Quinn et al. 2019; Herman et al. 2014) put theirs on the incumbent, the selected policies' rules and trajectories, and scenario discovery. None shows MOEA convergence in the main text.

---

## Sequence

Working narrative (an assumption to confirm): the FFMP's negotiated constants can be re-tuned on the historical record to improve outcomes for several parties at once (5 to 7), and the paper then tests whether those gains hold under deep uncertainty (8 to 10). Results figures are split evenly: three on operations, three on robustness. A small set of named policies introduced in Figure 5 is carried through Figures 6 to 10.

### Figure 1. DRB system

<img src="../scenario_design/figures/main/fig01_network_schematic.png" width="330">

- **Panels.** The network schematic. Optionally a basin map beside it (the Pywr-DRB map of Hamilton et al. 2024, Fig. 1, is the template).
- **Data.** Model topology.
- **Purpose.** Orients the reader to the reservoirs, the diversions, and the gauges where objectives are computed.
- **Status.** Rendered (schematic). Map panel is new.

### Figure 2. FFMP operating rules and decision levers

<img src="../../outputs/figures/historic/ffmp_obj8/policy_inspection/rules_baseline.png" width="420">

- **Panels.** (a) Storage-zone boundaries, (b) spill-mitigation releases, (c) diversion curtailments, (d) flow-target curtailments, (e) minimum daily release. Panels (a) to (d) are each tagged with their decision-variable group, count and bounds; (e) is fixed at the FFMP schedules and is not a decision-variable group.
- **Data.** The default FFMP decision vector and the search bounds.
- **Purpose.** Explains the incumbent policy and shows that the decision space is a bounded perturbation of negotiated rules. A full figure here; half a figure in the scenario-design paper. Templates: Kolesar and Serio (2011, Figs. 4 and 5); Quinn et al. (2019, Fig. 2).
- **Status.** Rendered (local only). Tags and bounds not yet drawn.

### Figure 3. Experimental overview

- **Panels.** Historical record to search to the re-evaluation ensemble to satisficing and regret: panels (a), (c), (d), (e) of the scenario-design paper's diagram, without the three-design panel and the selection step.
- **Data.** Schematic.
- **Purpose.** Shows the two stages of the paper: optimize on the record, then test under deep uncertainty.
- **Status.** New as a HIST-only cut. The three-design diagram is HIST deck slide 3.

### Figure 4. Deeply uncertain forcing space

<img src="../scenario_design/figures/main/fig03_forcing_space.png" width="480">

- **Panels, data, status.** As Figure 4 of the scenario-design paper, including the open utilization panel.
- **Purpose.** Here it also carries the contrast with the search data: panel (d) places the historical record inside the envelope the policies are tested against.

### Figure 5. Pareto-approximate set against current FFMP

- **Panels.** (a) Parallel axes over the eight objectives: the full set in grey, the subset that dominates current FFMP in blue, FFMP in red. (b) The same axes with the named policies highlighted (one balanced policy that dominates FFMP and two contrasting policies).
- **Data.** Historical-record objective values of the HIST reference set and of the default FFMP policy.
- **Purpose.** Answers whether improvements exist within the FFMP structure and how the objectives trade off, and introduces the policies followed through the rest of the paper. Templates: Giuliani et al. (2014, Fig. 6); Quinn et al. (2019, Fig. 4).
- **Status.** Deck draft (HIST deck slides 5 to 7); builders `front_overview.plot_baseline_dominance` and `plot_selected_policies`.

### Figure 6. Which rules change

- **Panels.** (a) Bound-normalized ranges of the 32 decision variables: the full set as grey bars, the FFMP-dominating subset in colour, FFMP marked, grouped by rule family. (b) The balanced policy's rules against FFMP in the Figure 2 layout.
- **Data.** Decision vectors of the HIST reference set.
- **Purpose.** Identifies the levers that deliver the improvement and those the objectives leave unconstrained, which is the result a Decree party would read first. Templates: Herman et al. (2014, Fig. 10); Giuliani et al. (2014, Fig. 10).
- **Status.** (a) Builder (`dv_ranges.plot_dv_ranges`). (b) Deck draft (HIST deck slide 8).

### Figure 7. Dynamics in the drought of record

- **Panels.** 1961 to 1967 for FFMP and the named policies: (a) NYC aggregate storage, (b) NYC diversion and shortage, (c) Montague flow and target. Optional second column for a high-flow period if the flood trade-off is part of the story.
- **Data.** Full-model simulations of the selected policies on the historical record.
- **Purpose.** Shows the mechanism behind Figures 5 and 6 in the event that defines the system: earlier and deeper curtailment holds storage above zero. Templates: Kolesar and Serio (2011, Fig. 7); Giuliani et al. (2014, Fig. 9).
- **Status.** Deck draft (HIST deck slide 9); builder `policy_dynamics.plot_policy_dynamics`.

### Figure 8. Robustness of the re-optimized set

- **Panels.** The scenario-design paper's Figure 7 layout with one set: policies sorted by E_test satisficing fraction under each of the four criterion sets, current FFMP as the reference line, the FFMP-dominating subset and the named policies marked.
- **Data.** Criteria scorecards of the HIST set and of FFMP on the 500-SOW re-evaluation.
- **Purpose.** First robustness question: whether policies that improve on FFMP over the record are also more robust than FFMP, and whether dominating FFMP on the record predicts it. Template: the history-against-stochastic re-evaluation of Giuliani et al. (2014, Fig. 7).
- **Status.** Builder (`criteria_robustness.fig_criteria_robustness`; a stale three-design render is embedded at Figure 7 of the scenario-design plan).

### Figure 9. Regret and gain against current FFMP

- **Panels.** (a) All-parties robustness against regret frequency relative to FFMP, one point per policy (the scenario-design paper's Figure 8 layout). (b) Per objective, in natural units: tail regret and mean gain against FFMP in the same SOW, for the named policies.
- **Data.** Regret tables from the HIST and FFMP re-evaluation cubes.
- **Purpose.** Second robustness question: which party gains and which pays when the rules change, measured in the same future.
- **Status.** Builder (`regret_headline.fig_regret_vs_incumbent`, `regret_summary.plot_regret_decomposition`).

### Figure 10. Where the gains hold

- **Panels.** Pass/fail of the all-parties criteria over (volume multiplier, utilization) and (volume multiplier, seasonal amplitude), for FFMP and for the balanced policy, with fitted surfaces.
- **Data.** Per-SOW labels from the two cubes and the E_test forcing factors.
- **Purpose.** Third robustness question: the futures in which the re-optimized rules still satisfy every party and those in which neither policy does. It closes the paper on the limit of a historically optimized policy, which is the opening of the scenario-design paper. Templates: Herman et al. (2014, Fig. 7); Hadjimichael et al. (2020, Fig. 7).
- **Status.** Builder (`policy_profile` failure maps, `factor_map_surfaces`).

### Not in the sequence

- Candidates if a slot opens: pairwise trade-off scatters in natural units (`tradeoff_scatter.plot_key_tradeoffs`); current FFMP's performance over the full record; each policy's historical objective value against its E_test distribution (Quinn et al. 2017, Fig. 5).
- Supporting information: search convergence, the additional policies' rules and dynamics, the 2002 drought, threshold and tolerance sweeps.
