# Figure sequence plan: scenario-design paper

The planned main-text figure sequence. For each figure: the panels, the data shown, and the purpose of the figure in the manuscript narrative. A figure without a clear purpose does not earn its spot. Maximum 12 figures, ideally closer to 10.

The FFMP re-optimization paper's sequence is `../ffmp_reoptimization/figure_plan.md`; the figures the two papers share are noted in `../README.md`. This is a working plan: the sequence, the results figures in particular, is not settled.

## Reading this plan

**Status labels.**
- *Rendered*: a file exists and is embedded below. Every rendered results figure (ensemble composition onward) was produced before 2026-11-04 from superseded sets and carries retired labels ("Probabilistic Sampling", N = 100, 200 SOWs). They show layout only; no number in them is a finding.
- *Deck draft*: the image exists only inside a rough-draft deck (`docs/presentations/NYCOptimization_figure_sequence_rough_draft_{HF,HIST}.pptx`); the slide is cited.
- *Builder*: a plotting function exists in `src/plotting/` but nothing is rendered.
- *New*: nothing exists.

**Pattern in the literature** (figure captions read from the Zotero PDFs; SI contents not checked). Comparable WRR/EMS/AWR papers run 8 to 10 figures, of which 2 to 4 are conceptual. The usual order is system, design schematic, ensemble characterization, parallel-axis trade-offs, out-of-sample robustness, selected policies (decision variables, then trajectories), scenario discovery. Method-comparison papers (Trindade et al. 2017; Cohen et al. 2021; Zaniolo et al. 2023) put their weight on the robustness comparison and one figure on how the resulting policies differ. System papers with an incumbent rule (Giuliani et al. 2014; Quinn et al. 2019; Herman et al. 2014) put theirs on the incumbent, the selected policies' rules and trajectories, and scenario discovery. None shows MOEA convergence in the main text.

---

## Sequence

Narrative: the search ensemble is a design choice (1); the system and the experiment (2 to 4); the designs differ as intended (5); each finds trade-offs and improvements on its own ensemble (6); on a common held-out ensemble the designs differ in robustness (7), in regret against current operations (8), in where they succeed (9), and in the rules they produce (10).

### Figure 1. Motivation for hazard filling

- **Panels.** (a) A two-axis hazard space (one drought axis, one flood axis) with the generator's density as contours and an i.i.d. sample on top: members cluster in the common centre and the severe corners are nearly empty. (b) The same space with a hazard-filling sample: members spread over the full range. (c) Policy performance against hazard severity for a few policies: they are indistinguishable in benign conditions and separate in severe ones, so the members that discriminate between policies are the ones (a) rarely contains.
- **Data.** Schematic. Panels (a, b) may be drawn from the real candidate pool and selections on two axes; (c) stays conceptual.
- **Purpose.** States the hypothesis before any method detail: an i.i.d. search ensemble spends most of its evaluations where policies do not differ. Must stay conceptual so it does not duplicate Figure 3f (how members are selected) or Figure 5 (what was realized). Template: the side-by-side sampling schemes of Trindade et al. (2017, Fig. 2).
- **Status.** New. HF deck slide 2 is a title-only placeholder.

### Figure 2. DRB system and FFMP operating rules

<img src="figures/main/fig01_network_schematic.png" width="330"> <img src="../../outputs/figures/historic/ffmp_obj8/policy_inspection/rules_baseline.png" width="400">

- **Panels.** Left: network schematic of the NYC reservoirs, diversions, the Montague and Trenton flow-target gauges and the flood-stage gauges. Right: the current FFMP rules in five panels: (a) storage-zone boundaries, (b) spill-mitigation releases, (c) diversion curtailments, (d) flow-target curtailments, (e) minimum daily release. Panels (a) to (d) are each tagged with their decision-variable group and count (Table 3); (e) is fixed at the FFMP schedules and is not a decision-variable group.
- **Data.** Model topology; the default FFMP decision vector rendered as rules.
- **Purpose.** Orients the reader to where objectives are computed and what the 32 decision variables move. The right panel can move to the FFMP re-optimization paper, which leaves the schematic alone here.
- **Status.** Rendered, both halves (the rules file is under `outputs/`, local only). Decision-variable tags not yet drawn.

### Figure 3. Experimental overview

<img src="figures/main/methods_diagram/methods_diagram_draft.png" width="520">

- **Panels.** (a) Streamflow sources, (b) the three search ensembles in hazard space, (c) search, (d) re-evaluation ensemble, (e) satisficing and regret, (f) the hazard-filling selection step.
- **Data.** Schematic.
- **Purpose.** The one figure every Methodology subsection points to; shows that only panel (b) varies between designs.
- **Status.** Rendered, stale: the embedded file is sketch v5 (labels "PS", 100 × 10 yr, 1,000 states). The current version (MC, 300 × 10 yr, 500 SOWs × 25 × 50 yr) is HIST deck slide 3.

### Figure 4. Deeply uncertain forcing space

<img src="figures/main/fig03_forcing_space.png" width="480">

- **Panels.** (a) Harmonic decomposition of the best-fitting CMIP6 monthly change-factor profile, (b) the sampled box over volume multiplier and seasonal amplitude with the CMIP6 fits, (c) monthly change-factor envelope of E_test against the CMIP6 fits, (d) flow duration curves of E_test against the historical record.
- **Data.** Change factors of the 27 mid-century (2020 to 2059) CMIP6 projections, the 500 E_test Latin hypercube points, E_test and historical NYC inflows.
- **Purpose.** Shows what the held-out ensemble spans and that it is wider than both the record and the mid-century CMIP6 projections.
- **Status.** Rendered for the mid-century box; panel (d) is provisional until E_test is rebuilt (`../ffmp_reoptimization/TODO.md`, S1); polish pending. Open: the fourth factor (NYC entitlement utilization) is not shown. Adding one panel with the (volume, utilization) plane would cover it, since Figure 9 can use that axis.

### Figure 5. Realized composition of the search ensembles

<img src="figures/main/fig04_ensemble_composition.png" width="500">

- **Panels.** (a) MC and (b) HF members in three hazard axes over the candidate pool's density, with the historical record's 10-yr windows marked; (c to h) marginal densities of the six selection axes for MC, HF and the pool.
- **Data.** Hazard images of the candidate pool, the MC and HF search ensembles (N = 300), and the historical windows.
- **Purpose.** Method verification: the selector fills the space and MC reproduces the pool. It is the evidence base for reading any design effect, never a comparison result.
- **Status.** Rendered, stale (N and labels). Open: 3-D or 2-D scatter, the flood axis, the floor shadow.

### Figure 6. Pareto-approximate sets per design

<img src="figures/main/fig05_pareto_set_parallel_axes.png" width="500">

- **Panels.** One parallel-axis panel per design, eight objectives each, lines coloured by one objective, with the current FFMP policy evaluated on that design's own ensemble. To add: the subset that dominates FFMP drawn separately.
- **Data.** Search-time objective values of each design's merged reference set and its step-06 baseline.
- **Purpose.** RQ1, first part: the trade-off structure, and that every search finds policies that improve on FFMP in its own ensemble. Values are not comparable across panels.
- **Status.** Rendered, stale.

### Figure 7. Robustness rankings by criterion set

<img src="figures/main/fig06_criteria_robustness.png" width="480">

- **Panels.** Four panels, one per criterion set (NYC supply security, downstream flow targets, flood exposure, all-parties compromise). Each shows every design's policies sorted by E_test satisficing fraction, the current FFMP policy as a reference line, and the criteria in a side box. To add: each seed as a thin line under the merged curve, so the design gap reads against seed variability.
- **Data.** Criteria scorecards from the 500-SOW re-evaluation cubes.
- **Purpose.** RQ2 headline: whether hazard filling changes robustness, and for which party. Template: the rank-ordered robustness by design of Trindade et al. (2017, Fig. 5).
- **Status.** Rendered, stale. Annotations sit below the 12 pt floor.

### Figure 8. Robustness against regret

<img src="figures/main/fig07_regret_vs_incumbent.png" width="480">

- **Panels.** Every re-evaluated policy as a point: all-parties robustness (x) against regret frequency relative to current FFMP (y), coloured by design, with marginal densities and each design's best policy marked.
- **Data.** Criteria scorecards and the regret tables.
- **Purpose.** RQ1 headline and the central hypothesis on one plane: whether robustness is gained without paying for it in regret against current operations.
- **Status.** Rendered, stale.

### Figure 9. Where in the deeply uncertain space the designs differ

<img src="figures/main/fig08_robustness_regret_surfaces.png" width="560">

- **Panels.** Top row: probability that a SOW meets all criteria over volume multiplier and seasonal amplitude, for each design's most robust policy and for current FFMP. Bottom row: regret against FFMP over the same plane.
- **Data.** Per-SOW pass/fail and regret labels with boosted-tree surfaces fitted over the forcing factors.
- **Purpose.** Locates the design effect: which futures the HF policies gain and which no policy attains. Template: the factor maps of Quinn et al. (2018, Figs. 7 to 9).
- **Status.** Rendered, stale. The bottom row is uniform at the adopted tolerance. Replace it with the per-SOW share of each design's whole front that stays low-regret (`regret_exposure`, the registry's recommended slot-9 candidate), which settles the open slot 9 inside this figure. Consider utilization as the second axis.

### Figure 10. What the designs' policies do differently

- **Panels.** (a) Bound-normalized ranges of the 32 decision variables for each design's robust subset, grouped by rule family, with current FFMP marked. (b) The rules of each design's most robust policy against FFMP, in the Figure 2 layout.
- **Data.** Decision vectors of the re-evaluated sets.
- **Purpose.** Turns the design effect into an operational statement: which rules a hazard-filled search moves that an i.i.d. or historical search does not. The operational content of RQ1 is carried in full by the FFMP re-optimization paper; here it is a design contrast. Templates: Cohen et al. (2021, Figs. 8 and 9); Trindade et al. (2017, Fig. 7).
- **Status.** Builder (`dv_ranges.plot_dv_ranges`, `policy_rules_compact.plot_policy_rules_grid`).

### Not in the sequence

- Candidates if a slot opens: hazard metrics illustrated on example realizations (`hazard_examples`, builder); the search-design × evaluation-ensemble transfer matrix (`transfer_evaluation_figures.py`); selected-policy dynamics in the drought of record.
- Supporting information: search convergence, generator validation, satisficing-threshold and tolerance sweeps, the demand-utilization figures.
