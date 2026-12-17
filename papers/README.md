# papers/

One pipeline, two papers. Both use the same objectives, MM Borg configuration and
re-evaluation ensemble, and share the `ffmp_async` search of the `historic` design.
They differ in the scenario designs and formulations they report and in what they
examine.
The registry is `src/papers.py`.

| | `ffmp_reoptimization/` | `scenario_design/` |
|---|---|---|
| Focus | NYC operations: the cost of reducing the NYC diversion and the Montague flow target together at every drought stage, against independent phased reductions (`ffmp_reoptimization/scope.md`) | The hazard-filling design of the search ensemble: robustness and regret relative to the Monte Carlo and historical designs |
| Target venue | Journal of Water Resources Planning and Management | Water Resources Research |
| Scenario designs reported | `historic` | `historic`, `monte_carlo`, `hazard_filling_stationary` |
| Formulations reported | `ffmp_async`, `ffmp_sync` | `ffmp_async` |
| Outputs read | `outputs/historic/`, `outputs/baseline/` | `outputs/{historic,monte_carlo,hazard_filling_stationary}/`, `outputs/baseline/`, `outputs/comparison/` |
| Workflow steps | `00`, `01`, `05`–`11` for `historic`, then `13`–`14` | `00`–`14` |
| Method notes | `docs/notes/methods/` | `docs/notes/methods/` and `docs/notes/methods/scenario_design/` |
| Figure sequence | `src/figures/ffmp_reoptimization.py` | `src/figures/scenario_design.py` |
| Open items | `ffmp_reoptimization/TODO.md` (R, and the items both papers need, S) | `scenario_design/TODO.md` (D) |

## Layout of a paper folder

```
{paper}/
├── scope.md                # contribution and questions (ffmp_reoptimization only)
├── TODO.md                 # open items; shared ones sit in ffmp_reoptimization/
├── manuscript.md
├── supporting_information.md
├── figure_plan.md          # working plan of the main-text sequence
└── figures/
    ├── main/               # main-text figures, git-tracked
    └── si/                 # SI figures, machine-local (gitignored)
```

`ffmp_reoptimization/manuscript.md` and `supporting_information.md` are empty
placeholders. The draft in `scenario_design/` was written when the project was
one paper, so it still carries material that belongs to the other.

## Shared between the papers

- **Outputs.** `outputs/` is organized by scenario design and run configuration,
  never by paper. The `historic` search, its re-evaluation and the current-FFMP
  baseline cube are produced once and read by both.
- **Methods.** `docs/notes/methods/`, `docs/terminology.md`, `docs/acronyms.md`.
- **Figure builders.** `src/plotting/` is shared. A figure both papers use is
  listed in both sequences and rendered into each paper's folder.

## Figures

Neither figure sequence is settled, the results figures least of all. Each
`figure_plan.md` is a working plan, and the numbers in
`src/figures/scenario_design.py` are provisional. The setup figures (system
schematic, experimental overview, forcing space) appear in both plans.

Render one paper's sequence with `NYCOPT_PAPER` set (there is no default):

```bash
NYCOPT_PAPER=scenario_design python -m scripts.main.figures --list
NYCOPT_PAPER=scenario_design python -m scripts.main.figures --tier main
sbatch --export=ALL,NYCOPT_PAPER=scenario_design workflow/13_main_figures.sh
```

A cube-backed figure loads only the designs of the paper being rendered. Per-run
and exploratory figures stay under `outputs/figures/`.
