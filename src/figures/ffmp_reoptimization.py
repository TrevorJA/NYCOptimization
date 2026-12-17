"""
ffmp_reoptimization.py - Figure sequence of the FFMP re-optimization paper.

Re-optimization of the FFMP on the historical record
(``papers/ffmp_reoptimization/``). Tuple order is render order. The sequence
is not settled: only the two setup figures shared with the scenario-design
paper are registered, unnumbered. Add a spec here when a figure is adopted;
the builders in ``src/plotting/`` are shared between the papers.
"""

from __future__ import annotations

from src.figures.registry import FigureSpec, lazy

FIGURES: tuple[FigureSpec, ...] = (
    FigureSpec(
        name="network_schematic",
        builder=lazy("src.plotting.network_schematic",
                     "build_network_schematic"),
        tier="main", number=None, section="",
        kind="network_schematic", needs=frozenset({"rasterizer"}),
        caption="Schematic of the Pywr-DRB components the re-optimization "
                "acts on: NYC reservoirs, diversions, flow-target and "
                "flood gauges (SVG + PNG).",
    ),
    FigureSpec(
        name="forcing_space",
        builder=lazy("src.plotting.forcing_figure", "build_forcing_space"),
        tier="main", number=None, section="",
        kind="forcing_space", needs=frozenset({"ensemble", "fdc_cache"}),
        caption="Construction of the deeply uncertain forcing space "
                "(harmonic model, CMIP6 fits, sampled box, flow duration "
                "curves).",
    ),
)
