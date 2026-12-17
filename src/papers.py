"""
papers.py - The publications this repository supports.

One pipeline, two papers. A paper is a reading of the shared outputs, never a
method setting: it names the scenario designs it reports, and it owns a folder
``papers/{key}/`` holding its manuscript, supporting information, figure plan
and rendered figures. Its figure sequence is ``src/figures/{key}.py``.

- ``ffmp_reoptimization``: re-optimization of the FFMP on the historical
  record, its trade-offs and its performance under deep uncertainty.
- ``scenario_design``: hazard filling against Monte Carlo sampling and the
  historical record as the search ensemble.

The active paper is selected by ``NYCOPT_PAPER``. It has no default: a figure
rendered for the wrong paper lands in the wrong folder under a valid name.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config

#: Environment variable naming the active paper.
PAPER_ENV = "NYCOPT_PAPER"

#: Figure tiers a paper keeps in its own folder.
PAPER_FIGURE_TIERS = ("main", "si")


@dataclass(frozen=True)
class Paper:
    """One publication drawn from the shared pipeline.

    Attributes:
        key: Folder name under ``papers/`` and value of ``NYCOPT_PAPER``.
        summary: One-line statement of what the paper reports.
        designs: Scenario designs whose results the paper reports
            (keys of ``src.scenario_designs.SCENARIO_DESIGNS``).
    """

    key: str
    summary: str
    designs: tuple[str, ...]

    @property
    def root(self) -> Path:
        """The paper's folder, ``papers/{key}/``."""
        return config.PAPERS_DIR / self.key

    def figure_dir(self, tier: str) -> Path:
        """The folder of one figure tier, ``papers/{key}/figures/{tier}/``.

        Args:
            tier: ``"main"`` (git-tracked) or ``"si"`` (machine-local).

        Returns:
            The directory, created if absent.

        Raises:
            ValueError: For a tier a paper does not hold.
        """
        if tier not in PAPER_FIGURE_TIERS:
            raise ValueError(f"unknown paper figure tier {tier!r}; expected "
                             f"one of {PAPER_FIGURE_TIERS}")
        p = self.root / "figures" / tier
        p.mkdir(parents=True, exist_ok=True)
        return p


PAPERS: dict[str, Paper] = {
    "ffmp_reoptimization": Paper(
        key="ffmp_reoptimization",
        summary="Re-optimization of the FFMP on the historical record: "
                "trade-offs, rule changes and performance under deep "
                "uncertainty.",
        designs=("historic",),
    ),
    "scenario_design": Paper(
        key="scenario_design",
        summary="Hazard filling against Monte Carlo sampling and the "
                "historical record as the search ensemble.",
        designs=("historic", "monte_carlo", "hazard_filling_stationary"),
    ),
}


def get_paper(key: Optional[str] = None) -> Paper:
    """Resolve a paper by key, or the active one from ``NYCOPT_PAPER``.

    Args:
        key: A key of :data:`PAPERS`; ``None`` reads ``NYCOPT_PAPER``.

    Returns:
        The registered paper.

    Raises:
        ValueError: When no key is given and ``NYCOPT_PAPER`` is unset, or
            the key is not registered.
    """
    name = key if key is not None else os.environ.get(PAPER_ENV, "").strip()
    if not name:
        raise ValueError(f"no paper selected: set {PAPER_ENV} to one of "
                         f"{sorted(PAPERS)}")
    if name not in PAPERS:
        raise ValueError(f"unknown paper {name!r}; expected one of "
                         f"{sorted(PAPERS)}")
    return PAPERS[name]
