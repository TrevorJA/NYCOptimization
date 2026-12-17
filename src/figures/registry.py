"""
registry.py - The figure registry machinery: specs, context, lookups.

Each paper (``src/papers.py``) has its own figure sequence, a tuple of
:class:`FigureSpec` in ``src/figures/{paper}.py``; tuple order is render
order. The builders in ``src/plotting/`` are shared, so a figure both papers
use is listed in both sequences. One driver renders them
(``scripts/main/figures.py``). Each spec names its tier, figure number,
manuscript section, data needs, and builder. Tiers:

- ``main``: the numbered main-text sequence (``papers/{paper}/figures/main/``,
  manuscript style, git-tracked).
- ``si``: supporting-information figures (``papers/{paper}/figures/si/``,
  manuscript style, machine-local and not tracked).
- ``exploratory``: internal diagnostics (``outputs/figures/_exploratory/...``,
  dense style, gitignored).

Builders receive ``(ctx, out_stub, table_dir)`` where ``ctx`` is a
:class:`FigureContext`; cube-backed builders taking
``(results, out_stub, table_dir)`` are adapted by :func:`legacy`. Exact
numbers go to companion CSVs under ``table_dir``, never into panel
annotations.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import config
from src.papers import Paper, get_paper

#: Valid tiers, in display order.
TIERS = ("main", "si", "exploratory")

#: Data needs produced by the re-evaluation on one E_test tag; a figure
#: without any of them is design support (``FigureContext.tables``).
TAG_BOUND_NEEDS = frozenset({"cube", "scorecard", "criteria_scorecard",
                             "factor_mapping", "regret_by_utilization",
                             "profile_cube"})


def default_reeval_tag() -> str:
    """The E_test re-eval tag figures render for when none is passed.

    ``NYCOPT_REEVAL_TAG`` wins; otherwise an explicitly set
    ``NYCOPT_REEVAL_ENSEMBLE_PRESET`` (an env file) gives the configured
    tag; otherwise the campaign E_test (``src.etest.campaign_reeval_preset``),
    never config's single-trace fallback preset, which no results figure
    can render from.
    """
    from src.etest import campaign_reeval_preset
    from src.reeval_core import reeval_tag as tag_of

    explicit = os.environ.get("NYCOPT_REEVAL_TAG", "").strip()
    if explicit:
        return explicit
    if os.environ.get("NYCOPT_REEVAL_ENSEMBLE_PRESET", "").strip():
        return tag_of(config.REEVAL_ENSEMBLE_SPEC)
    return campaign_reeval_preset()


class FigureContext:
    """Lazy accessors for everything figure builders consume.

    Cube-backed data (``results()``) loads on first use and raises a clear
    error when the raw per-SOW cubes are absent (they live on Anvil; local
    checkouts hold only scored CSVs) -- scorecard/table-only builders render
    locally without ever touching them.
    """

    def __init__(self, reeval_tag: Optional[str] = None,
                 slug: Optional[str] = None,
                 paper: Optional[Paper] = None):
        self.tag = reeval_tag or default_reeval_tag()
        self.slug = slug or self._resolve_slug()
        self._paper = paper
        self._results = None

    @property
    def paper(self) -> Paper:
        """The paper being rendered; ``NYCOPT_PAPER`` when none was passed.

        Resolved on first use, so a driver that reads only scored tables of
        one design builds a context without selecting a paper.
        """
        if self._paper is None:
            self._paper = get_paper()
        return self._paper

    def _resolve_slug(self) -> str:
        """The campaign slug for this tag, non-fatally.

        A render pass must survive a machine that holds no campaign outputs
        for the tag: every figure then SKIPs with its own message naming what
        it needs, which is far more useful than the whole pass dying while
        constructing the context.
        """
        import sys

        try:
            return config.results_slug(self.tag)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[figures] {exc}", file=sys.stderr)
            return config.CAMPAIGN_RESULTS_SLUG

    def results(self) -> dict:
        """The paper's designs: re-eval cube + scorecard (+ incumbent) each."""
        if self._results is None:
            from src import results_data as rd
            from src.plotting.style import DESIGN_ORDER
            designs = [d for d in DESIGN_ORDER if d in self.paper.designs]
            try:
                self._results = rd.load_design_results(self.tag, slug=self.slug,
                                                       designs=designs)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"raw re-eval cubes for tag '{self.tag}' are not on this "
                    f"machine (they are Anvil-side); run this figure's compute "
                    f"stage there, or render only table-backed figures here. "
                    f"Missing: {exc}"
                ) from exc
        return self._results

    def comparison_dir(self) -> Path:
        """The cross-design table root for this slug + tag."""
        return config.OUTPUTS_DIR / "comparison" / self.slug / self.tag

    def tables(self, kind: str, needs: frozenset = frozenset()) -> Path:
        """The companion-CSV dir for one figure kind (created).

        A figure whose ``needs`` include a re-evaluation product files under
        ``comparison/{slug}/{tag}/``; one that reads only staged ensembles,
        search sets or calibration tables is design support and files under
        ``comparison/{slug}/design/``, independent of any re-evaluation tag.
        """
        if needs & TAG_BOUND_NEEDS:
            root = self.comparison_dir()
        else:
            root = config.OUTPUTS_DIR / "comparison" / self.slug / "design"
        p = root / "figure_tables" / kind
        p.mkdir(parents=True, exist_ok=True)
        return p


@dataclass(frozen=True)
class FigureSpec:
    """One figure's identity in the sequence.

    Attributes:
        name: Stable slug (output stem for si/exploratory tiers).
        builder: ``(ctx, out_stub, table_dir) -> dict | list | None``.
        tier: ``"main" | "si" | "exploratory"``.
        number: Main-text/SI figure number (None when not yet placed in
            the sequence, and for exploratory figures).
        section: Manuscript anchor, e.g. ``"4.3"`` ("" if none).
        kind: Companion-table subdir under ``figure_tables/``.
        needs: Data requirements, subset of
            {"cube", "scorecard", "figure_tables", "ensemble", "refset",
            "fdc_cache", "factor_mapping", "demand_calibration",
            "demand_utilization", "demand_realized", "regret_by_utilization",
            "profile_cube", "rasterizer"}
            -- drives skip-with-message (``scripts/main/figures.py``).
            ``rasterizer`` is a headless Chromium for SVG-native figures.
        caption: One-line description for ``--list``.
        per_focal: The figure is parameterized by the FOCAL criterion, so its
            stem carries the criterion key and renders under different
            ``NYCOPT_FOCAL_CRITERION`` values coexist rather than overwrite
            (the guarantee stated in ``src.satisficing_criteria``).
        per_policy: The figure profiles ONE policy selected by
            ``NYCOPT_PROFILE_POLICY`` (``src.plotting.policy_profile``), so
            its stem carries the policy key and profiles of different
            policies coexist.
    """

    name: str
    builder: Callable
    tier: str
    number: Optional[int]
    section: str
    kind: str
    needs: frozenset = field(default_factory=frozenset)
    caption: str = ""
    per_focal: bool = False
    per_policy: bool = False

    @property
    def stem(self) -> str:
        """Output filename stem: number prefix, name, focal key.

        This is the ONE place an output filename is decided -- builders are
        handed the resulting stub and must save to it verbatim, so what
        ``figures.py`` reports and what lands on disk cannot drift apart.
        """
        if self.tier == "main" and self.number is not None:
            stem = f"fig{self.number:02d}_{self.name}"
        elif self.tier == "si" and self.number is not None:
            stem = f"figS{self.number:02d}_{self.name}"
        else:
            stem = self.name
        if self.per_focal:
            from src.satisficing_criteria import focal_criterion
            stem = f"{stem}_{focal_criterion().key}"
        if self.per_policy:
            from src.plotting.policy_profile import profile_target
            stem = f"{stem}_{profile_target()['key']}"
        return stem

    def out_dir(self, paper: Paper) -> Path:
        """The output directory of this figure for one paper (created).

        Args:
            paper: The paper being rendered; main and SI figures go to its
                folder, exploratory figures to the shared outputs tree.
        """
        if self.tier in ("main", "si"):
            return paper.figure_dir(self.tier)
        p = config.FIG_EXPLORATORY_DIR / "comparison" / "figures" / self.kind
        p.mkdir(parents=True, exist_ok=True)
        return p


def legacy(builder: Callable) -> Callable:
    """Adapt a cube-backed builder ``(results, out_stub, table_dir)`` to the
    ``(ctx, out_stub, table_dir)`` signature.

    Only the first argument is adapted; ``out_stub`` passes through unchanged
    so the builder saves under the spec's stem.
    """
    def _run(ctx: FigureContext, out_stub: Path, table_dir: Path):
        return builder(ctx.results(), out_stub, table_dir)
    _run.__doc__ = builder.__doc__
    _run.__name__ = getattr(builder, "__name__", "legacy_builder")
    return _run


def lazy(module: str, attr: str, adapt: bool = False) -> Callable:
    """Import a builder at call time (keeps sequence imports light)."""
    def _run(ctx, out_stub, table_dir):
        fn = getattr(importlib.import_module(module), attr)
        fn = legacy(fn) if adapt else fn
        return fn(ctx, out_stub, table_dir)
    _run.__name__ = attr
    return _run


def sequence(paper: Paper) -> tuple[FigureSpec, ...]:
    """A paper's figure sequence, ``src.figures.{paper.key}.FIGURES``."""
    return importlib.import_module(f"src.figures.{paper.key}").FIGURES


def by_tier(paper: Paper, tier: str) -> tuple[FigureSpec, ...]:
    """A paper's sequence restricted to one tier, in render order."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    return tuple(s for s in sequence(paper) if s.tier == tier)


def by_name(paper: Paper, name: str) -> FigureSpec:
    """Look up a spec of one paper by its slug or its numbered stem."""
    for s in sequence(paper):
        if name in (s.name, s.stem):
            return s
    raise KeyError(f"unknown figure '{name}' in paper '{paper.key}'; "
                   f"see --list")


def by_kind(paper: Paper, kind: str) -> tuple[FigureSpec, ...]:
    """Every spec of one companion-table kind in a paper, in render order."""
    return tuple(s for s in sequence(paper) if s.kind == kind)
