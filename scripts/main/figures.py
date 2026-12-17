"""figures.py - Render one paper's figure sequence from the registry.

The one entrypoint for every figure tier (``src/figures/registry.py``). The
paper comes from ``NYCOPT_PAPER`` (``src/papers.py``); its sequence is
``src/figures/{paper}.py``:

    python -m scripts.main.figures --list         # every paper when unset
    NYCOPT_PAPER=scenario_design python -m scripts.main.figures --tier main
    NYCOPT_PAPER=scenario_design python -m scripts.main.figures --figure regret_vs_incumbent

Tiers route themselves: main -> ``papers/{paper}/figures/main/`` (manuscript
style, tracked), si -> ``papers/{paper}/figures/si/`` (manuscript style,
machine-local), exploratory -> ``outputs/figures/_exploratory/`` (dense
style). Cube-backed figures load the paper's own designs only. Every tier
renders PNG only during iteration; vector formats come from
``style.MANUSCRIPT_FIGURE_FORMATS`` at the manuscript-final pass. A figure whose data
needs are not present on this machine is SKIPPED with a message naming the
missing need (raw cubes are Anvil-side; scored CSVs and figure tables are
synced), so a local render pass completes with whatever is renderable.

Identity comes from the environment (repo rule -- no CLI value flags):
``NYCOPT_PAPER`` (required to render), ``NYCOPT_REEVAL_TAG`` (default: the
configured E_test tag),
``NYCOPT_RESULTS_SLUG`` (default ``ffmp_async_obj8``), ``NYCOPT_FOCAL_CRITERION``.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
from src.figures.registry import (TIERS, FigureContext, FigureSpec,  # noqa: E402
                                  by_kind, by_name, by_tier, sequence)
from src.papers import PAPER_ENV, PAPERS, Paper, get_paper  # noqa: E402
from src.plotting import style  # noqa: E402


def _need_available(need: str, ctx: FigureContext) -> bool:
    """Probe one data need on this machine (cheap existence checks only)."""
    designs = ctx.paper.designs
    reeval = lambda d: (config.OUTPUTS_DIR / d / ctx.slug / "reeval" / ctx.tag)  # noqa: E731
    if need == "cube":
        return all(any((reeval(d) / f).exists()
                       for f in ("reeval_raw.parquet", "reeval_raw.csv.gz"))
                   for d in designs)
    if need == "scorecard":
        return all((reeval(d) / "robustness_scorecard.csv").exists()
                   for d in designs)
    if need == "criteria_scorecard":
        return all((reeval(d) / "robustness_scorecard_criteria.csv").exists()
                   for d in designs)
    if need == "figure_tables":
        return ctx.comparison_dir().is_dir()
    if need == "ensemble":
        return (config.STAGED_ENSEMBLE_DIR / ctx.tag).is_dir()
    if need == "hazard_images":
        from src.plotting.ensemble_composition import required_hazard_images
        return all(p.exists() for p in required_hazard_images())
    if need == "refset":
        return all(any((config.OUTPUTS_DIR / d / ctx.slug / "sets").glob("*.set"))
                   for d in designs
                   if (config.OUTPUTS_DIR / d / ctx.slug / "sets").is_dir())
    if need == "fdc_cache":
        from scripts.main.forcing_fdc_cache import DEFAULT_CACHE
        return DEFAULT_CACHE.is_file()
    if need == "factor_mapping":
        from src.factor_mapping import artifact_dirname
        return (ctx.comparison_dir() / artifact_dirname()).is_dir()
    if need == "demand_calibration":
        from src.demand_utilization import CALIBRATION_CSV, REFERENCE_SERIES_CSV
        return Path(CALIBRATION_CSV).is_file() and Path(REFERENCE_SERIES_CSV).is_file()
    if need == "demand_utilization":
        npz = config.STAGED_ENSEMBLE_DIR / ctx.tag / "forcing_profiles.npz"
        if not npz.is_file():
            return False
        import numpy as np
        with np.load(npz, allow_pickle=True) as z:
            return "demand_utilization" in z.files
    if need == "demand_realized":
        return (config.STAGED_ENSEMBLE_DIR / ctx.tag
                / "demand_utilization_realized_by_sow.csv").is_file()
    if need == "regret_by_utilization":
        return (ctx.comparison_dir() / "design_regret_by_utilization.csv").is_file()
    if need == "profile_cube":
        from src.plotting.policy_profile import target_available
        return target_available(ctx.tag, ctx.slug)
    if need == "rasterizer":
        from src.plotting.network_schematic import find_chromium
        return find_chromium() is not None
    return True


def _render(spec: FigureSpec, ctx: FigureContext) -> bool:
    """Render one figure; returns True on success."""
    missing = [n for n in sorted(spec.needs) if not _need_available(n, ctx)]
    if missing:
        print(f"[figures] SKIP {spec.stem}: missing {', '.join(missing)} "
              f"(tag={ctx.tag})")
        return False

    # PNG only during iteration rounds on every tier; the vector copies come
    # from style.MANUSCRIPT_FIGURE_FORMATS at the manuscript-final pass.
    style.apply_style()
    style.FIGURE_FORMATS = ("png",)

    out_stub = spec.out_dir(ctx.paper) / spec.stem
    table_dir = ctx.tables(spec.kind, spec.needs)
    if "factor_mapping" in spec.needs:
        # A non-default classifier family (NYCOPT_FM_MODEL=logit) renders
        # beside the boosted-tree figure, never over it: suffixed stem, and
        # its companion tables in their own subdirectory.
        from src.factor_mapping import model_suffix
        suffix = model_suffix()
        if suffix:
            out_stub = spec.out_dir(ctx.paper) / f"{spec.stem}{suffix}"
            table_dir = table_dir / suffix.lstrip("_")
            table_dir.mkdir(parents=True, exist_ok=True)
    print(f"[figures] building {out_stub.name} ({spec.tier}, "
          f"section {spec.section})")
    try:
        spec.builder(ctx, out_stub, table_dir)
    except Exception:  # noqa: BLE001 - one bad figure must not kill the pass
        print(f"[figures] FAILED {spec.stem}:")
        traceback.print_exc()
        return False

    # Report the file that EXISTS, never the one we asked for: a builder that
    # saves somewhere other than its stub would otherwise be reported as a
    # success at a path holding no figure.
    written = Path(f"{out_stub}.png")
    if not written.is_file():
        print(f"[figures] FAILED {spec.stem}: builder wrote no "
              f"'{written.name}' -- it must save to the stub it is given.")
        return False
    print(f"[figures]   -> {written}")
    return True


def _list(paper: Paper) -> None:
    """Print one paper's sequence, tier by tier."""
    print(f"\npaper: {paper.key}   designs: {', '.join(paper.designs)}")
    for tier in TIERS:
        specs = by_tier(paper, tier)
        if not specs:
            continue
        print(f"  {tier}:")
        for s in specs:
            sec = f"§{s.section}" if s.section else ""
            print(f"    {s.stem:32s} {sec:6s} {s.caption}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--figure", action="append",
                   help="render one figure by name or stem, or every figure "
                        "of a companion-table kind (repeatable)")
    p.add_argument("--tier", choices=TIERS,
                   help="render every figure of one tier")
    p.add_argument("--list", action="store_true",
                   help="list the sequence and exit")
    args = p.parse_args(argv)

    active = os.environ.get(PAPER_ENV, "").strip()
    try:
        paper = get_paper() if active or not args.list else None
    except ValueError as exc:
        print(f"[figures] {exc}", file=sys.stderr)
        return 2
    ctx = FigureContext(paper=paper)

    if args.list:
        print(f"reeval tag: {ctx.tag}   slug: {ctx.slug}")
        for listed in ([paper] if paper else PAPERS.values()):
            _list(listed)
        return 0

    if args.figure:
        specs = []
        for n in args.figure:
            specs += list(by_kind(paper, n)) or [by_name(paper, n)]
    elif args.tier:
        specs = list(by_tier(paper, args.tier))
    else:
        specs = [s for s in sequence(paper) if s.tier in ("main", "si")]

    ok = sum(_render(s, ctx) for s in specs)
    print(f"[figures] rendered {ok}/{len(specs)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
