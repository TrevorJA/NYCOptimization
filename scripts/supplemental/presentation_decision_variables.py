"""Presentation figures and the rules animation for the decision-variable slides.

Draws the 2017 FFMP rules beside the range each decision-variable group can
reach, one figure per slide of ``docs/decision_variable_slides.pptx``. Every
range is read off the evaluation model (``dvs_to_config`` at the bounds of
``src.formulations``), so the figures move with the formulation. Runs on the
local machine (no wrapper under ``workflow/``).

Outputs under ``supplemental_config.PRESENTATION_FIGURES_DIR``
(``outputs/figures/presentation/``, gitignored and regenerable):

    rules_baseline_wide.png   the five rule families, slide aspect
    dv_rule_curves.png        vertical (9) and temporal (6) rule-curve shifts
    dv_diversions.png         staged NYC and NJ diversion reductions (5)
    dv_flow_targets.png       Montague and Trenton flow-target reductions (6)
    dv_spill.png              spill-mitigation release scales (6)
    rules_animation.gif       the rules of a continuously varying policy
                              (``--animate``)

The animation eases through a loop of policies that starts and ends on the
2017 FFMP. Without ``--set-file`` the policies are sampled inside the bounds
(illustrative, not optimized); with it they are spread-out members of that
reference set.

Usage (from repo root, venv active):
    python scripts/supplemental/presentation_decision_variables.py
    python scripts/supplemental/presentation_decision_variables.py --animate
    python scripts/supplemental/presentation_decision_variables.py --animate \\
        --set-file outputs/historic/ffmp_obj8/sets/ffmp_obj8_merged.set
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config  # noqa: E402
import supplemental_config as scfg  # noqa: E402
from src.formulations import (get_baseline_values, get_bounds,  # noqa: E402
                              get_var_names)
from src.plotting import policy_rules as pr  # noqa: E402
from src.plotting import policy_rules_compact as prc  # noqa: E402
from src.plotting.style import (apply_style, font_rc,  # noqa: E402
                                save_figure, style_axes)
from src.simulation import (_CFS_TO_MGD,  # noqa: E402
                            compute_constraint_violations)

OUT_DIR = scfg.PRESENTATION_FIGURES_DIR
FORMULATION = "ffmp"
#: Name prefixes of the flow-target reduction decision variables.
FLOW_TARGET_PREFIXES = ("montague_flow_target_reduction",
                        "trenton_flow_target_reduction")

#: Slide palette: the deck's navy carries the searchable range everywhere.
NAVY = "#152C47"
INK = "#1F2933"
MUTED = "#6B7280"
RANGE_ALPHA = 0.14

#: Type floor of the slide figures, at the size they are placed on the slide.
SLIDE_PT = 15
SLIDE_RC = {
    **font_rc(SLIDE_PT),
    "font.family": "Calibri",
    "savefig.bbox": "standard",
    "axes.titlepad": 10,
}


# ---------------------------------------------------------------------------
# Decision vectors at the bounds
# ---------------------------------------------------------------------------

def bound_vector(prefixes: Sequence[str], side: str) -> np.ndarray:
    """Baseline vector with one DV group moved to a bound.

    Args:
        prefixes: Name prefixes selecting the group's decision variables.
        side: ``"lower"`` or ``"upper"``.

    Returns:
        The decision vector.
    """
    names = get_var_names(FORMULATION)
    lower, upper = (np.asarray(b, dtype=float) for b in get_bounds(FORMULATION))
    vector = np.asarray(get_baseline_values(FORMULATION), dtype=float).copy()
    source = lower if side == "lower" else upper
    picked = [i for i, n in enumerate(names) if n.startswith(tuple(prefixes))]
    vector[picked] = source[picked]
    return vector


def group_rules(prefixes: Sequence[str]) -> tuple[dict, dict, dict]:
    """Rules of the baseline and of one DV group at its lower and upper bounds."""
    return (prc.extract_rules(None, FORMULATION),
            prc.extract_rules(bound_vector(prefixes, "lower"), FORMULATION),
            prc.extract_rules(bound_vector(prefixes, "upper"), FORMULATION))


# ---------------------------------------------------------------------------
# Shared furniture
# ---------------------------------------------------------------------------

def _range_patch() -> Patch:
    return Patch(facecolor=NAVY, alpha=RANGE_ALPHA + 0.08, edgecolor="none")


def _key(fig: Figure, handles: Sequence, labels: Sequence[str],
         y: float = 0.0) -> None:
    """One frameless key row, centred on the figure's bottom edge."""
    fig.legend(handles=handles, labels=labels, loc="lower center",
               bbox_to_anchor=(0.5, y), ncol=len(labels), frameon=False,
               handlelength=2.2, columnspacing=2.4, borderaxespad=0.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})


def _panel_title(ax: Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=NAVY, fontweight="bold")


def _double_arrow(ax: Axes, start: tuple, end: tuple, color: str,
                  lw: float = 2.0) -> None:
    ax.annotate("", xy=end, xytext=start, zorder=6,
                arrowprops=dict(arrowstyle="<|-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


def _zone_tick_labels(ax: Axes, zones: Sequence[str]) -> None:
    ax.set_xticks(np.arange(len(zones)))
    ax.set_xticklabels([prc.ZONE_TAG[z] for z in zones])
    prc._color_zone_ticks(ax, zones)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlabel(prc.ZONE_AXIS_LABEL)


# ---------------------------------------------------------------------------
# Rule-curve shifts
# ---------------------------------------------------------------------------

#: Day of year of each plateau's arrow, inside the plateau and staggered so
#: no two arrows share a column: ``zone -> (low plateau, high plateau)``.
VSHIFT_ARROW_DOY = {
    "level1c": (12, None), "level2": (30, None), "level1b": (48, None),
    "level5": (283, 129), "level4": (305, 144.5), "level3": (327, 160),
}


def fig_rule_curves() -> Figure:
    """Vertical plateau shifts (9 DVs) beside temporal shifts (6 DVs).

    Both panels are the manuscript zone panel. Left: one to-scale double
    arrow per shiftable plateau. Right: the band each curve sweeps when it
    slides 30 days either way.
    """
    names = get_var_names(FORMULATION)
    lower, upper = (np.asarray(b, dtype=float) for b in get_bounds(FORMULATION))
    bound = {n: (lo, hi) for n, lo, hi in zip(names, lower, upper)}
    rules = prc.extract_rules(None, FORMULATION)
    zones = rules["zones"]

    fig, (ax_v, ax_t) = plt.subplots(1, 2, figsize=(7.9, 4.1))
    fig.subplots_adjust(left=0.13, right=0.93, top=0.88, bottom=0.17,
                        wspace=0.1)

    prc.panel_zones(ax_v, rules, None, zone_axis=False)
    for z, (x_low, x_high) in VSHIFT_ARROW_DOY.items():
        color = prc.zone_text_color(z)
        for x, part, level in ((x_low, "lower", zones[z].min()),
                               (x_high, "upper", zones[z].max())):
            if x is None:
                continue
            lo, hi = bound[f"zone_vshift_{z}_{part}"]
            _double_arrow(ax_v, (x, level + 100 * lo), (x, level + 100 * hi),
                          color)
    _panel_title(ax_v, "Vertical shifts")
    ax_v.text(128, 4, "±10% of capacity\nper plateau", color=INK, ha="center",
              va="bottom", linespacing=1.15)

    prc.panel_zones(ax_t, rules, None, ylabel=False)
    ax_t.set_yticklabels([])
    span = int(max(abs(bound["zone_tshift_level2"][0]),
                   bound["zone_tshift_level2"][1]))
    for z in pr.ZONE_LEVELS:
        rolled = np.stack([np.roll(zones[z], s) for s in range(-span, span + 1)])
        ax_t.fill_between(pr._DOY, rolled.min(axis=0), rolled.max(axis=0),
                          color=pr.LEVEL_COLORS[z], alpha=0.2, lw=0, zorder=2)
    _double_arrow(ax_t, (128 - span, 23), (128 + span, 23), INK)
    ax_t.text(128, 4, "±30 days\nper curve", color=INK, ha="center",
              va="bottom", linespacing=1.15)
    _panel_title(ax_t, "Temporal shifts")
    return fig


# ---------------------------------------------------------------------------
# Staged reductions (diversions, flow targets)
# ---------------------------------------------------------------------------

def _staged_panel(ax: Axes, base: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                  *, top: float, fixed_label: str, unit: str,
                  round_to: float = 1.0) -> None:
    """One actor's rule stepping down over L2-L5, with its searchable range.

    Args:
        ax: Target axes.
        base: Baseline value per zone (L2..L5).
        lo: Lowest reachable value per zone.
        hi: Highest reachable value per zone.
        top: Upper y limit.
        fixed_label: Label of the fixed normal-zone quantity.
        unit: Y-axis label.
        round_to: Rounding step of the value labels.
    """
    zones = prc.CURT_ZONES
    x = np.arange(len(zones))
    edges = np.append(x - 0.5, x[-1] + 0.5)
    for i in x:
        if hi[i] - lo[i] > 1e-6:
            ax.add_patch(Rectangle((edges[i], lo[i]), 1.0, hi[i] - lo[i],
                                   facecolor=NAVY, alpha=RANGE_ALPHA, lw=0,
                                   zorder=1))
    ax.hlines(base[0], edges[0], edges[-1], color=MUTED, ls=(0, (1, 2.2)),
              lw=1.4, zorder=2)
    ax.stairs(base, edges, color=INK, lw=3.0, zorder=4, baseline=None)
    # Reduced stages are labelled under their step, clear of the fixed line.
    for i in x:
        reduced = base[i] < base[0] - 1e-6
        value = round_to * round(base[i] / round_to)
        ax.text(i, base[i] + (-0.03 if reduced else 0.022) * top,
                f"{value:,.0f}", ha="center", color=INK, zorder=5,
                va="top" if reduced else "bottom",
                fontweight="bold" if reduced else "normal")
    ax.text(edges[-1], base[0] + 0.022 * top, fixed_label, ha="right",
            va="bottom", color=MUTED)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, top)
    style_axes(ax)
    _zone_tick_labels(ax, zones)
    ax.set_ylabel(unit)


def _envelope(rows: Sequence[np.ndarray]) -> tuple:
    """``(base, lowest, highest)`` from the baseline and the two bound rows."""
    return rows[0], np.minimum(rows[1], rows[2]), np.maximum(rows[1], rows[2])


def fig_diversions() -> Figure:
    """Staged NYC (3 DVs) and NJ (2 DVs) diversion reductions, in MGD."""
    prefixes = ("nyc_allocation_reduction", "nj_allocation_reduction")
    rules = group_rules(prefixes)
    idx = [prc.ZONES7.index(z) for z in prc.CURT_ZONES]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 4.1))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.88, bottom=0.3,
                        wspace=0.34)
    for ax, key, cap, title in (
            (axes[0], "nyc_pct", config.NYC_DECREE_DIVERSION_CAP_MGD,
             "New York City"),
            (axes[1], "nj_pct", 100.0, "New Jersey")):
        rows = [np.asarray(r[key], dtype=float)[idx] * cap / 100 for r in rules]
        _staged_panel(ax, *_envelope(rows), top=1.2 * cap,
                      fixed_label="Decree allocation",
                      unit="Allowed diversion (MGD)")
        _panel_title(ax, title)
    _key(fig, [Line2D([], [], color=INK, lw=3.0), _range_patch()],
         ["2017 FFMP", "Decision variable bounds"])
    return fig


def fig_flow_targets() -> Figure:
    """Montague and Trenton flow-target reductions (6 DVs), in cfs.

    One value per zone: the annual mean of the monthly targets, as in panel
    (d) of the compact rules figure. Only the Montague L5 target varies
    within the year.
    """
    rules = group_rules(FLOW_TARGET_PREFIXES)
    idx = [prc.ZONES7.index(z) for z in prc.CURT_ZONES]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 4.1))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.3,
                        wspace=0.38)
    for ax, (loc, name) in zip(axes, pr.FLOW_TARGET_LOCATIONS):
        normal = rules[0]["flow_target_baselines"][loc] / _CFS_TO_MGD
        rows = [r["target_pct"][loc].mean(axis=1)[idx] * normal / 100
                for r in rules]
        _staged_panel(ax, *_envelope(rows), top=1.2 * normal,
                      fixed_label="Normal target",
                      unit="Mean flow target (cfs)", round_to=10.0)
        _panel_title(ax, name)
    _key(fig, [Line2D([], [], color=INK, lw=3.0), _range_patch()],
         ["2017 FFMP", "Decision variable bounds"])
    return fig


# ---------------------------------------------------------------------------
# Spill-mitigation release schedules
# ---------------------------------------------------------------------------

def fig_spill() -> Figure:
    """Spill-mitigation release per reservoir and flood zone (6 DVs), in MGD."""
    base, low, high = group_rules(("flood_release_scale",))
    colors = {"level1a": prc.L1A_COLOR, "level1b": pr.LEVEL_COLORS["level1b"]}
    offsets = {"level1a": -0.25, "level1b": 0.25}
    names = get_var_names(FORMULATION)
    lower, upper = (np.asarray(b, dtype=float) for b in get_bounds(FORMULATION))
    scale = {n: (lo, hi) for n, lo, hi in zip(names, lower, upper)}
    fig, ax = plt.subplots(figsize=(7.9, 4.1))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.95, bottom=0.31)
    top = 0.0
    for i, res in enumerate(config.NYC_RESERVOIRS):
        for z in pr.FLOOD_ZONE_LEVELS:
            x = i + offsets[z]
            peak = [float(np.max(r["flood_releases"][res][z]))
                    for r in (base, low, high)]
            ax.add_patch(Rectangle((x - 0.17, peak[1]), 0.34, peak[2] - peak[1],
                                   facecolor=NAVY, alpha=RANGE_ALPHA, lw=0,
                                   zorder=1))
            ax.bar(x, peak[0], width=0.2, color=colors[z], zorder=3)
            lo, hi = scale[f"flood_release_scale_{z.replace('level', 'l')}_{res}"]
            ax.text(x, peak[2] + 18,
                    f"{prc.ZONE_TAG[z]}\n{lo:g}–{hi:g}×", ha="center",
                    va="bottom", color=prc.zone_text_color(z), linespacing=1.1)
            top = max(top, peak[2])
    ax.set_xlim(-0.55, len(config.NYC_RESERVOIRS) - 0.45)
    ax.set_xticks(range(len(config.NYC_RESERVOIRS)))
    ax.set_xticklabels([r.capitalize() for r in config.NYC_RESERVOIRS])
    ax.set_ylim(0, 1.22 * top)
    style_axes(ax)
    ax.tick_params(axis="x", length=0, pad=6)
    # The fixed Table 5 maximum release sits far above the plotted range.
    for i, res in enumerate(config.NYC_RESERVOIRS):
        cap = 10 * round(base["flood_caps"][res] * _CFS_TO_MGD / 10)
        ax.text(i, -0.17, f"max. release {cap:,.0f} MGD", ha="center",
                va="top", color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_ylabel("Spill mitigation release (MGD)")
    _key(fig, [tuple(Patch(facecolor=c) for c in colors.values()),
               _range_patch()], ["2017 FFMP", "Decision variable bounds"])
    return fig


# ---------------------------------------------------------------------------
# The five rule families at slide aspect
# ---------------------------------------------------------------------------

def rules_axes(fig: Figure, left: float = 0.07, right: float = 0.985,
               top: float = 0.87, bottom: float = 0.215,
               wspace: float = 0.3) -> dict:
    """Axes of the five compact rule panels in a wide, two-row arrangement.

    Panel (a) takes the left half at full height; (b)-(e) form a 2 x 2 block
    on the right (release rules above, staged reductions below).

    Args:
        fig: Target figure.
        left: Left edge of the panel block, in figure fraction.
        right: Right edge of the panel block.
        top: Top edge of the panel block.
        bottom: Bottom edge of the panel block.
        wspace: Gap between panel (a) and the 2 x 2 block.

    Returns:
        ``{panel key: Axes}`` keyed as :data:`policy_rules_compact.PANEL_KEYS`.
    """
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], left=left,
                          right=right, top=top, bottom=bottom, wspace=wspace)
    block = gs[0, 1].subgridspec(2, 2, hspace=1.12, wspace=0.62)
    return {
        "zones": fig.add_subplot(gs[0, 0]),
        "spill": fig.add_subplot(block[0, 0]),
        "release": fig.add_subplot(block[0, 1]),
        "div": fig.add_subplot(block[1, 0]),
        "tgt": fig.add_subplot(block[1, 1]),
    }


def draw_rules(axes: dict, primary: dict, reference: Optional[dict],
               y_tops: Optional[dict] = None) -> None:
    """Draw the five compact rule panels of one policy onto :func:`rules_axes`.

    The panels, axis labels and titles are those of
    :func:`policy_rules_compact.plot_policy_rules_compact`.

    Args:
        axes: Axes from :func:`rules_axes`.
        primary: Rules of the policy drawn solid.
        reference: Rules drawn dashed underneath, or ``None``.
        y_tops: Optional fixed upper y limits for ``"spill"`` and ``"release"``.
    """
    y_tops = y_tops or {}
    prc.panel_zones(axes["zones"], primary, reference)
    prc.panel_spill(axes["spill"], primary, reference,
                    ylabel=prc.YLABELS["spill"], zone_label=True,
                    y_top=y_tops.get("spill"))
    prc.panel_release(axes["release"], primary, reference, compact=True,
                      y_top=y_tops.get("release"))
    prc.panel_curtailment(axes["div"], primary, reference,
                          prc.DIVERSION_ACTORS, ylabel=prc.YLABELS["div"],
                          actor_legend=True, zone_label=True)
    prc.panel_curtailment(axes["tgt"], primary, reference, prc.TARGET_ACTORS,
                          ylabel=prc.YLABELS["tgt"], actor_legend=True,
                          zone_label=True)
    for key in prc.PANEL_KEYS:
        _panel_title(axes[key], prc.TITLES_WRAPPED[key])


def fig_rules_baseline() -> Figure:
    """The 2017 FFMP rules alone, at slide aspect."""
    fig = plt.figure(figsize=(12.2, 5.3))
    axes = rules_axes(fig)
    draw_rules(axes, prc.extract_rules(None, FORMULATION), None)
    handles, labels = prc._zone_handles()
    fig.legend(handles=handles, labels=labels, loc="lower left",
               bbox_to_anchor=(0.045, 0.0), ncol=5, frameon=False,
               handlelength=1.6, handletextpad=0.5, columnspacing=1.4,
               borderaxespad=0.2, handler_map=prc._TUPLE_HANDLER)
    return fig


# ---------------------------------------------------------------------------
# Animation: a continuously varying policy
# ---------------------------------------------------------------------------

#: Decision-variable groups in slide order: ``(label, name prefixes)``.
DV_GROUPS = [
    ("Rule curve\nvertical shifts", ("zone_vshift",)),
    ("Rule curve\ntemporal shifts", ("zone_tshift",)),
    ("Diversion\nreductions", ("nyc_allocation_reduction",
                               "nj_allocation_reduction")),
    ("Flow target\nreductions", FLOW_TARGET_PREFIXES),
    ("Spill mitigation\nreleases", ("flood_release_scale",)),
]
ANIM_PT = 13
ANIM_SIZE = (12.2, 5.4)
ANIM_DPI = 144
#: Frames per transition, frames held on each policy, and frame time (ms).
ANIM_MOVE, ANIM_HOLD, ANIM_FRAME_MS = 26, 8, 70


def sampled_policies(n: int, seed: int = 7, reach: float = 0.85) -> list:
    """``n`` feasible decision vectors sampled inside the bounds.

    Each variable is drawn uniformly over ``reach`` of the way from its
    baseline to either bound. The L1b flood scale is held at or below the
    L1a scale of its reservoir, which keeps the flood-zone ordering
    constraint satisfied by every sample and every blend of two samples.

    Args:
        n: Number of policies.
        seed: Random seed.
        reach: Fraction of the baseline-to-bound distance sampled.

    Returns:
        List of decision vectors.
    """
    names = get_var_names(FORMULATION)
    lower, upper = (np.asarray(b, dtype=float) for b in get_bounds(FORMULATION))
    base = np.asarray(get_baseline_values(FORMULATION), dtype=float)
    rng = np.random.default_rng(seed)
    policies = []
    for _ in range(n):
        u = rng.uniform(-reach, reach, size=base.size)
        vector = base + np.where(u < 0, u * (base - lower), u * (upper - base))
        for res in config.NYC_RESERVOIRS:
            a = names.index(f"flood_release_scale_l1a_{res}")
            b = names.index(f"flood_release_scale_l1b_{res}")
            vector[b] = min(vector[b], vector[a])
        policies.append(vector)
    return policies


def set_policies(set_file: Path, n: int) -> list:
    """``n`` spread-out decision vectors of a reference set."""
    from src.solution_selection import load_natural_front, select_diverse
    dv, natural, _, directions = load_natural_front(set_file, FORMULATION)
    return [dv[i] for i in select_diverse(natural, directions, n)]


def policy_path(policies: Sequence[np.ndarray]) -> list:
    """Frames easing from the baseline through ``policies`` and back."""
    base = np.asarray(get_baseline_values(FORMULATION), dtype=float)
    stops = [base, *policies, base]
    ease = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ANIM_MOVE + 1))[1:]
    frames = [base] * ANIM_HOLD
    for a, b in zip(stops[:-1], stops[1:]):
        frames += [a + t * (b - a) for t in ease]
        frames += [b] * ANIM_HOLD
    return frames


def _dv_strip(ax: Axes, vector: np.ndarray) -> None:
    """The decision variables as dots on their own bounds, by group."""
    names = get_var_names(FORMULATION)
    lower, upper = (np.asarray(b, dtype=float) for b in get_bounds(FORMULATION))
    base = np.asarray(get_baseline_values(FORMULATION), dtype=float)
    unit = (np.asarray(vector) - lower) / (upper - lower)
    home = (base - lower) / (upper - lower)
    y = 0.0
    for label, prefixes in DV_GROUPS:
        rows = [i for i, n in enumerate(names) if n.startswith(prefixes)]
        ys = y + np.arange(len(rows))
        ax.hlines(ys, 0, 1, color="0.85", lw=1.4, zorder=1)
        ax.plot(home[rows], ys, ls="none", marker="|", ms=7, mew=1.4,
                color=MUTED, zorder=2)
        ax.plot(unit[rows], ys, ls="none", marker="o", ms=5.5, color=NAVY,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(-0.1, ys.mean(), label, ha="right", va="center", color=INK,
                linespacing=1.05)
        y = ys[-1] + 2.2
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(y - 1.4, -1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["lower\nbound", "upper\nbound"])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="x", length=0, colors=MUTED, pad=4)


def _animation_frame(fig: Figure, vector: np.ndarray, rules: dict,
                     baseline: dict, y_tops: dict) -> None:
    """One frame: the DV strip on the left, the five rule panels on the right."""
    fig.clf()
    strip = fig.add_axes([0.125, 0.165, 0.085, 0.705])
    _dv_strip(strip, vector)
    fig.text(0.012, 0.955, "Decision variables", color=NAVY,
             fontweight="bold", ha="left", va="top",
             fontsize=plt.rcParams["axes.titlesize"])
    axes = rules_axes(fig, left=0.3, right=0.972, top=0.87, bottom=0.235,
                      wspace=0.46)
    draw_rules(axes, rules, baseline, y_tops)
    handles, labels = prc._policy_handles(True, "Candidate policy")
    labels[0] = "2017 FFMP"
    zone_handles, zone_labels = prc._zone_handles(short=True)
    fig.legend(handles=handles + zone_handles, labels=labels + zone_labels,
               loc="lower right", bbox_to_anchor=(0.99, 0.0),
               ncol=len(labels) + len(zone_labels), frameon=False,
               handlelength=1.7, handletextpad=0.5, columnspacing=1.2,
               borderaxespad=0.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})


def animate(policies: Sequence[np.ndarray], out_stub: Path) -> None:
    """Write ``{out_stub}.gif`` and a mid-loop ``{out_stub}_still.png``.

    Args:
        policies: Decision vectors the loop passes through.
        out_stub: Output path without an extension.
    """
    frames = policy_path(policies)
    violation = max(sum(compute_constraint_violations(v, FORMULATION))
                    for v in frames)
    print(f"[animate] {len(frames)} frames, max constraint violation "
          f"{violation:.3g}")
    baseline = prc.extract_rules(None, FORMULATION)
    cache: dict = {}

    def rules_of(vector: np.ndarray) -> dict:
        key = vector.tobytes()
        if key not in cache:
            cache[key] = prc.extract_rules(vector, FORMULATION)
        return cache[key]

    all_rules = [rules_of(v) for v in frames]
    y_tops = {
        "release": 1.1 * max(float(y.max()) for r in all_rules
                             for y in r["combined_release"].values()),
        "spill": 1.08 * max(float(r["combined_spill"].max()) for r in all_rules),
    }

    fig = plt.figure(figsize=ANIM_SIZE, dpi=ANIM_DPI)
    images = []
    for vector, rules in zip(frames, all_rules):
        _animation_frame(fig, vector, rules, baseline, y_tops)
        fig.canvas.draw()
        images.append(Image.frombuffer(
            "RGBA", fig.canvas.get_width_height(),
            fig.canvas.buffer_rgba()).convert("RGB"))
    # One palette for every frame, taken from a frame with both policies drawn.
    still = ANIM_HOLD + ANIM_MOVE + ANIM_HOLD // 2
    palette = images[still].quantize(colors=128, method=Image.Quantize.MEDIANCUT,
                                     dither=Image.Dither.NONE)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.NONE)
                for im in images]
    # Median cut averages the page white with its antialiased neighbours, and
    # the palette lookup is approximate. Reset the entry the page corner landed
    # on, so the frame has no visible edge on a white slide.
    page = paletted[0].getpixel((0, 0))
    for frame in paletted:
        colors = frame.getpalette()
        colors[3 * page:3 * page + 3] = [255, 255, 255]
        frame.putpalette(colors)
    out_stub.parent.mkdir(parents=True, exist_ok=True)
    gif = out_stub.with_suffix(".gif")
    paletted[0].save(gif, save_all=True, append_images=paletted[1:],
                     duration=ANIM_FRAME_MS, loop=0, optimize=False)
    print(f"[animate] {gif} ({gif.stat().st_size / 1e6:.1f} MB)")

    _animation_frame(fig, frames[still], all_rules[still], baseline, y_tops)
    save_figure(fig, out_stub.with_name(out_stub.name + "_still"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

FIGURES = {
    "rules_baseline_wide": fig_rules_baseline,
    "dv_rule_curves": fig_rule_curves,
    "dv_diversions": fig_diversions,
    "dv_flow_targets": fig_flow_targets,
    "dv_spill": fig_spill,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES),
                    help="render these figures only")
    ap.add_argument("--animate", action="store_true",
                    help="render the rules animation instead of the figures")
    ap.add_argument("--set-file", default=None,
                    help="reference set whose policies the animation shows "
                         "(default: policies sampled inside the bounds)")
    ap.add_argument("--n-policies", type=int, default=5,
                    help="policies the animation passes through")
    args = ap.parse_args()

    apply_style()
    if args.animate:
        policies = (set_policies(Path(args.set_file), args.n_policies)
                    if args.set_file else sampled_policies(args.n_policies))
        with plt.rc_context({**SLIDE_RC, **font_rc(ANIM_PT)}):
            animate(policies, OUT_DIR / "rules_animation")
        return
    with plt.rc_context(SLIDE_RC):
        for name in args.only or FIGURES:
            save_figure(FIGURES[name](), OUT_DIR / name)
            plt.close("all")
            print(f"[figure] {OUT_DIR / name}.png")


if __name__ == "__main__":
    main()
