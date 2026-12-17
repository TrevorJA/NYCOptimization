"""
tests/test_papers.py - The paper registry and the per-paper figure sequences.

Covers ``src/papers.py`` (each paper's designs and folder, ``NYCOPT_PAPER``
resolution) and the invariants of ``src/figures/{paper}.py``: one sequence per
paper, valid tiers, and output stems that cannot collide inside a paper.
"""

from __future__ import annotations

import pytest

import config
from src.figures.registry import TIERS, by_name, by_tier, sequence
from src.papers import PAPER_ENV, PAPERS, get_paper
from src.scenario_designs import SCENARIO_DESIGNS, campaign_designs


def test_two_papers_with_registered_designs():
    assert set(PAPERS) == {"ffmp_reoptimization", "scenario_design"}
    for key, paper in PAPERS.items():
        assert paper.key == key
        assert paper.designs and set(paper.designs) <= set(SCENARIO_DESIGNS)


def test_paper_designs():
    """One paper reports the historical design; the other the whole campaign."""
    assert PAPERS["ffmp_reoptimization"].designs == ("historic",)
    assert set(PAPERS["scenario_design"].designs) == set(campaign_designs())


def test_paper_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    paper = PAPERS["scenario_design"]
    assert paper.root == tmp_path / "scenario_design"
    assert paper.figure_dir("main") == paper.root / "figures" / "main"
    assert paper.figure_dir("si").is_dir()
    with pytest.raises(ValueError, match="tier"):
        paper.figure_dir("exploratory")


def test_active_paper_has_no_default(monkeypatch):
    monkeypatch.delenv(PAPER_ENV, raising=False)
    with pytest.raises(ValueError, match=PAPER_ENV):
        get_paper()
    monkeypatch.setenv(PAPER_ENV, "ffmp_reoptimization")
    assert get_paper().key == "ffmp_reoptimization"
    with pytest.raises(ValueError, match="unknown paper"):
        get_paper("combined")


@pytest.mark.parametrize("key", sorted(PAPERS))
def test_sequence_is_well_formed(key):
    paper = PAPERS[key]
    specs = sequence(paper)
    assert specs and all(s.tier in TIERS for s in specs)
    names = [s.name for s in specs]
    assert len(names) == len(set(names)), "a figure is registered twice"
    assert sum(len(by_tier(paper, t)) for t in TIERS) == len(specs)
    for s in specs:
        assert by_name(paper, s.name) is s


def test_main_and_si_figures_route_to_the_paper_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    for paper in PAPERS.values():
        for spec in sequence(paper):
            if spec.tier in ("main", "si"):
                assert spec.out_dir(paper) == paper.figure_dir(spec.tier)


def test_shared_figures_use_one_builder_per_name():
    """A figure listed by both papers is the same figure kind in both."""
    a = {s.name: s for s in sequence(PAPERS["ffmp_reoptimization"])}
    b = {s.name: s for s in sequence(PAPERS["scenario_design"])}
    shared = set(a) & set(b)
    assert shared, "the setup figures are shared between the papers"
    for name in shared:
        assert a[name].kind == b[name].kind and a[name].needs == b[name].needs
