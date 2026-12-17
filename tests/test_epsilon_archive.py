"""Tests for the epsilon-box archive filter (``src.sensitivity_common.epsilon_nondominated``).

The filter builds every reference set (``src/runtime_archive.py``). Covers the
same-box corner tie-break, cross-box dominance, monotone shrinkage under coarser
epsilons, the exclusion of non-finite rows and input validation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.sensitivity_common import epsilon_nondominated


def test_same_box_keeps_corner_closest():
    F = np.array([[0.1, 0.9], [0.15, 0.95], [0.5, 0.5]])
    kept = epsilon_nondominated(F, [1.0, 1.0])
    # All share box (0, 0); [0.5, 0.5] is closest to the corner (dist 0.5
    # vs 0.82 and 0.925).
    np.testing.assert_array_equal(kept, [2])


def test_cross_box_dominance():
    F = np.array([[0.1, 0.1], [0.9, 0.9]])
    kept = epsilon_nondominated(F, [0.2, 0.2])
    np.testing.assert_array_equal(kept, [0])  # box (0,0) dominates (4,4)


def test_tradeoff_boxes_all_kept():
    F = np.array([[0.1, 0.9], [0.9, 0.1], [0.5, 0.5]])
    kept = epsilon_nondominated(F, [0.2, 0.2])
    np.testing.assert_array_equal(kept, [0, 1, 2])  # boxes (0,4),(4,0),(2,2)


def test_coarser_epsilon_never_grows_archive():
    rng = np.random.default_rng(3)
    F = rng.uniform(0.0, 1.0, size=(200, 3))
    fine = len(epsilon_nondominated(F, [0.01] * 3))
    coarse = len(epsilon_nondominated(F, [0.25] * 3))
    assert coarse <= fine


def test_nonfinite_rows_excluded():
    F = np.array([[0.5, 0.5], [np.nan, 0.1], [0.4, np.inf]])
    kept = epsilon_nondominated(F, [0.1, 0.1])
    np.testing.assert_array_equal(kept, [0])


def test_epsilon_validation():
    F = np.zeros((2, 2))
    with pytest.raises(ValueError, match="positive"):
        epsilon_nondominated(F, [0.1, 0.0])
    with pytest.raises(ValueError, match="mismatch"):
        epsilon_nondominated(F, [0.1])
