"""simulate_test_chunks.py - Simulate + score a chunked test ensemble (metrics-only).

Re-evaluates a policy set against every chunk of the chunked test ensemble (E_test) that
``NYCOPT_REEVAL_ENSEMBLE_PRESET`` resolves to, writing objectives + robustness from in-memory reduced
metrics (no simulation-output timeseries persisted). MPI chunk-and-aggregate; degrades to serial when
MPI is unavailable. All configuration is env/registry-driven (no CLI value flags); ``--formulation``
and ``--seed`` are identifiers.

Policies (env ``NYCOPT_CHUNK_POLICIES``):
    ``baseline`` (default) - the default FFMP policy only (1 solution); its cube lands in
                             ``reeval/{tag}/baseline/``, the incumbent cube every later
                             policy-set run under the same tag scores regret against.
    a ``.ref`` path          - a reference set of Pareto policies (var1..varN [obj...] per line).

Launch (env-driven; via workflow/10_simulate_test_chunks.sh):

    NYCOPT_REEVAL_ENSEMBLE_PRESET=etest_kn_50yr_n12500 \\
    mpirun -np 64 python3 -m scripts.main.simulate_test_chunks --formulation ffmp
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def _load_policies(formulation: str) -> tuple[np.ndarray, bool]:
    """Resolve the policy DV matrix from ``NYCOPT_CHUNK_POLICIES``.

    Returns:
        ``(dvs, baseline_policy)``: the ``(n_solutions, n_vars)`` matrix and whether
        it is the current FFMP policy alone (``baseline``) rather than a ``.ref`` set.
    """
    from src.formulations import get_baseline_values, get_n_objs, get_n_vars

    spec = os.environ.get("NYCOPT_CHUNK_POLICIES", "baseline")
    if spec == "baseline":
        return np.atleast_2d(get_baseline_values(formulation)), True
    ref = Path(spec)
    if not ref.exists():
        raise FileNotFoundError(f"NYCOPT_CHUNK_POLICIES='{spec}' is neither 'baseline' nor a file.")
    from src.load.reference_set import load_reference_set
    dvs, _objs = load_reference_set(ref, get_n_vars(formulation),
                                    n_objs=get_n_objs())
    return np.atleast_2d(np.asarray(dvs, dtype=float)), False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formulation", default="ffmp_async")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    from src.chunk_reeval import simulate_test_chunks

    dvs, baseline_policy = _load_policies(args.formulation)
    out = simulate_test_chunks(args.formulation, dvs, seed=args.seed,
                               baseline_policy=baseline_policy)
    if out is not None:
        print(f"[chunk-reeval] done -> {out}")


if __name__ == "__main__":
    main()
