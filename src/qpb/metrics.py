"""Score a SolverResult against an instance's exact solution."""
from __future__ import annotations

import numpy as np

from qpb.problem import Instance
from qpb.solvers.base import SolverResult


def evaluate(result: SolverResult, inst: Instance) -> dict:
    """Metrics shared by all solvers.

    p_optimal   fraction of samples equal to the exact optimum
    p_feasible  fraction of samples with exactly B assets
    best_ar     approximation ratio (f - worst)/(best - worst) of the best feasible sample
    mean_ar     mean approximation ratio over feasible samples (count-weighted)
    found_optimal  whether any sample is the optimum
    """
    if inst.exact is None:
        raise ValueError(f"{inst.name} has no exact solution; run 03_build_instances.py")
    ex = inst.exact
    opt = np.array(ex["x"], dtype=np.int8)
    span = ex["value"] - ex["worst_value"]

    bits, counts = result.samples.bitstrings, result.samples.counts
    total = counts.sum()
    feas = inst.is_feasible(bits)
    is_opt = (bits == opt).all(axis=1)

    out = {
        "solver": result.solver, "instance": inst.name, "n": inst.n,
        "budget": inst.budget, "samples": int(total),
        "runtime_s": result.runtime_s,
        "p_optimal": float(counts[is_opt].sum() / total),
        "p_feasible": float(counts[feas].sum() / total),
        "found_optimal": bool(is_opt.any()),
        "best_value": np.nan, "best_ar": np.nan, "mean_ar": np.nan,
    }
    if feas.any():
        f = inst.objective(bits[feas])
        ar = (f - ex["worst_value"]) / span
        out["best_value"] = float(f.max())
        out["best_ar"] = float(ar.max())
        out["mean_ar"] = float(np.average(ar, weights=counts[feas]))
    return out
