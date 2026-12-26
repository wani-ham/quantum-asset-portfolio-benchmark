"""Neutral-atom solver with a correlation-only ("Lagrangian") encoding.

The penalty QUBO needs near-uniform all-to-all interactions, which 2D atom
geometry cannot provide (see neutral_atom.py). Here the budget is not encoded in
the interactions. The end-of-sweep classical energy is

    H(x) = sum_{i<j} U_ij x_i x_j - sum_i delta_i x_i,
    U_ij  ~ 2 kappa q Sigma_ij             (covariance: correlated assets repel)
    delta_i = d_end + kappa * a_i,  a_i = (mu_i - q Sigma_ii) - mean(...)

i.e. kappa * (q x.Sigma.x - mu.x) - nu * sum(x), with the global detuning d_end
acting as a Lagrange multiplier nu for the number of assets held. d_end is
calibrated from samples, as one would on hardware: a grid of values, a few shots
each, keep the one that most often gives exactly B atoms. Samples are then scored
raw, and after greedy repair to exactly B assets (postprocess.repair).

Variants: "global" (one detuning for all atoms, so a_i is dropped and returns do
not enter at all: only covariances and the budget dial) and "dmm" (per-atom
offsets kappa * a_i encode the returns).
"""
from __future__ import annotations

import time

import numpy as np

from qpb.problem import Instance, all_bitstrings
from qpb.solvers.base import SampleSet, SolverResult
from qpb.solvers.neutral_atom import (VARIANTS, Embedding, build_sequence, counts_to_samples,
                                      embed, make_device, simulate)
from qpb.solvers.postprocess import repair


def lagrangian_check(inst: Instance, U: np.ndarray | None = None,
                     a: np.ndarray | None = None, kappa: float = 1.0) -> dict:
    """Can some global detuning make the best B-asset state the ground state?

    The energy is E0(x) - nu*|x|. For each Hamming weight k let m_k = min E0 over
    weight-k states; the ground state at nu has weight argmin_k (m_k - nu k). Some
    nu selects weight B iff (B, m_B) lies on the lower convex hull of (k, m_k).
    With U=None this uses the ideal (unembedded) model, whose best weight-B state
    is exactly the constrained optimum.
    """
    n, b = inst.n, inst.budget
    x = all_bitstrings(n)
    w = x.sum(axis=1)
    e0 = np.empty(len(x))
    for idx in np.array_split(np.arange(len(x)), max(1, len(x) // 65536)):
        xc = x[idx].astype(float)
        if U is None:   # ideal: q x.Sigma.x - mu.x
            e0[idx] = inst.q * np.einsum("bi,ij,bj->b", xc, inst.sigma, xc) - xc @ inst.mu
        else:           # embedded, in units of kappa
            e0[idx] = (0.5 * np.einsum("bi,ij,bj->b", xc, U, xc) - kappa * (xc @ a)) / kappa
    m = np.array([e0[w == k].min() for k in range(n + 1)])
    # (b, m_b) on the lower hull <=> for all i < b < j, m_b <= chord(i, j) at b
    on_hull = all(m[b] <= m[i] + (m[j] - m[i]) * (b - i) / (j - i) + 1e-12
                  for i in range(b) for j in range(b + 1, n + 1))
    best_b = x[w == b][np.argmin(e0[w == b])]
    out = {"hull_ok": bool(on_hull), "bestB_optimal": None}
    if inst.exact is not None:
        out["bestB_optimal"] = bool((best_b == np.array(inst.exact["x"])).all())
    return out


def neutral_atom_corr(inst: Instance, variant: str = "dmm", duration: int = 6000,
                      omega_max: float | None = None, shots: int = 1000,
                      calib_points: int = 12, calib_shots: int = 200, seed: int = 0,
                      simulate_dynamics: bool = True) -> SolverResult:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    t0 = time.perf_counter()
    device = make_device(variant)
    ch = device.channels["rydberg_global"]
    n = inst.n

    a_raw = inst.mu - inst.q * np.diag(inst.sigma)
    a = (a_raw - a_raw.mean()) if variant == "dmm" else np.zeros(n)
    # embed() fits off-diagonals and caps kappa so det_fraction * max_det covers the
    # largest |diagonal|: put the per-atom offsets there, so kappa*|a| uses at most
    # half the detuning range and the rest is left for the global budget dial
    Qc = inst.q * inst.sigma
    np.fill_diagonal(Qc, a)
    emb0 = embed(Qc, device, seed=seed, det_fraction=0.5)

    ideal = lagrangian_check(inst)
    embedded = lagrangian_check(inst, emb0.U, a, emb0.kappa)
    params = {"variant": variant, "encoding": "correlation", "duration_ns": duration,
              "shots": shots, "seed": seed, "kappa": emb0.kappa,
              "embed_rel_error": emb0.rel_error, "n_clipped": emb0.n_clipped,
              "ideal_hull_ok": ideal["hull_ok"],
              "embedded_hull_ok": embedded["hull_ok"],
              "embedded_bestB_optimal": embedded["bestB_optimal"]}

    def emb_at(d_end: float) -> Embedding:
        delta = d_end + emb0.kappa * a
        return Embedding(emb0.coords, emb0.kappa, emb0.U, delta, emb0.rel_error, emb0.n_clipped)

    omega = 0.5 * ch.max_amp if omega_max is None else omega_max

    def run(d_end: float, n_shots: int, s: int) -> np.ndarray:
        e = emb_at(d_end)
        # keep every per-atom final detuning inside the device range
        if np.abs(e.delta).max() > ch.max_abs_detuning:
            return np.zeros((0, n), dtype=np.int8)
        return counts_to_samples(simulate(build_sequence(e, device, variant, duration, omega),
                                          n_shots, s))

    if not simulate_dynamics:
        return SolverResult(f"pulser_corr_{variant}", inst.name,
                            SampleSet.from_samples(np.zeros(n, dtype=np.int8)),
                            time.perf_counter() - t0, params)

    # calibrate the global detuning: maximize the fraction of samples with |x| = B
    span = ch.max_abs_detuning - emb0.kappa * np.abs(a).max()
    grid = np.linspace(0.05, 0.95, calib_points) * span
    calib = []
    for k, d in enumerate(grid):
        s = run(d, calib_shots, seed + 1 + k)
        frac = float((s.sum(axis=1) == inst.budget).mean()) if len(s) else 0.0
        calib.append(frac)
    d_best = float(grid[int(np.argmax(calib))])
    params |= {"d_end": d_best, "calib_feasible_max": max(calib), "omega_max": omega,
               "calibration_shots": calib_points * calib_shots}

    final = run(d_best, shots, seed)
    if len(final) == 0:
        raise RuntimeError(f"{inst.name}: no valid detuning setting (d_end={d_best:.1f})")
    raw = SampleSet.from_samples(final)
    params["repaired"] = repair(raw, inst)
    return SolverResult(f"pulser_corr_{variant}", inst.name, raw,
                        time.perf_counter() - t0, params)
