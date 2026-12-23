"""QAOA for budget-constrained portfolio selection.

Two variants:
  mixer="x"   standard QAOA on the penalty QUBO: start in |+>^n, cost layer
              exp(-i gamma H_C), mixer exp(-i beta sum X_i).
  mixer="xy"  constraint-preserving QAOA: start in the Dicke state (equal
              superposition of all portfolios with exactly B assets) and mix with
              XY swaps on a ring of qubit pairs, so the state never leaves the
              feasible subspace and no penalty is needed.

Angles are optimized on an exact numpy statevector (fast for n <= ~16), then the
same angles are put into a Qiskit circuit that is sampled with shots (on Aer here,
on IBM hardware later). tests/test_qaoa.py checks both give the same state.

Bit order: qubit i <-> x[i] <-> bit i of the basis-state index, which is Qiskit's
convention, so statevector indices line up directly. Qiskit count strings put
qubit 0 last, so they are reversed when converted to bitstrings.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from qpb.problem import Instance, all_bitstrings, qubo_to_ising, to_qubo
from qpb.solvers.base import SampleSet, SolverResult

MIXERS = ("x", "xy")


# --- Exact statevector simulation (numpy) ------------------------------------

def ring_pairs(n: int) -> list[tuple[int, int]]:
    """Qubit pairs for the XY ring mixer, in the order they are applied:
    even bonds, odd bonds, then the bond closing the ring."""
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n - 1, 2)]
    close = [(n - 1, 0)] if n > 2 else []
    return even + odd + close


@lru_cache(maxsize=None)
def _xy_indices(n: int, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(2**n)
    a = k[(((k >> i) & 1) == 1) & (((k >> j) & 1) == 0)]
    return a, a ^ (1 << i) ^ (1 << j)


def dicke_vector(n: int, k: int) -> np.ndarray:
    weights = all_bitstrings(n).sum(axis=1)
    psi = (weights == k).astype(complex)
    return psi / np.linalg.norm(psi)


@dataclass
class QAOAProblem:
    """Everything the statevector simulation needs for one instance and mixer."""
    n: int
    budget: int
    mixer: str
    energies: np.ndarray   # E(x) for every basis state, (2^n,)

    def initial_state(self) -> np.ndarray:
        if self.mixer == "x":
            return np.full(2**self.n, 2 ** (-self.n / 2), dtype=complex)
        return dicke_vector(self.n, self.budget)

    def apply_mixer(self, psi: np.ndarray, beta: float) -> np.ndarray:
        c, s = np.cos(beta), -1j * np.sin(beta)
        if self.mixer == "x":            # exp(-i beta X) on each qubit
            for i in range(self.n):
                v = psi.reshape(2 ** (self.n - i - 1), 2, 2**i)
                v0, v1 = v[:, 0, :].copy(), v[:, 1, :].copy()
                v[:, 0, :], v[:, 1, :] = c * v0 + s * v1, c * v1 + s * v0
            return psi
        for i, j in ring_pairs(self.n):  # exp(-i beta (XX+YY)/2) on each ring bond
            a, b = _xy_indices(self.n, i, j)
            pa, pb = psi[a], psi[b]
            psi[a], psi[b] = c * pa + s * pb, c * pb + s * pa
        return psi

    def state(self, gammas, betas) -> np.ndarray:
        psi = self.initial_state()
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.energies)
            psi = self.apply_mixer(psi, b)
        return psi

    def expectation(self, gammas, betas) -> float:
        p = np.abs(self.state(gammas, betas)) ** 2
        return float(p @ self.energies)

    def cvar(self, gammas, betas, alpha: float) -> float:
        """Mean energy of the lowest-energy `alpha` fraction of the output
        distribution (Barkoutsos et al., Quantum 4, 256 (2020)). alpha=1 is <E>."""
        return cvar_from_probs(np.abs(self.state(gammas, betas)) ** 2, self.energies,
                               alpha, self._order)

    @property
    def _order(self) -> np.ndarray:
        if not hasattr(self, "_order_cache"):
            self._order_cache = np.argsort(self.energies, kind="stable")
        return self._order_cache


def cvar_from_probs(probs: np.ndarray, energies: np.ndarray, alpha: float,
                    order: np.ndarray | None = None) -> float:
    """CVaR_alpha: average energy over the best `alpha` of probability mass
    (the boundary state counted fractionally)."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    order = np.argsort(energies, kind="stable") if order is None else order
    p, e = probs[order], energies[order]
    before = np.concatenate([[0.0], np.cumsum(p)[:-1]])
    w = np.clip(alpha - before, 0.0, p)       # mass of each state inside the tail
    return float(w @ e / alpha)


def build_problem(inst: Instance, mixer: str, penalty_factor: float = 1.1):
    """Return (QAOAProblem, QUBO). The xy mixer uses the QUBO without penalty."""
    if mixer not in MIXERS:
        raise ValueError(f"mixer must be one of {MIXERS}")
    qubo = to_qubo(inst, penalty_factor=penalty_factor) if mixer == "x" \
        else to_qubo(inst, penalty=0.0)
    energies = qubo.energy(all_bitstrings(inst.n))
    return QAOAProblem(inst.n, inst.budget, mixer, energies), qubo


# --- Angle optimization ------------------------------------------------------

def _gamma_scale(prob: QAOAProblem) -> float:
    """1 / (std of E over the initial state): the gamma at which cost phases
    start to spread by about a radian."""
    p0 = np.abs(prob.initial_state()) ** 2
    mean = p0 @ prob.energies
    std = np.sqrt(p0 @ (prob.energies - mean) ** 2)
    return 1.0 / max(std, 1e-12)


def optimize_angles(prob: QAOAProblem, p: int, grid: int = 24, seed: int = 0,
                    maxiter: int = 400, restarts: int = 10, keep: int = 3,
                    alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Layer by layer: grid search + local optimization for p=1, then for each
    extra layer start from the INTERP extrapolation of the previous optimum
    (Zhou et al., PRX 10, 021067) of the `keep` best previous solutions, a
    perturbed copy of each, and `restarts` random starting points.

    Minimizes CVaR_alpha of the energy; alpha=1 (default) is the plain expectation.

    Returns (gammas, betas, objective value, number of evaluations).
    """
    rng = np.random.default_rng(seed)
    g_max = 2.0 * _gamma_scale(prob)
    evals = 0

    def f(theta):
        nonlocal evals
        evals += 1
        k = len(theta) // 2
        if alpha >= 1:
            return prob.expectation(theta[:k], theta[k:])
        return prob.cvar(theta[:k], theta[k:], alpha)

    def local(theta0):
        r = minimize(f, theta0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.1})
        return r.x, r.fun

    # p = 1: coarse grid, then refine the best few points
    gs = np.linspace(0, g_max, grid + 1)[1:]
    bs = np.linspace(0, np.pi, grid, endpoint=False)
    vals = np.array([[f(np.array([g, b])) for b in bs] for g in gs])
    pool = []
    for flat in np.argsort(vals, axis=None)[:3]:
        gi, bi = np.unravel_index(flat, vals.shape)
        pool.append(local(np.array([gs[gi], bs[bi]])))
    pool = sorted(pool, key=lambda t: t[1])[:keep]

    # deeper: extend each kept solution by INTERP (plus small perturbations),
    # add random restarts, keep the `keep` best for the next depth. Keeping more
    # than one avoids locking into a basin that is best at depth p but poor later.
    for depth in range(2, p + 1):
        candidates = []
        for theta_prev, _ in pool:
            base = np.concatenate([_interp(theta_prev[: depth - 1]),
                                   _interp(theta_prev[depth - 1:])])
            candidates += [base, base + rng.normal(0, 0.05, 2 * depth)]
        for _ in range(restarts):
            candidates.append(np.concatenate([rng.uniform(0, g_max, depth),
                                              rng.uniform(0, np.pi, depth)]))
        pool = sorted((local(c) for c in candidates), key=lambda t: t[1])[:keep]

    best = pool[0]
    theta, val = best
    return theta[:p], theta[p:], float(val), evals


def _interp(angles: np.ndarray) -> np.ndarray:
    """INTERP: angles for depth p+1 by linear interpolation of the depth-p ones."""
    p = len(angles)
    padded = np.concatenate([[0.0], angles, [0.0]])
    return np.array([(i / p) * padded[i] + ((p - i) / p) * padded[i + 1]
                     for i in range(p + 1)])


# --- Qiskit circuits ---------------------------------------------------------

def dicke_circuit(n: int, k: int):
    """Prepare the Dicke state |D^n_k> (Baertschi & Eidenbenz, arXiv:1904.07358).

    Paper qubits 1..n map to circuit qubits 0..n-1. Start from |0^(n-k) 1^k>, then
    apply split-and-cyclic-shift blocks SCS_{l,k} for l = n..k+1 and SCS_{l,l-1}
    for l = k..2.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RYGate

    qc = QuantumCircuit(n, name=f"dicke_{n}_{k}")
    for m in range(n - k, n):
        qc.x(m)

    def scs(l: int, kk: int):
        a, b = l - 2, l - 1                      # paper qubits l-1, l
        qc.cx(a, b)
        qc.cry(2 * np.arccos(np.sqrt(1 / l)), b, a)
        qc.cx(a, b)
        for m in range(2, kk + 1):
            t, c2 = l - m - 1, l - m             # paper qubits l-m, l-m+1
            qc.cx(t, b)
            qc.append(RYGate(2 * np.arccos(np.sqrt(m / l))).control(2, annotated=True), [b, c2, t])
            qc.cx(t, b)

    for l in range(n, k, -1):
        scs(l, k)
    for l in range(k, 1, -1):
        scs(l, l - 1)
    return qc


def qaoa_circuit(inst: Instance, gammas, betas, mixer: str, qubo, measure: bool = True):
    """QAOA circuit with the given angles. Cost layer uses the Ising form of `qubo`
    (the constant offset only adds a global phase and is dropped)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate

    n = inst.n
    ising = qubo_to_ising(qubo)
    qc = QuantumCircuit(n)
    if mixer == "x":
        qc.h(range(n))
    else:
        qc.compose(dicke_circuit(n, inst.budget), inplace=True)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(ising.J[i, j]) > 1e-12]
    for g, b in zip(gammas, betas):
        for i in range(n):                       # exp(-i g h_i Z_i) = RZ(2 g h_i)
            if abs(ising.h[i]) > 1e-12:
                qc.rz(2 * g * ising.h[i], i)
        for i, j in pairs:                       # exp(-i g J_ij Z_i Z_j) = RZZ(2 g J_ij)
            qc.rzz(2 * g * ising.J[i, j], i, j)
        if mixer == "x":
            qc.rx(2 * b, range(n))               # exp(-i b X) = RX(2b)
        else:
            for i, j in ring_pairs(n):           # exp(-i b (XX+YY)/2) = XXPlusYY(2b)
                qc.append(XXPlusYYGate(2 * b), [i, j])
    if measure:
        qc.measure_all()
    return qc


def counts_to_samples(counts: dict[str, int], n: int) -> np.ndarray:
    """Qiskit counts (qubit 0 is the rightmost character) -> rows of x."""
    rows = []
    for key, c in counts.items():
        bits = [int(ch) for ch in key.replace(" ", "")[::-1][:n]]
        rows.extend([bits] * c)
    return np.array(rows, dtype=np.int8)


# --- Solver ------------------------------------------------------------------

def qaoa(inst: Instance, p: int = 2, mixer: str = "x", shots: int = 4096, seed: int = 0,
         penalty_factor: float = 1.1, sampler: str = "aer", restarts: int = 10,
         alpha: float = 1.0) -> SolverResult:
    """Optimize angles on the exact statevector, then sample the circuit.

    sampler="aer": run the Qiskit circuit on AerSimulator (the hardware path).
    sampler="statevector": draw shots from the numpy state (faster for large n).
    alpha < 1: optimize CVaR_alpha instead of the expectation.
    """
    t0 = time.perf_counter()
    prob, qubo = build_problem(inst, mixer, penalty_factor)
    gammas, betas, obj_val, evals = optimize_angles(prob, p, seed=seed, restarts=restarts,
                                                    alpha=alpha)
    t_opt = time.perf_counter() - t0

    probs = np.abs(prob.state(gammas, betas)) ** 2
    qc = qaoa_circuit(inst, gammas, betas, mixer, qubo)
    if sampler == "aer":
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        sim = AerSimulator(seed_simulator=seed)
        counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
        samples = counts_to_samples(counts, inst.n)
    elif sampler == "statevector":
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(probs), size=shots, p=probs / probs.sum())
        samples = all_bitstrings(inst.n)[idx]
    else:
        raise ValueError("sampler must be 'aer' or 'statevector'")

    ops = qc.count_ops()
    opt = np.array(inst.exact["x"]) if inst.exact else None
    opt_index = int((opt * (1 << np.arange(inst.n))).sum()) if opt is not None else None
    return SolverResult(
        f"qaoa_{mixer}_p{p}" + (f"_cvar{alpha:g}" if alpha < 1 else ""), inst.name, SampleSet.from_samples(samples),
        time.perf_counter() - t0,
        {"p": p, "mixer": mixer, "shots": shots, "seed": seed, "sampler": sampler,
         "penalty": qubo.penalty, "gammas": gammas.tolist(), "betas": betas.tolist(),
         "alpha": alpha, "objective": obj_val,
         "expectation": float(probs @ prob.energies), "evals": evals, "restarts": restarts, "optimize_s": t_opt,
         # exact probability of the optimum in the ideal state (no shot noise)
         "p_optimal_exact": float(probs[opt_index]) if opt_index is not None else None,
         "depth": qc.depth(), "two_qubit_gates": int(ops.get("rzz", 0) + ops.get("xx_plus_yy", 0)),
         })
