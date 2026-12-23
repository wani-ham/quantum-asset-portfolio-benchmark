"""Budget-constrained portfolio selection: instances, QUBO / Ising forms, exact solver.

Problem: choose x in {0,1}^n (x_i = 1 means asset i is held, equal weight) to

    maximize  f(x) = mu.x - q * x.Sigma.x    subject to  sum(x) = B.

Bit order: x[i] is asset i of `Instance.tickers`. Note that Qiskit prints bitstrings
little-endian (qubit 0 is the rightmost character); convert before comparing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


# --- Instance ---------------------------------------------------------------

@dataclass
class Instance:
    name: str
    tickers: list[str]
    mu: np.ndarray
    sigma: np.ndarray
    q: float
    budget: int
    seed: int | None = None
    exact: dict | None = field(default=None, repr=False)  # filled by brute_force results

    @property
    def n(self) -> int:
        return len(self.tickers)

    def objective(self, x: np.ndarray) -> np.ndarray | float:
        """f(x) = mu.x - q x.Sigma.x for one bitstring (n,) or many (m, n)."""
        x = np.asarray(x, dtype=float)
        quad = np.einsum("...i,ij,...j->...", x, self.sigma, x)
        return x @ self.mu - self.q * quad

    def is_feasible(self, x: np.ndarray) -> np.ndarray | bool:
        return np.asarray(x).sum(axis=-1) == self.budget

    def to_dict(self) -> dict:
        return {
            "name": self.name, "tickers": self.tickers, "seed": self.seed,
            "q": self.q, "budget": self.budget,
            "mu": self.mu.tolist(), "sigma": self.sigma.tolist(),
            "exact": self.exact,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Instance:
        return cls(name=d["name"], tickers=list(d["tickers"]), seed=d.get("seed"),
                   q=float(d["q"]), budget=int(d["budget"]),
                   mu=np.array(d["mu"], dtype=float),
                   sigma=np.array(d["sigma"], dtype=float),
                   exact=d.get("exact"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Instance:
        return cls.from_dict(json.loads(Path(path).read_text()))


def make_instance(mu: pd.Series, sigma: pd.DataFrame, n: int, seed: int, q: float,
                  budget: int | None = None) -> Instance:
    """Pick n of the assets at random (reproducibly from (seed, n)), keeping their
    original order. With n equal to the universe size, all assets are used."""
    universe = len(mu)
    if not 1 <= n <= universe:
        raise ValueError(f"n must be between 1 and {universe}")
    if n == universe:
        idx = np.arange(universe)
    else:
        rng = np.random.default_rng([seed, n])
        idx = np.sort(rng.choice(universe, size=n, replace=False))
    budget = n // 2 if budget is None else budget
    if not 0 < budget < n:
        raise ValueError("budget must be between 1 and n-1")
    return Instance(
        name=f"n{n:02d}_s{seed}",
        tickers=[mu.index[i] for i in idx],
        mu=mu.to_numpy()[idx].astype(float),
        sigma=sigma.to_numpy()[np.ix_(idx, idx)].astype(float),
        q=float(q), budget=int(budget), seed=int(seed),
    )


# --- Bitstrings and exact solver ---------------------------------------------

def all_bitstrings(n: int) -> np.ndarray:
    """All 2^n bitstrings as rows; row k has x_i = bit i of k."""
    if n > 24:
        raise ValueError("too many bitstrings")
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)


def feasible_bitstrings(n: int, budget: int) -> np.ndarray:
    """All bitstrings with exactly `budget` ones, as rows."""
    combos = np.array(list(combinations(range(n), budget)), dtype=np.intp)
    x = np.zeros((len(combos), n), dtype=np.int8)
    x[np.arange(len(combos))[:, None], combos] = 1
    return x


@dataclass
class ExactSolution:
    x: np.ndarray          # optimal bitstring
    value: float           # f at the optimum (max over feasible x)
    second_value: float    # next-best feasible value
    worst_value: float     # min over feasible x, for approximation ratios
    n_feasible: int

    def approximation_ratio(self, value: float) -> float:
        """(f - worst) / (best - worst): 1 at the optimum, 0 at the worst feasible portfolio."""
        return (value - self.worst_value) / (self.value - self.worst_value)

    def to_dict(self, tickers: list[str]) -> dict:
        return {
            "x": self.x.tolist(),
            "assets": [t for t, b in zip(tickers, self.x) if b],
            "value": self.value, "second_value": self.second_value,
            "worst_value": self.worst_value, "n_feasible": self.n_feasible,
            # gap between best and second best, as a fraction of the feasible range
            "relative_gap": (self.value - self.second_value) / (self.value - self.worst_value),
        }


def brute_force(inst: Instance) -> ExactSolution:
    """Exact constrained optimum by enumerating all C(n, B) portfolios (n=20: ~185k)."""
    x = feasible_bitstrings(inst.n, inst.budget)
    f = inst.objective(x)
    order = np.argsort(f)
    best = order[-1]
    return ExactSolution(
        x=x[best].copy(), value=float(f[best]),
        second_value=float(f[order[-2]]) if len(f) > 1 else float(f[best]),
        worst_value=float(f[order[0]]), n_feasible=len(f),
    )


# --- QUBO -------------------------------------------------------------------

@dataclass
class QUBO:
    """Minimize  E(x) = x.Q.x + offset  over x in {0,1}^n, with Q symmetric.

    E(x) * scale is the unscaled cost  -f(x) + penalty * (sum(x) - B)^2.
    """
    Q: np.ndarray
    offset: float
    penalty: float
    scale: float

    @property
    def n(self) -> int:
        return len(self.Q)

    def energy(self, x: np.ndarray) -> np.ndarray | float:
        x = np.asarray(x, dtype=float)
        return np.einsum("...i,ij,...j->...", x, self.Q, x) + self.offset


def safe_penalty(inst: Instance) -> float:
    """Smallest penalty that the argument below proves is enough.

    Adding or removing asset i changes f by at most
        M_i = |mu_i| + q * (Sigma_ii + 2 * sum_{j != i} |Sigma_ij|).
    An x that is k assets off budget can be made feasible with k such changes, so
    its cost is at least (feasible optimum) - k*M + penalty*k^2. With penalty > M
    every infeasible x costs more than the feasible optimum.
    """
    s = np.abs(inst.sigma)
    m = np.abs(inst.mu) + inst.q * (np.diag(s) + 2 * (s.sum(axis=1) - np.diag(s)))
    return float(m.max())


def to_qubo(inst: Instance, penalty: float | None = None, penalty_factor: float = 1.1,
            normalize: bool = True) -> QUBO:
    """QUBO for  -f(x) + penalty * (sum(x) - B)^2.

    penalty: defaults to penalty_factor * safe_penalty(inst).
    normalize: divide by max |Q_ij| so coefficients are O(1) (useful for QAOA angles
    and pulse amplitudes); the minimizer is unchanged.
    """
    lam = penalty_factor * safe_penalty(inst) if penalty is None else float(penalty)
    n, b = inst.n, inst.budget
    # (1.x - B)^2 = x.(11^T).x - 2B 1.x + B^2, and x_i^2 = x_i puts linear terms on the diagonal
    Q = inst.q * inst.sigma + lam * np.ones((n, n))
    Q[np.diag_indices(n)] += -inst.mu - 2 * lam * b
    offset = lam * b**2
    scale = float(np.abs(Q).max()) if normalize else 1.0
    return QUBO(Q=Q / scale, offset=offset / scale, penalty=lam, scale=scale)


# --- Ising ------------------------------------------------------------------

@dataclass
class Ising:
    """E(z) = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j + offset,  z in {+1,-1}^n.

    Convention z_i = 1 - 2 x_i (bit 0 -> spin +1), matching Qiskit's Z eigenvalues.
    J is stored upper-triangular with a zero diagonal.
    """
    h: np.ndarray
    J: np.ndarray
    offset: float

    @property
    def n(self) -> int:
        return len(self.h)

    def energy(self, z: np.ndarray) -> np.ndarray | float:
        z = np.asarray(z, dtype=float)
        return z @ self.h + np.einsum("...i,ij,...j->...", z, self.J, z) + self.offset

    def energy_of_bits(self, x: np.ndarray) -> np.ndarray | float:
        return self.energy(1 - 2 * np.asarray(x, dtype=float))


def qubo_to_ising(qubo: QUBO) -> Ising:
    """Substitute x_i = (1 - z_i)/2. Energies are equal bitstring by bitstring."""
    Q = qubo.Q
    off_diag = Q - np.diag(np.diag(Q))
    J = np.triu(off_diag, k=1) / 2          # 2 Q_ij x_i x_j -> Q_ij/2 z_i z_j + ...
    h = -np.diag(Q) / 2 - off_diag.sum(axis=1) / 2
    offset = qubo.offset + np.diag(Q).sum() / 2 + np.triu(off_diag, k=1).sum() / 2
    return Ising(h=h, J=J, offset=float(offset))
