"""Classical baselines: exact, greedy, simulated annealing (QUBO and swap moves)."""
from __future__ import annotations

import time

import numpy as np

from qpb.problem import Instance, brute_force, to_qubo
from qpb.solvers.base import SampleSet, SolverResult


def exact(inst: Instance) -> SolverResult:
    """Brute-force enumeration of all C(n, B) portfolios."""
    t0 = time.perf_counter()
    sol = brute_force(inst)
    return SolverResult("exact", inst.name, SampleSet.from_samples(sol.x),
                        time.perf_counter() - t0)


def greedy(inst: Instance) -> SolverResult:
    """Start empty; repeatedly add the asset that raises f the most, until B are held."""
    t0 = time.perf_counter()
    x = np.zeros(inst.n, dtype=np.int8)
    for _ in range(inst.budget):
        cand = np.flatnonzero(x == 0)
        trial = np.tile(x, (len(cand), 1))
        trial[np.arange(len(cand)), cand] = 1
        x = trial[np.argmax(inst.objective(trial))]
    return SolverResult("greedy", inst.name, SampleSet.from_samples(x),
                        time.perf_counter() - t0)


def _geometric(t_start: float, t_end: float, steps: int) -> np.ndarray:
    return t_start * (t_end / t_start) ** (np.arange(steps) / max(steps - 1, 1))


def sa_qubo(inst: Instance, reads: int = 100, sweeps: int = 1000, seed: int = 0,
            t_end_ratio: float = 1e-3, penalty_factor: float = 1.1) -> SolverResult:
    """Simulated annealing with single-bit flips on the penalty QUBO (the same
    landscape the quantum solvers see). Runs `reads` independent chains in parallel;
    each sweep proposes a flip of every bit once, in random order.

    The start temperature is the median |dE| of single flips at random bitstrings,
    so roughly a third of typical uphill moves are accepted at first.

    Expect this to do poorly at larger n: with a safe penalty every feasible
    bitstring is a local minimum under single flips, and the barrier between them
    (~penalty) is about as large as the spread of f, so chains freeze before they
    can tell portfolios apart. It is kept as a control with the same landscape as
    the quantum solvers; sa_swap is the strong classical annealer.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    qubo = to_qubo(inst, penalty_factor=penalty_factor)
    Q, n = qubo.Q, inst.n
    diag = np.diag(Q)

    x = rng.integers(0, 2, size=(reads, n)).astype(float)
    field = x @ Q                                   # field[r, i] = (Q x_r)_i
    # dE of flipping bit i: (1 - 2 x_i) * (Q_ii + 2 * sum_{j != i} Q_ij x_j)
    dE0 = (1 - 2 * x) * (diag + 2 * (field - diag * x))
    t_start = float(np.median(np.abs(dE0)))
    temps = _geometric(t_start, t_start * t_end_ratio, sweeps)

    for T in temps:
        for i in rng.permutation(n):
            xi = x[:, i]
            dE = (1 - 2 * xi) * (diag[i] + 2 * (field[:, i] - diag[i] * xi))
            accept = (dE <= 0) | (rng.random(reads) < np.exp(-np.maximum(dE, 0) / T))
            if accept.any():
                step = np.where(accept, 1 - 2 * xi, 0.0)   # +1 turns on, -1 turns off
                x[:, i] += step
                field += step[:, None] * Q[i][None, :]
    return SolverResult("sa_qubo", inst.name, SampleSet.from_samples(x.astype(np.int8)),
                        time.perf_counter() - t0,
                        {"reads": reads, "sweeps": sweeps, "seed": seed,
                         "t_start": t_start, "t_end_ratio": t_end_ratio,
                         "penalty_factor": penalty_factor})


def sa_swap(inst: Instance, reads: int = 100, sweeps: int = 1000, seed: int = 0,
            t_end_ratio: float = 1e-3) -> SolverResult:
    """Simulated annealing that stays feasible: each move swaps one held asset for
    one not held, so sum(x) = B always. `sweeps * n` moves per chain.

    For a swap i -> j (i out, j in), with g = Sigma x:
        df = mu_j - mu_i - q * (2 (g_j - g_i) + Sigma_ii + Sigma_jj - 2 Sigma_ij)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n, b, mu, S, q = inst.n, inst.budget, inst.mu, inst.sigma, inst.q
    rows = np.arange(reads)

    # random feasible start: first b of a random permutation are held
    perm = np.argsort(rng.random((reads, n)), axis=1)
    inside, outside = perm[:, :b].copy(), perm[:, b:].copy()
    x = np.zeros((reads, n))
    x[rows[:, None], inside] = 1
    g = x @ S

    def propose():
        a = rng.integers(0, b, reads)
        c = rng.integers(0, n - b, reads)
        i, j = inside[rows, a], outside[rows, c]
        df = (mu[j] - mu[i]
              - q * (2 * (g[rows, j] - g[rows, i]) + S[i, i] + S[j, j] - 2 * S[i, j]))
        return a, c, i, j, df

    t_start = float(np.median(np.abs(propose()[-1])))
    temps = _geometric(t_start, t_start * t_end_ratio, sweeps)

    for T in temps:
        for _ in range(n):
            a, c, i, j, df = propose()
            accept = (df >= 0) | (rng.random(reads) < np.exp(np.minimum(df, 0) / T))
            r = rows[accept]
            if len(r):
                ii, jj = i[accept], j[accept]
                inside[r, a[accept]], outside[r, c[accept]] = jj, ii
                x[r, ii], x[r, jj] = 0, 1
                g[r] += S[jj] - S[ii]
    return SolverResult("sa_swap", inst.name, SampleSet.from_samples(x.astype(np.int8)),
                        time.perf_counter() - t0,
                        {"reads": reads, "sweeps": sweeps, "seed": seed,
                         "t_start": t_start, "t_end_ratio": t_end_ratio})
