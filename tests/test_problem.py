"""Tests for qpb.problem on synthetic data."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from qpb.problem import (Instance, all_bitstrings, brute_force, feasible_bitstrings,
                         make_instance, qubo_to_ising, safe_penalty, to_qubo)


def synthetic_universe(n=12, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) * 0.2
    sigma = a @ a.T / n + np.diag(rng.uniform(0.02, 0.1, n))
    tickers = [f"T{i}" for i in range(n)]
    mu = pd.Series(rng.normal(0.1, 0.15, n), index=tickers, name="mu")
    return mu, pd.DataFrame(sigma, index=tickers, columns=tickers)


def random_instance(n, seed, q=0.5):
    mu, sigma = synthetic_universe(12, seed)
    return make_instance(mu, sigma, n, seed=seed, q=q)


def test_objective_matches_formula():
    inst = random_instance(5, 0)
    x = np.array([1, 0, 1, 1, 0])
    expected = inst.mu @ x - inst.q * x @ inst.sigma @ x
    assert inst.objective(x) == pytest.approx(expected)
    batch = np.array([x, 1 - x])
    np.testing.assert_allclose(inst.objective(batch), [inst.objective(x), inst.objective(1 - x)])


def test_make_instance_is_reproducible_subset():
    mu, sigma = synthetic_universe(12)
    a = make_instance(mu, sigma, 6, seed=3, q=0.5)
    b = make_instance(mu, sigma, 6, seed=3, q=0.5)
    c = make_instance(mu, sigma, 6, seed=4, q=0.5)
    assert a.tickers == b.tickers and a.tickers != c.tickers
    assert a.tickers == sorted(a.tickers, key=list(mu.index).index)  # original order kept
    i = [list(mu.index).index(t) for t in a.tickers]
    np.testing.assert_array_equal(a.sigma, sigma.to_numpy()[np.ix_(i, i)])
    assert a.budget == 3
    full = make_instance(mu, sigma, 12, seed=7, q=0.5)
    assert full.tickers == list(mu.index)


def test_bitstring_enumeration():
    assert all_bitstrings(3).tolist()[:4] == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    f = feasible_bitstrings(6, 2)
    assert len(f) == 15 and (f.sum(axis=1) == 2).all()
    assert len({tuple(r) for r in f}) == 15


def test_brute_force_matches_naive_loop():
    inst = random_instance(8, 1)
    best = max(combinations(range(8), 4),
               key=lambda s: inst.objective(np.isin(np.arange(8), s).astype(int)))
    sol = brute_force(inst)
    assert set(np.flatnonzero(sol.x)) == set(best)
    assert sol.worst_value <= sol.second_value <= sol.value
    assert sol.approximation_ratio(sol.value) == pytest.approx(1.0)
    assert sol.approximation_ratio(sol.worst_value) == pytest.approx(0.0)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n", [4, 7, 10])
def test_qubo_minimum_is_constrained_optimum(n, seed):
    inst = random_instance(n, seed)
    qubo = to_qubo(inst)
    x = all_bitstrings(n)
    e = qubo.energy(x)
    # on feasible bitstrings the QUBO is exactly -f (up to scale)
    feas = inst.is_feasible(x)
    np.testing.assert_allclose(e[feas] * qubo.scale, -inst.objective(x[feas]), atol=1e-10)
    # the global QUBO minimum is feasible and equals the brute-force optimum
    best = x[np.argmin(e)]
    assert inst.is_feasible(best)
    np.testing.assert_array_equal(best, brute_force(inst).x)
    # every infeasible bitstring costs more than the feasible optimum
    assert e[~feas].min() > e[feas].min()


def test_qubo_is_normalized():
    qubo = to_qubo(random_instance(8, 2))
    assert np.abs(qubo.Q).max() == pytest.approx(1.0)
    np.testing.assert_allclose(qubo.Q, qubo.Q.T)


def test_too_small_penalty_can_break_constraint():
    # sanity check that the penalty matters: with all-positive returns and no
    # penalty, holding everything is best
    inst = random_instance(6, 0, q=0.0)
    inst.mu = np.abs(inst.mu) + 0.1
    qubo = to_qubo(inst, penalty=0.0)
    x = all_bitstrings(6)
    assert not inst.is_feasible(x[np.argmin(qubo.energy(x))])
    assert safe_penalty(inst) > 0


@pytest.mark.parametrize("n", [3, 6, 9])
def test_ising_energy_equals_qubo_energy(n):
    qubo = to_qubo(random_instance(n, n))
    ising = qubo_to_ising(qubo)
    x = all_bitstrings(n)
    np.testing.assert_allclose(ising.energy_of_bits(x), qubo.energy(x), atol=1e-10)
    assert np.allclose(np.tril(ising.J), 0)


def test_json_roundtrip(tmp_path):
    inst = random_instance(6, 0)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    path = tmp_path / "i.json"
    inst.save(path)
    back = Instance.load(path)
    assert back.tickers == inst.tickers and back.budget == inst.budget
    np.testing.assert_allclose(back.sigma, inst.sigma)
    assert back.exact == inst.exact
