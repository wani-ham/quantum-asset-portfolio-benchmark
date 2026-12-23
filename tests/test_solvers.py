"""Tests for the classical solvers and metrics (synthetic instances)."""
import numpy as np
import pytest

from qpb.metrics import evaluate
from qpb.problem import brute_force
from qpb.solvers.base import SampleSet, SolverResult
from qpb.solvers.classical import exact, greedy, sa_qubo, sa_swap
from test_problem import random_instance


def with_exact(inst):
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    return inst


def test_sampleset_counts_duplicates():
    s = SampleSet.from_samples([[1, 0], [0, 1], [1, 0]])
    assert s.total == 3
    assert dict(zip(map(tuple, s.bitstrings.tolist()), s.counts.tolist())) == {(1, 0): 2, (0, 1): 1}
    np.testing.assert_allclose(s.probabilities.sum(), 1.0)


def test_metrics_on_hand_built_samples():
    inst = with_exact(random_instance(6, 0))
    opt = np.array(inst.exact["x"])
    infeasible = np.ones(6, dtype=int)
    other = np.roll(opt, 1)            # same budget, different portfolio
    res = SolverResult("fake", inst.name, SampleSet.from_samples([opt, opt, other, infeasible]), 0.0)
    m = evaluate(res, inst)
    assert m["p_optimal"] == pytest.approx(0.5)
    assert m["p_feasible"] == pytest.approx(0.75)
    assert m["found_optimal"] and m["best_ar"] == pytest.approx(1.0)
    ar_other = (inst.objective(other) - inst.exact["worst_value"]) / (
        inst.exact["value"] - inst.exact["worst_value"])
    assert m["mean_ar"] == pytest.approx((2 * 1.0 + ar_other) / 3)


def test_metrics_with_no_feasible_samples():
    inst = with_exact(random_instance(4, 0))
    res = SolverResult("fake", inst.name, SampleSet.from_samples(np.ones(4, dtype=int)), 0.0)
    m = evaluate(res, inst)
    assert m["p_feasible"] == 0 and np.isnan(m["best_ar"])


@pytest.mark.parametrize("seed", range(3))
def test_exact_and_greedy(seed):
    inst = with_exact(random_instance(8, seed))
    assert evaluate(exact(inst), inst)["p_optimal"] == 1.0
    g = evaluate(greedy(inst), inst)
    assert g["p_feasible"] == 1.0 and g["samples"] == 1


@pytest.mark.parametrize("seed", range(3))
def test_sa_swap_stays_feasible_and_finds_optimum(seed):
    inst = with_exact(random_instance(10, seed))
    m = evaluate(sa_swap(inst, reads=20, sweeps=200, seed=seed), inst)
    assert m["p_feasible"] == 1.0
    assert m["found_optimal"]
    assert m["samples"] == 20


def test_sa_qubo_solves_small_instance():
    inst = with_exact(random_instance(4, 0))
    m = evaluate(sa_qubo(inst, reads=50, sweeps=300), inst)
    assert m["found_optimal"]


def test_sa_is_reproducible():
    inst = with_exact(random_instance(8, 1))
    a, b = sa_swap(inst, reads=10, sweeps=50, seed=5), sa_swap(inst, reads=10, sweeps=50, seed=5)
    np.testing.assert_array_equal(a.samples.bitstrings, b.samples.bitstrings)
    np.testing.assert_array_equal(a.samples.counts, b.samples.counts)
