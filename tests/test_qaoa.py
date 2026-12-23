"""Tests for QAOA: numpy simulation must match the Qiskit circuits exactly."""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qpb.metrics import evaluate
from qpb.problem import brute_force
from qpb.solvers.qaoa import (build_problem, counts_to_samples, cvar_from_probs, dicke_circuit,
                              dicke_vector, qaoa, qaoa_circuit, ring_pairs)
from test_problem import random_instance


def fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


@pytest.mark.parametrize("n,k", [(2, 1), (3, 1), (4, 2), (5, 2), (5, 3), (6, 3), (7, 2)])
def test_dicke_circuit_prepares_dicke_state(n, k):
    sv = Statevector(dicke_circuit(n, k)).data
    assert fidelity(sv, dicke_vector(n, k)) == pytest.approx(1.0, abs=1e-10)


def test_ring_pairs_cover_ring():
    assert sorted(tuple(sorted(p)) for p in ring_pairs(5)) == [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)]
    assert ring_pairs(2) == [(0, 1)]


@pytest.mark.parametrize("mixer", ["x", "xy"])
@pytest.mark.parametrize("n", [4, 5])
def test_numpy_state_matches_qiskit_circuit(mixer, n):
    inst = random_instance(n, n)
    prob, qubo = build_problem(inst, mixer)
    rng = np.random.default_rng(1)
    gammas, betas = rng.uniform(0, 1, 3), rng.uniform(0, np.pi, 3)
    qc = qaoa_circuit(inst, gammas, betas, mixer, qubo, measure=False)
    assert fidelity(Statevector(qc).data, prob.state(gammas, betas)) == pytest.approx(1.0, abs=1e-9)


def test_xy_mixer_stays_feasible():
    inst = random_instance(6, 0)
    prob, _ = build_problem(inst, "xy")
    psi = prob.state([0.7, 0.2], [0.4, 1.1])
    weights = np.array([bin(k).count("1") for k in range(2**6)])
    assert np.abs(psi[weights != inst.budget]).max() < 1e-12
    assert np.linalg.norm(psi) == pytest.approx(1.0)


def test_zero_angles_give_initial_distribution():
    inst = random_instance(5, 0)
    prob, _ = build_problem(inst, "x")
    assert prob.expectation([0.0], [0.0]) == pytest.approx(prob.energies.mean())


def test_counts_to_samples_reverses_qiskit_order():
    s = counts_to_samples({"001": 2, "110": 1}, 3)   # "001" means qubit 0 = 1
    assert s.tolist() == [[1, 0, 0], [1, 0, 0], [0, 1, 1]]


@pytest.mark.parametrize("mixer", ["x", "xy"])
def test_qaoa_optimizes_and_samples_consistently(mixer):
    # What QAOA guarantees: optimized angles lower <E> below the starting state's,
    # and the sampled circuit reproduces the ideal state's statistics. (A higher
    # chance of the exact optimum is NOT guaranteed: <E> can improve by moving
    # weight onto near-optimal portfolios.)
    inst = random_instance(6, 2)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    res = qaoa(inst, p=2, mixer=mixer, shots=4000)
    prob, _ = build_problem(inst, mixer)
    start = np.abs(prob.initial_state()) ** 2 @ prob.energies
    assert res.params["expectation"] < start - 1e-3
    m = evaluate(res, inst)
    assert m["p_optimal"] == pytest.approx(res.params["p_optimal_exact"], abs=0.03)
    if mixer == "xy":
        assert m["p_feasible"] == 1.0


def test_cvar_from_probs():
    e = np.array([3.0, 1.0, 2.0, 0.0])
    p = np.array([0.4, 0.3, 0.2, 0.1])
    assert cvar_from_probs(p, e, 1.0) == pytest.approx(p @ e)
    assert cvar_from_probs(p, e, 0.1) == pytest.approx(0.0)          # only the best state
    assert cvar_from_probs(p, e, 0.2) == pytest.approx((0.1 * 0 + 0.1 * 1) / 0.2)  # partial
    with pytest.raises(ValueError):
        cvar_from_probs(p, e, 0.0)


def test_cvar_qaoa_runs_and_reports_both_objectives():
    inst = random_instance(5, 1)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    res = qaoa(inst, p=1, mixer="xy", shots=500, alpha=0.2, sampler="statevector")
    assert res.solver == "qaoa_xy_p1_cvar0.2"
    # CVaR of the lowest 20% is at most the full expectation
    assert res.params["objective"] <= res.params["expectation"] + 1e-12
