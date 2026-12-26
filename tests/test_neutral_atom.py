"""Tests for the Pulser neutral-atom solver."""
import numpy as np
import pytest

from qpb.problem import brute_force, to_qubo
from qpb.solvers.neutral_atom import (Embedding, _interactions, build_sequence,
                                      counts_to_samples, embed, ground_state_check,
                                      make_device, neutral_atom, simulate)
from test_problem import random_instance


def test_counts_to_samples_first_char_is_q0():
    assert counts_to_samples({"100": 2, "011": 1}).tolist() == [[1, 0, 0], [1, 0, 0], [0, 1, 1]]


def test_embed_respects_device_geometry():
    inst = random_instance(6, 0)
    dev = make_device("global")
    emb = embed(to_qubo(inst).Q, dev, restarts=2)
    r = np.sqrt(((emb.coords[:, None] - emb.coords[None]) ** 2).sum(-1))
    assert r[np.triu_indices(6, 1)].min() >= dev.min_atom_distance - 1e-9
    assert np.linalg.norm(emb.coords, axis=1).max() <= dev.max_radial_distance
    np.testing.assert_allclose(emb.U, _interactions(emb.coords, dev.interaction_coeff) * (1 - np.eye(6)))


def test_three_equal_interactions_embed_exactly():
    # uniform off-diagonals are realizable for 3 atoms (equilateral triangle)
    Q = np.full((3, 3), 0.5) + np.diag([-2.0, -2.0, -2.0])
    emb = embed(Q, make_device("global"), restarts=4)
    assert emb.rel_error < 1e-3


def test_embedding_energy_matches_qubo_when_exact():
    # with U = 2 kappa Q_offdiag and delta = -kappa Q_ii, H = kappa * E(x) - kappa*offset
    Q = np.array([[-1.0, 0.3], [0.3, -0.5]])
    kappa = 2.0
    emb = Embedding(coords=np.zeros((2, 2)), kappa=kappa, U=2 * kappa * (Q - np.diag(np.diag(Q))),
                    delta=-kappa * np.diag(Q), rel_error=0.0, n_clipped=0)
    x = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    np.testing.assert_allclose(emb.energy(x), kappa * np.einsum("bi,ij,bj->b", x, Q, x))


def test_dmm_sweep_sets_per_atom_detuning():
    # two far-apart atoms (no interaction): delta = [+10, -10] should end in "10"
    dev = make_device("dmm")
    coords = np.array([[-15.0, 0.0], [15.0, 0.0]])
    emb = Embedding(coords=coords, kappa=1.0, U=np.zeros((2, 2)), delta=np.array([10.0, -10.0]),
                    rel_error=0.0, n_clipped=0)
    counts = simulate(build_sequence(emb, dev, "dmm", duration=4000, omega_max=5.0), 200, 0)
    assert max(counts, key=counts.get) == "10"
    assert counts.get("10", 0) > 150


def test_ground_state_check_and_solver_run():
    inst = random_instance(4, 0)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    res = neutral_atom(inst, variant="dmm", shots=200)
    assert res.samples.total == 200
    for key in ["embed_rel_error", "gs_feasible", "gs_is_optimal", "kappa"]:
        assert key in res.params
    emb_only = neutral_atom(inst, variant="global", simulate_dynamics=False)
    assert emb_only.samples.total == 1


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        neutral_atom(random_instance(4, 0), variant="local")


# --- correlation-only encoding and post-processing ---------------------------

from qpb.solvers.base import SampleSet  # noqa: E402
from qpb.solvers.neutral_atom_corr import lagrangian_check, neutral_atom_corr  # noqa: E402
from qpb.solvers.postprocess import repair  # noqa: E402


def test_repair_makes_every_sample_feasible():
    inst = random_instance(6, 0)
    samples = SampleSet.from_samples([[1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]])
    fixed = repair(samples, inst)
    assert fixed.total == 3
    assert (fixed.bitstrings.sum(axis=1) == inst.budget).all()
    # an already-feasible sample is left alone
    assert any((row == [1, 1, 1, 0, 0, 0]).all() for row in fixed.bitstrings)


@pytest.mark.parametrize("seed", range(3))
def test_ideal_lagrangian_best_b_state_is_the_optimum(seed):
    inst = random_instance(7, seed)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    assert lagrangian_check(inst)["bestB_optimal"] is True


def test_correlation_solver_runs_and_repairs():
    inst = random_instance(4, 1)
    inst.exact = brute_force(inst).to_dict(inst.tickers)
    res = neutral_atom_corr(inst, variant="dmm", shots=200, calib_points=4, calib_shots=50)
    assert res.samples.total == 200
    assert (res.params["repaired"].bitstrings.sum(axis=1) == inst.budget).all()
    for key in ["d_end", "ideal_hull_ok", "embedded_bestB_optimal", "calib_feasible_max"]:
        assert key in res.params
