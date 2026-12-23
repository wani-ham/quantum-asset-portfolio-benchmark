"""Analog neutral-atom solver (Pulser): embed the QUBO in atom positions, run an
adiabatic sweep, sample the final atom states.

At the end of the sweep (Rabi frequency Omega = 0) the Rydberg Hamiltonian is
classical:
    H(x) = sum_{i<j} U_ij x_i x_j - sum_i delta_i x_i,    U_ij = C6 / r_ij^6,
with x_i = 1 for an atom in the Rydberg state (= asset held). The QUBO energy is
    E(x) = sum_{i<j} 2 Q_ij x_i x_j + sum_i Q_ii x_i,
so H = kappa * E needs  U_ij = 2 kappa Q_ij  (set by the atom positions) and
delta_i = -kappa Q_ii  (set by the detuning).

Variants:
  "global"  hardware-faithful: one global channel, so every atom gets the same
            detuning (the mean of delta_i). Per-asset returns only enter
            through the geometry.
  "dmm"     adds a detuning map modulator (per-atom detuning), so delta_i is
            encoded exactly. Pasqal's current analog device lacks it; this shows
            what local control would add.

Limitations (v1): atom positions are free, while real devices place atoms on
fixed trap layouts; noise is not modelled; exact simulation limits n to ~12.
Bit order: atom "q{i}" is asset i; Pulser bitstrings list q0 first.
"""
from __future__ import annotations

import dataclasses
import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qpb.problem import Instance, all_bitstrings, to_qubo
from qpb.solvers.base import SampleSet, SolverResult

VARIANTS = ("global", "dmm")


def make_device(variant: str):
    """AnalogDevice limits (C6, spacing, amplitudes) as a virtual device, with a
    DMM added for the dmm variant. Free atom positions are allowed (no layout)."""
    from pulser.channels.dmm import DMM
    from pulser.devices import AnalogDevice
    max_det = AnalogDevice.channels["rydberg_global"].max_abs_detuning
    dmms = (DMM(bottom_detuning=-max_det),) if variant == "dmm" else ()
    return dataclasses.replace(AnalogDevice.to_virtual(), dmm_objects=dmms,
                               requires_layout=False)


# --- Embedding ---------------------------------------------------------------

@dataclass
class Embedding:
    coords: np.ndarray     # (n, 2) atom positions in micrometres
    kappa: float           # rad/us per unit of QUBO energy
    U: np.ndarray          # (n, n) realized interactions, zero diagonal
    delta: np.ndarray      # (n,) target detunings  -kappa * Q_ii
    rel_error: float       # ||U - 2 kappa Q_offdiag|| / ||2 kappa Q_offdiag||
    n_clipped: int         # negative off-diagonal QUBO entries set to 0

    def energy(self, x: np.ndarray, delta: np.ndarray | None = None) -> np.ndarray:
        """Classical end-of-sweep energy for bitstrings x (m, n)."""
        x = np.asarray(x, dtype=float)
        d = self.delta if delta is None else delta
        return 0.5 * np.einsum("...i,ij,...j->...", x, self.U, x) - x @ d


def _interactions(coords: np.ndarray, c6: float) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    r2 = (diff**2).sum(-1)
    np.fill_diagonal(r2, np.inf)
    return c6 / r2**3


def _separate(coords: np.ndarray, d_min: float, iters: int = 5000) -> np.ndarray:
    """Push apart only the pairs closer than d_min (the soft penalty in the fit
    leaves small violations), moving each atom of a pair by half the shortfall."""
    coords = coords.copy()
    target = d_min * 1.0005
    rng = np.random.default_rng(0)
    for _ in range(iters):
        diff = coords[:, None, :] - coords[None, :, :]
        r = np.sqrt((diff**2).sum(-1))
        np.fill_diagonal(r, np.inf)
        if r.min() < 1e-6:          # coincident atoms have no direction to push along
            coords += rng.normal(0, 1e-3 * d_min, coords.shape)
            continue
        short = np.clip(target - r, 0, None)
        if short.max() < 1e-9:     # target has a 0.05% margin over d_min
            return coords
        unit = diff / np.maximum(r, 1e-9)[..., None]
        coords += 0.5 * (short[..., None] * unit).sum(axis=1)
    raise RuntimeError("could not satisfy the minimum atom spacing")


def embed(Q: np.ndarray, device, restarts: int = 8, seed: int = 0,
          det_fraction: float = 0.8, min_kappa_fraction: float = 0.3) -> Embedding:
    """Fit atom positions and kappa so that C6/r^6 matches 2*kappa*Q_ij.

    kappa is capped so the largest |delta_i| uses at most `det_fraction` of the
    device's detuning range, and kept above `min_kappa_fraction` of that cap. Minimum spacing and maximum radius are enforced by
    penalties, then exactly by rescaling/centering.
    """
    n = len(Q)
    c6 = device.interaction_coeff
    d_min, r_max = device.min_atom_distance, device.max_radial_distance
    max_det = device.channels["rydberg_global"].max_abs_detuning

    target = 2 * (Q - np.diag(np.diag(Q)))
    n_clipped = int((target[np.triu_indices(n, 1)] < 0).sum())
    target = np.clip(target, 0, None)
    iu = np.triu_indices(n, 1)
    t_vec = target[iu]
    kappa_max = det_fraction * max_det / max(np.abs(np.diag(Q)).max(), 1e-12)
    # Interactions above C6/d_min^6 are unreachable; keep kappa where targets fit.
    kappa_max = min(kappa_max, c6 / d_min**6 / max(t_vec.max(), 1e-12))
    kappa_min = min_kappa_fraction * kappa_max

    def unpack(z):
        return z[:-1].reshape(n, 2), np.exp(z[-1])

    def loss(z, weight=10.0):
        coords, kappa = unpack(z)
        U = _interactions(coords, c6)[iu]
        goal = kappa * t_vec
        err = ((U - goal) ** 2).sum() / max((goal**2).sum(), 1e-12)
        diff = coords[:, None, :] - coords[None, :, :]
        r = np.sqrt((diff**2).sum(-1))[iu]
        rad = np.linalg.norm(coords - coords.mean(0), axis=1)
        pen = (np.clip(d_min - r, 0, None) ** 2).sum() + (np.clip(rad - r_max, 0, None) ** 2).sum()
        return err + weight * pen

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        kappa0 = kappa_max * rng.uniform(min_kappa_fraction, 1.0)
        r0 = (c6 / (kappa0 * max(t_vec.mean(), 1e-12))) ** (1 / 6)  # typical spacing
        coords0 = rng.uniform(-1, 1, (n, 2)) * r0 * np.sqrt(n) / 2
        z0 = np.concatenate([coords0.ravel(), [np.log(kappa0)]])
        # the relative error ignores overall scale, so keep kappa near its cap:
        # a small kappa shrinks all energies below Omega and the sweep can't resolve them
        bounds = [(-r_max, r_max)] * (2 * n) + [(np.log(kappa_min), np.log(kappa_max))]
        res = minimize(loss, z0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 3000, "maxfun": 200000})
        if best is None or res.fun < best.fun:
            best = res

    coords, kappa = unpack(best.x)
    # polish: separate the atoms, re-fit from there with a strong spacing penalty,
    # then separate again (now only tiny moves are needed)
    coords = _separate(coords - coords.mean(0), d_min)
    z = np.concatenate([coords.ravel(), [np.log(kappa)]])
    res = minimize(loss, z, args=(1000.0,), method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 3000, "maxfun": 200000})
    coords, kappa = unpack(res.x)
    coords = _separate(coords - coords.mean(0), d_min)
    coords = coords - coords.mean(0)
    rad = np.linalg.norm(coords, axis=1).max()
    if rad > r_max:
        raise RuntimeError(f"embedding does not fit the device (radius {rad:.1f} um)")
    U = _interactions(coords, c6)
    np.fill_diagonal(U, 0.0)
    goal = kappa * t_vec
    rel = float(np.linalg.norm(U[iu] - goal) / max(np.linalg.norm(goal), 1e-12))
    return Embedding(coords=coords, kappa=float(kappa), U=U,
                     delta=-kappa * np.diag(Q), rel_error=rel, n_clipped=n_clipped)


def ground_state_check(inst: Instance, emb: Embedding, variant: str) -> dict:
    """Lowest-energy bitstring of the embedded classical Hamiltonian, scored
    against the exact optimum: tells whether the embedding preserved the answer
    before any dynamics are simulated."""
    delta = emb.delta if variant == "dmm" else np.full(inst.n, emb.delta.mean())
    x = all_bitstrings(inst.n)
    e = np.concatenate([emb.energy(chunk, delta) for chunk in np.array_split(x, max(1, len(x) // 65536))])
    gs = x[np.argmin(e)]
    out = {"gs_feasible": bool(inst.is_feasible(gs)), "gs_is_optimal": False, "gs_ar": np.nan}
    if inst.exact is not None and out["gs_feasible"]:
        ex = inst.exact
        out["gs_is_optimal"] = bool((gs == np.array(ex["x"])).all())
        out["gs_ar"] = float((inst.objective(gs) - ex["worst_value"]) / (ex["value"] - ex["worst_value"]))
    return out


# --- Pulse sequence and simulation -------------------------------------------

def build_sequence(emb: Embedding, device, variant: str, duration: int = 6000,
                   omega_max: float | None = None):
    """Adiabatic sweep: Omega 0 -> omega_max -> 0 (smooth), global detuning
    linear from -delta_end to delta_end. Default omega_max: half the mean target
    detuning (capped at 80% of the device maximum), so the drive matches the energy
    scale of the problem. Default duration: the device maximum, 6 us. dmm variant: delta_end = max delta_i and a
    per-atom ramp 0 -> -(delta_end - delta_i) brings each atom to delta_i."""
    from pulser import Pulse, Register, Sequence
    from pulser.waveforms import InterpolatedWaveform

    ch = device.channels["rydberg_global"]
    if omega_max is None:
        omega_max = float(min(0.8 * ch.max_amp, 0.5 * abs(emb.delta.mean())))
    reg = Register.from_coordinates(emb.coords, prefix="q", center=False)
    seq = Sequence(reg, device)
    seq.declare_channel("ryd", "rydberg_global")

    if variant == "global":
        d_end = float(emb.delta.mean())
    else:
        d_end = float(emb.delta.max())
        offsets = d_end - emb.delta                        # >= 0
        span = float(offsets.max())
        if span > 1e-9:
            weights = {f"q{i}": float(o / span) for i, o in enumerate(offsets)}
            seq.config_detuning_map(reg.define_detuning_map(weights), "dmm_0")
            seq.add_dmm_detuning(InterpolatedWaveform(duration, [0.0, -span]), "dmm_0")
    d_end = float(np.clip(d_end, -ch.max_abs_detuning, ch.max_abs_detuning))
    amp = InterpolatedWaveform(duration, [1e-9, omega_max, 1e-9])
    det = InterpolatedWaveform(duration, [-abs(d_end), d_end])
    seq.add(Pulse(amp, det, 0.0), "ryd", protocol="no-delay")
    return seq


def simulate(seq, shots: int, seed: int) -> dict[str, int]:
    from pulser.backend import BitStrings
    from pulser_simulation import QutipBackendV2, QutipConfig
    np.random.seed(seed)  # BitStrings sampling uses numpy's global RNG
    cfg = QutipConfig(observables=[BitStrings(num_shots=shots)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = QutipBackendV2(seq, config=cfg).run()
    return dict(res.final_bitstrings)


def counts_to_samples(counts: dict[str, int]) -> np.ndarray:
    rows = []
    for key, c in counts.items():
        rows.extend([[int(ch) for ch in key]] * c)   # first character is q0
    return np.array(rows, dtype=np.int8)


# --- Solver ------------------------------------------------------------------

def neutral_atom(inst: Instance, variant: str = "global", duration: int = 6000,
                 omega_max: float | None = None, shots: int = 1000, seed: int = 0,
                 penalty_factor: float = 1.1, simulate_dynamics: bool = True) -> SolverResult:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    t0 = time.perf_counter()
    device = make_device(variant)
    qubo = to_qubo(inst, penalty_factor=penalty_factor)
    emb = embed(qubo.Q, device, seed=seed)
    check = ground_state_check(inst, emb, variant)
    params = {"variant": variant, "duration_ns": duration, "shots": shots, "seed": seed,
              "kappa": emb.kappa, "embed_rel_error": emb.rel_error,
              "n_clipped": emb.n_clipped, "coords": emb.coords.round(3).tolist(), **check}
    if simulate_dynamics:
        seq = build_sequence(emb, device, variant, duration, omega_max)
        samples = counts_to_samples(simulate(seq, shots, seed))
    else:   # embedding study only: report the embedded ground state as one sample
        x = all_bitstrings(inst.n)
        d = emb.delta if variant == "dmm" else np.full(inst.n, emb.delta.mean())
        samples = x[np.argmin(emb.energy(x, d))][None, :]
    return SolverResult(f"pulser_{variant}", inst.name, SampleSet.from_samples(samples),
                        time.perf_counter() - t0, params)
