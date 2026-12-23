"""Transpile circuits for IBM backends and estimate how much noise they would see."""
from __future__ import annotations

import math


def get_backend(name: str = "ibm_fez", live: bool = False):
    """Offline snapshot (reproducible, no network) by default; the live device's
    current calibration with live=True."""
    if live:
        from qpb.credentials import ibm_service
        return ibm_service().backend(name)
    from qiskit_ibm_runtime import fake_provider
    cls = "Fake" + name.removeprefix("ibm_").capitalize()
    return getattr(fake_provider, cls)()


def transpile_for(backend, qc, optimization_level: int = 3, seed: int = 0):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=optimization_level,
                                      backend=backend, seed_transpiler=seed)
    return pm.run(qc)


def estimated_success_probability(tqc, target) -> float:
    """Product of (1 - error) over every gate and measurement, using the error
    rates of the physical qubits the transpiler chose. A rough upper bound on the
    chance a shot runs with no error; below ~0.01 the output is mostly noise."""
    log_esp = 0.0
    for inst in tqc.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qubits = tuple(tqc.find_bit(q).index for q in inst.qubits)
        try:
            props = target[name][qubits]
        except KeyError:
            continue
        if props is not None and props.error is not None:
            log_esp += math.log1p(-min(props.error, 0.999999))
    return math.exp(log_esp)


def circuit_stats(tqc, target) -> dict:
    ops = tqc.count_ops()
    two_q = sum(c for name, c in ops.items()
                if name in target.operation_names and target.operation_from_name(name).num_qubits == 2)
    return {
        "two_qubit_gates": int(two_q),
        "depth": tqc.depth(),
        "two_qubit_depth": tqc.depth(lambda i: i.operation.num_qubits == 2),
        "esp": estimated_success_probability(tqc, target),
    }
