"""Transpile QAOA circuits for an IBM device and report their real cost.

Usage: python scripts/06_transpile_ibm.py [--live] [--backend ibm_fez]

Uses the s0 instance of each size and fixed nonzero angles (the gate structure
does not depend on the angle values). Writes results/transpile_<backend>.csv.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

from qpb.data import PROCESSED_DIR, ROOT
from qpb.hardware import circuit_stats, get_backend, transpile_for
from qpb.problem import Instance, to_qubo
from qpb.solvers.qaoa import qaoa_circuit

warnings.filterwarnings("ignore", category=DeprecationWarning)
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="ibm_fez")
ap.add_argument("--live", action="store_true", help="use the live device calibration")
args = ap.parse_args()

backend = get_backend(args.backend, live=args.live)
target = backend.target
rows = []
for path in sorted((PROCESSED_DIR / "instances").glob("n*_s0.json")):
    inst = Instance.load(path)
    for mixer in ["x", "xy"]:
        qubo = to_qubo(inst) if mixer == "x" else to_qubo(inst, penalty=0.0)
        for p in [1, 2, 3]:
            angles = np.linspace(0.3, 0.7, p)
            qc = qaoa_circuit(inst, angles, angles[::-1], mixer, qubo)
            t0 = time.perf_counter()
            tqc = transpile_for(backend, qc)
            row = {"n": inst.n, "mixer": mixer, "p": p,
                   "logical_two_qubit": sum(1 for i in qc.decompose(reps=3).data
                                            if i.operation.num_qubits == 2),
                   **circuit_stats(tqc, target),
                   "transpile_s": time.perf_counter() - t0}
            rows.append(row)
            print(f"n={inst.n:>2} {mixer:<2} p={p}  CZ={row['two_qubit_gates']:>5} "
                  f"2q-depth={row['two_qubit_depth']:>4}  ESP={row['esp']:.2e}  "
                  f"({row['transpile_s']:.0f}s)", flush=True)

df = pd.DataFrame(rows)
out = ROOT / "results" / f"transpile_{backend.name}.csv"
df.to_csv(out, index=False, float_format="%.6g")
print(f"Saved {len(df)} rows to {out}")
