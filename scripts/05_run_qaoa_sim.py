"""Run QAOA (penalty x-mixer and constraint-preserving xy-mixer) on the Aer simulator.

Usage: python scripts/05_run_qaoa_sim.py [--max-n 10] [--alpha 1.0]

--alpha < 1 optimizes CVaR_alpha instead of the expectation.
Writes results/qaoa_sim.csv (or qaoa_sim_cvar<alpha>.csv) (one row per instance x mixer x depth) and prints a
summary per problem size.
"""
import argparse
import warnings

import pandas as pd

from qpb.data import PROCESSED_DIR, ROOT
from qpb.metrics import evaluate
from qpb.problem import Instance
from qpb.solvers.qaoa import qaoa

warnings.filterwarnings("ignore", category=DeprecationWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--max-n", type=int, default=10)
ap.add_argument("--alpha", type=float, default=1.0)
args = ap.parse_args()
MAX_N, ALPHA = args.max_n, args.alpha
DEPTHS = [1, 2, 3]
MIXERS = ["x", "xy"]
SHOTS = 4096

rows = []
paths = sorted((PROCESSED_DIR / "instances").glob("*.json"))
for path in paths:
    inst = Instance.load(path)
    if inst.n > MAX_N:
        continue
    for mixer in MIXERS:
        for p in DEPTHS:
            res = qaoa(inst, p=p, mixer=mixer, shots=SHOTS, seed=0, alpha=ALPHA)
            m = evaluate(res, inst)
            m.update({k: res.params[k] for k in
                      ["mixer", "p", "alpha", "p_optimal_exact", "expectation", "objective", "evals",
                       "optimize_s", "depth", "two_qubit_gates"]})
            rows.append(m)
            print(f"{inst.name} {res.solver:<18} p_opt={m['p_optimal']:.3f} "
                  f"p_feas={m['p_feasible']:.3f} best_ar={m['best_ar']:.4f} "
                  f"t={m['runtime_s']:.1f}s", flush=True)

df = pd.DataFrame(rows)
suffix = "" if ALPHA >= 1 else f"_cvar{ALPHA:g}"
out = ROOT / "results" / f"qaoa_sim{suffix}.csv"
df.to_csv(out, index=False, float_format="%.6g")

pd.set_option("display.width", 200)
summary = (df.groupby(["n", "solver"])
             .agg(p_opt=("p_optimal", "mean"), p_feas=("p_feasible", "mean"),
                  mean_ar=("mean_ar", "mean"), best_ar=("best_ar", "mean"),
                  two_qubit=("two_qubit_gates", "mean"), time_s=("runtime_s", "mean"))
             .round(3))
print("\n" + summary.to_string())
print(f"\nSaved {len(df)} rows to {out}")
