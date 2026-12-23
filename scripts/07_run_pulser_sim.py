"""Run the Pulser neutral-atom solver (global and dmm variants).

Usage: python scripts/07_run_pulser_sim.py [--max-dynamics-n 10]

For every instance: embed the QUBO in atom positions and check the embedded
ground state against the exact optimum (cheap, all n). For n <= max-dynamics-n
also simulate the adiabatic sweep with QuTiP and sample 1000 shots.
Writes results/pulser_sim.csv.
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from qpb.data import PROCESSED_DIR, ROOT
from qpb.metrics import evaluate
from qpb.problem import Instance
from qpb.solvers.neutral_atom import neutral_atom

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--max-dynamics-n", type=int, default=10)
args = ap.parse_args()

rows = []
for path in sorted((PROCESSED_DIR / "instances").glob("*.json")):
    inst = Instance.load(path)
    for variant in ["global", "dmm"]:
        dyn = inst.n <= args.max_dynamics_n
        res = neutral_atom(inst, variant=variant, simulate_dynamics=dyn)
        m = evaluate(res, inst) if dyn else {"solver": res.solver, "instance": inst.name,
                                             "n": inst.n, "runtime_s": res.runtime_s}
        m.update({k: res.params[k] for k in
                  ["variant", "kappa", "embed_rel_error", "n_clipped",
                   "gs_feasible", "gs_is_optimal", "gs_ar"]})
        m["dynamics"] = dyn
        rows.append(m)
        print(f"{inst.name} {variant:<6} embed_err={m['embed_rel_error']:.2f} "
              f"gs_opt={m['gs_is_optimal']!s:<5} gs_feas={m['gs_feasible']!s:<5}"
              + (f" p_opt={m['p_optimal']:.3f} p_feas={m['p_feasible']:.3f}" if dyn else ""),
              flush=True)

df = pd.DataFrame(rows)
out = ROOT / "results" / "pulser_sim.csv"
df.to_csv(out, index=False, float_format="%.6g")

pd.set_option("display.width", 200)
agg = {"embed_err": ("embed_rel_error", "mean"), "gs_feasible": ("gs_feasible", "mean"),
       "gs_optimal": ("gs_is_optimal", "mean")}
if "p_optimal" in df:
    agg |= {"p_opt": ("p_optimal", "mean"), "p_feas": ("p_feasible", "mean"),
            "mean_ar": ("mean_ar", "mean")}
print("\n" + df.groupby(["n", "variant"]).agg(**agg).round(3).to_string())
print(f"\nSaved {len(df)} rows to {out}")
