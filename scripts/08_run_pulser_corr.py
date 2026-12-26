"""Run the correlation-only neutral-atom encoding (global and dmm variants).

Usage: python scripts/08_run_pulser_corr.py [--max-dynamics-n 10]

All n: embedding and Lagrangian diagnostics. n <= max-dynamics-n: calibrate the
global detuning from samples, simulate, and score raw and repaired samples.
Writes results/pulser_corr.csv.
"""
import argparse
import warnings

import pandas as pd

from qpb.data import PROCESSED_DIR, ROOT
from qpb.metrics import evaluate
from qpb.problem import Instance
from qpb.solvers.base import SolverResult
from qpb.solvers.neutral_atom_corr import neutral_atom_corr

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--max-dynamics-n", type=int, default=10)
args = ap.parse_args()

DIAG = ["variant", "kappa", "embed_rel_error", "n_clipped", "ideal_hull_ok",
        "embedded_hull_ok", "embedded_bestB_optimal"]
rows = []
for path in sorted((PROCESSED_DIR / "instances").glob("*.json")):
    inst = Instance.load(path)
    for variant in ["global", "dmm"]:
        dyn = inst.n <= args.max_dynamics_n
        res = neutral_atom_corr(inst, variant=variant, simulate_dynamics=dyn)
        row = {"solver": res.solver, "instance": inst.name, "n": inst.n,
               "dynamics": dyn, **{k: res.params[k] for k in DIAG}}
        if dyn:
            raw = evaluate(res, inst)
            fixed = evaluate(SolverResult(res.solver, inst.name, res.params["repaired"], 0.0), inst)
            row |= {k: raw[k] for k in ["p_optimal", "p_feasible", "mean_ar", "best_ar", "runtime_s"]}
            row |= {f"repaired_{k}": fixed[k] for k in ["p_optimal", "mean_ar"]}
            row |= {k: res.params[k] for k in ["d_end", "calib_feasible_max", "calibration_shots"]}
            print(f"{inst.name} {variant:<6} p_feas={row['p_feasible']:.3f} p_opt={row['p_optimal']:.3f} "
                  f"repaired p_opt={row['repaired_p_optimal']:.3f} mean_ar={row['repaired_mean_ar']:.3f}",
                  flush=True)
        rows.append(row)

df = pd.DataFrame(rows)
out = ROOT / "results" / "pulser_corr.csv"
df.to_csv(out, index=False, float_format="%.6g")

pd.set_option("display.width", 220)
d = df[df.dynamics]
print("\n" + d.groupby(["n", "variant"]).agg(
    embed_err=("embed_rel_error", "mean"), bestB_opt=("embedded_bestB_optimal", "mean"),
    p_feas=("p_feasible", "mean"), p_opt=("p_optimal", "mean"),
    rep_p_opt=("repaired_p_optimal", "mean"), rep_mean_ar=("repaired_mean_ar", "mean"),
    raw_mean_ar=("mean_ar", "mean")).round(3).to_string())
print(f"\nSaved {len(df)} rows to {out}")
