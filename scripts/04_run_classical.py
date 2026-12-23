"""Run the classical baselines on every instance.

Writes results/classical.csv (one row per solver x instance) and prints a
summary per problem size.
"""
import pandas as pd

from qpb.data import PROCESSED_DIR, ROOT
from qpb.metrics import evaluate
from qpb.problem import Instance
from qpb.solvers.classical import exact, greedy, sa_qubo, sa_swap

SOLVERS = [exact, greedy, sa_qubo, sa_swap]

rows = []
for path in sorted((PROCESSED_DIR / "instances").glob("*.json")):
    inst = Instance.load(path)
    for solver in SOLVERS:
        rows.append(evaluate(solver(inst), inst))
    print(f"{inst.name} done", end="\r")

df = pd.DataFrame(rows)
out = ROOT / "results" / "classical.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False, float_format="%.6g")

summary = (df.groupby(["n", "solver"])
             .agg(found_opt=("found_optimal", "mean"), p_opt=("p_optimal", "mean"),
                  best_ar=("best_ar", "mean"), min_best_ar=("best_ar", "min"),
                  runtime_s=("runtime_s", "mean"))
             .unstack("solver"))
pd.set_option("display.width", 200)
for metric in ["found_opt", "p_opt", "best_ar", "min_best_ar", "runtime_s"]:
    print(f"\n{metric} (mean over instances)" if metric != "min_best_ar"
          else f"\n{metric} (worst instance)")
    print(summary[metric][[s.__name__ for s in SOLVERS]].round(4).to_string())
print(f"\nSaved {len(df)} rows to {out}")
