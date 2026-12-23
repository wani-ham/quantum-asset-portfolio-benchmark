"""Build problem instances from data/processed and solve each exactly.

Writes data/processed/instances/<name>.json (committed to git), each with the
instance data and its brute-force optimum under "exact".
"""
import time
from pathlib import Path

import yaml

from qpb.data import PROCESSED_DIR, ROOT, load_processed
from qpb.problem import brute_force, make_instance

config = yaml.safe_load((ROOT / "configs" / "instances.yaml").read_text())
mu, sigma = load_processed()
out_dir: Path = PROCESSED_DIR / "instances"
out_dir.mkdir(parents=True, exist_ok=True)
for old in out_dir.glob("*.json"):   # the config defines the full set
    old.unlink()

print(f"{'name':<9}{'B':>3}{'feasible':>10}{'best f':>9}{'rel gap':>9}{'time s':>8}  optimal assets")
built = 0
for n in config["sizes"]:
    seeds = config["seeds"] if n < len(mu) else config["seeds"][:1]
    for seed in seeds:
        inst = make_instance(mu, sigma, n, seed, config["risk_aversion"],
                             budget=int(n * config["budget_fraction"]))
        t0 = time.perf_counter()
        sol = brute_force(inst)
        dt = time.perf_counter() - t0
        inst.exact = sol.to_dict(inst.tickers)
        inst.save(out_dir / f"{inst.name}.json")
        built += 1
        e = inst.exact
        print(f"{inst.name:<9}{inst.budget:>3}{e['n_feasible']:>10}{e['value']:>9.4f}"
              f"{e['relative_gap']:>9.4f}{dt:>8.2f}  {' '.join(e['assets'])}")

print(f"{built} instances saved to {out_dir}")
