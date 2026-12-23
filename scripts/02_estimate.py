"""Estimate annualized mu and Sigma from data/raw/prices.parquet.

Writes data/processed/{mu.csv, sigma.csv, meta.json}, which are committed to git.
"""
import numpy as np

from qpb.data import (PROCESSED_DIR, estimate, load_config, load_raw, log_returns,
                      save_processed, validate)

config = load_config()
prices, raw_meta = load_raw()
if list(prices.columns) != config["tickers"]:
    raise SystemExit("Raw prices don't match configs/data.yaml; re-run 01_fetch_data.py")

returns = log_returns(prices)
mu, sigma = estimate(returns, config["trading_days"])
validate(mu, sigma)
save_processed(mu, sigma, returns, config, raw_meta)

vol = np.sqrt(np.diag(sigma))
print(f"{len(returns)} daily returns, {len(mu)} assets")
print(f"{'ticker':<7}{'mu':>8}{'vol':>8}")
for t, m, v in zip(mu.index, mu, vol):
    print(f"{t:<7}{m:>8.3f}{v:>8.3f}")
print(f"Sigma min eigenvalue {np.linalg.eigvalsh(sigma).min():.2e}, "
      f"condition number {np.linalg.cond(sigma):.1f}")
print("Saved to", PROCESSED_DIR)
