"""Market data: fetch prices, compute returns, estimate mu and Sigma."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "data.yaml"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# --- Fetch ------------------------------------------------------------------

def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily adjusted closes, one column per ticker, in the given order.

    `start` and `end` are inclusive dates (YYYY-MM-DD).
    """
    import yfinance as yf

    end_exclusive = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    raw = yf.download(tickers, start=start, end=end_exclusive,
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")
    prices = raw["Close"]
    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"No price data for: {missing}")
    prices = prices[tickers]
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices.index.name = "date"
    return prices


def save_raw(prices: pd.DataFrame, config: dict, raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(raw_dir / "prices.parquet")
    meta = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": config["tickers"],
        "start": config["start"],
        "end": config["end"],
        "rows": len(prices),
        "first_date": str(prices.index[0].date()),
        "last_date": str(prices.index[-1].date()),
    }
    (raw_dir / "fetch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    meta = json.loads((raw_dir / "fetch_meta.json").read_text())
    return prices, meta


# --- Estimate ---------------------------------------------------------------

def log_returns(prices: pd.DataFrame, max_drop_frac: float = 0.01) -> pd.DataFrame:
    """Daily log returns. Rows with any missing price are dropped; fails if
    that loses more than `max_drop_frac` of the rows."""
    if (prices <= 0).any().any():
        raise ValueError("Non-positive prices found")
    rets = np.log(prices).diff().iloc[1:]
    clean = rets.dropna(how="any")
    dropped = len(rets) - len(clean)
    if dropped > max_drop_frac * len(rets):
        raise ValueError(f"{dropped} of {len(rets)} return rows have gaps; check the data")
    return clean


def estimate(returns: pd.DataFrame, trading_days: int = 252) -> tuple[pd.Series, pd.DataFrame]:
    """Annualized expected returns (mu) and covariance (Sigma)."""
    mu = returns.mean() * trading_days
    sigma = returns.cov() * trading_days
    mu.name = "mu"
    return mu, sigma


def validate(mu: pd.Series, sigma: pd.DataFrame, tol: float = 1e-10) -> None:
    """Raise if mu/Sigma are not usable: NaNs, mismatched labels, not symmetric, not PSD."""
    if mu.isna().any() or sigma.isna().any().any():
        raise ValueError("NaN in mu or Sigma")
    if list(sigma.index) != list(mu.index) or list(sigma.columns) != list(mu.index):
        raise ValueError("Sigma labels do not match mu")
    s = sigma.to_numpy()
    if not np.allclose(s, s.T, atol=tol):
        raise ValueError("Sigma is not symmetric")
    min_eig = np.linalg.eigvalsh(s).min()
    if min_eig < -tol:
        raise ValueError(f"Sigma is not positive semi-definite (min eigenvalue {min_eig:.3g})")


def save_processed(mu: pd.Series, sigma: pd.DataFrame, returns: pd.DataFrame,
                   config: dict, raw_meta: dict,
                   out_dir: Path = PROCESSED_DIR) -> None:
    """Write mu.csv, sigma.csv and meta.json. These are small and committed to git."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mu.to_csv(out_dir / "mu.csv", float_format="%.10g")
    sigma.to_csv(out_dir / "sigma.csv", float_format="%.10g")
    s = sigma.to_numpy()
    meta = {
        "tickers": list(mu.index),
        "trading_days": config["trading_days"],
        "return_type": "log",
        "n_returns": len(returns),
        "first_return_date": str(returns.index[0].date()),
        "last_return_date": str(returns.index[-1].date()),
        "prices_fetched_at": raw_meta["fetched_at"],
        "sigma_min_eigenvalue": float(np.linalg.eigvalsh(s).min()),
        "sigma_condition_number": float(np.linalg.cond(s)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_processed(out_dir: Path = PROCESSED_DIR) -> tuple[pd.Series, pd.DataFrame]:
    mu = pd.read_csv(out_dir / "mu.csv", index_col=0)["mu"]
    sigma = pd.read_csv(out_dir / "sigma.csv", index_col=0)
    return mu, sigma
