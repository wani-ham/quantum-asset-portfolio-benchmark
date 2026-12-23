"""Tests for qpb.data on synthetic prices (no network)."""
import numpy as np
import pandas as pd
import pytest

from qpb.data import estimate, load_processed, log_returns, save_processed, validate


def synthetic_prices(n_days=500, tickers=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.01, size=(n_days, len(tickers)))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range("2021-01-04", periods=n_days, name="date")
    return pd.DataFrame(prices, index=idx, columns=list(tickers))


def test_log_returns_shape_and_values():
    prices = synthetic_prices()
    rets = log_returns(prices)
    assert rets.shape == (len(prices) - 1, 3)
    expected = np.log(prices.iloc[1, 0] / prices.iloc[0, 0])
    assert rets.iloc[0, 0] == pytest.approx(expected)


def test_log_returns_drops_few_gaps_but_rejects_many():
    prices = synthetic_prices()
    prices.iloc[10, 1] = np.nan
    assert len(log_returns(prices)) == len(prices) - 1 - 2  # gap hits two returns
    prices.iloc[20:60, 0] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        log_returns(prices)


def test_log_returns_rejects_nonpositive_prices():
    prices = synthetic_prices()
    prices.iloc[5, 2] = 0.0
    with pytest.raises(ValueError, match="Non-positive"):
        log_returns(prices)


def test_estimate_annualizes():
    rets = log_returns(synthetic_prices())
    mu, sigma = estimate(rets, trading_days=252)
    np.testing.assert_allclose(mu, rets.mean() * 252)
    np.testing.assert_allclose(sigma, rets.cov() * 252)
    assert list(mu.index) == list(sigma.index) == list(sigma.columns)
    validate(mu, sigma)


def test_validate_rejects_bad_sigma():
    mu = pd.Series([0.1, 0.2], index=["A", "B"], name="mu")
    not_psd = pd.DataFrame([[1.0, 2.0], [2.0, 1.0]], index=mu.index, columns=mu.index)
    with pytest.raises(ValueError, match="positive semi-definite"):
        validate(mu, not_psd)
    asym = pd.DataFrame([[1.0, 0.1], [0.2, 1.0]], index=mu.index, columns=mu.index)
    with pytest.raises(ValueError, match="symmetric"):
        validate(mu, asym)
    wrong_labels = pd.DataFrame(np.eye(2), index=["A", "C"], columns=["A", "C"])
    with pytest.raises(ValueError, match="labels"):
        validate(mu, wrong_labels)


def test_save_and_load_roundtrip(tmp_path):
    rets = log_returns(synthetic_prices())
    mu, sigma = estimate(rets)
    config = {"trading_days": 252}
    save_processed(mu, sigma, rets, config, {"fetched_at": "x"}, out_dir=tmp_path)
    mu2, sigma2 = load_processed(tmp_path)
    np.testing.assert_allclose(mu2, mu, rtol=1e-9)
    np.testing.assert_allclose(sigma2, sigma, rtol=1e-9)
    assert list(sigma2.columns) == list(sigma.columns)
