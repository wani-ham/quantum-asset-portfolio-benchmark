"""Download daily adjusted closes for the tickers in configs/data.yaml.

Writes data/raw/prices.parquet and data/raw/fetch_meta.json (both gitignored).
"""
from qpb.data import RAW_DIR, fetch_prices, load_config, save_raw

config = load_config()
prices = fetch_prices(config["tickers"], config["start"], config["end"])
save_raw(prices, config)

print(f"{prices.shape[1]} tickers, {len(prices)} trading days "
      f"({prices.index[0].date()} to {prices.index[-1].date()})")
gaps = prices.isna().sum()
if gaps.any():
    print("Missing prices per ticker:", gaps[gaps > 0].to_dict())
print("Saved to", RAW_DIR)
