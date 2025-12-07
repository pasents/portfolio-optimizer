import pandas as pd
import yfinance as yf
import numpy as np


def get_price_data(tickers, start_date="2013-01-01", end_date=None):
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=False,
    )

    # Handle multi-index (columns like ("Adj Close", ticker)) or flat.
    if isinstance(data.columns, pd.MultiIndex):
        first_level = data.columns.get_level_values(0)
        if "Adj Close" in first_level:
            prices = data["Adj Close"]
        elif "Close" in first_level:
            prices = data["Close"]
        else:
            raise ValueError(f"No 'Adj Close' or 'Close' in downloaded data: {data.columns}")
    else:
        if "Adj Close" in data.columns:
            prices = data["Adj Close"]
        elif "Close" in data.columns:
            prices = data["Close"]
        else:
            raise ValueError(f"No 'Adj Close' or 'Close' in downloaded data: {data.columns}")

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    # Drop columns that are entirely NaN (dead tickers)
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise ValueError("All tickers are empty after dropping NaN columns.")

    # Align dates: drop any rows with NaNs
    prices = prices.dropna(axis=0, how="any")

    return prices


def compute_log_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from price data.
    r_t = ln(P_t / P_{t-1})
    """
    log_rets = np.log(price_df / price_df.shift(1))
    return log_rets.dropna()
