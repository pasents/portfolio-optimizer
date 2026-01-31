import numpy as np
import pandas as pd

def compute_trend_signal(prices: pd.Series, lookback: int = 252) -> pd.Series:
    ma = prices.rolling(lookback).mean()
    signal = (prices > ma).shift(1)
    return signal.fillna(False)

def dynamic_trend_portfolio_returns(
    prices: pd.DataFrame,
    base_weights: dict,
    trend_asset: str,
    safe_asset: str,
    lookback: int = 252,
) -> pd.Series:

    rets = prices.pct_change().dropna()
    signal = compute_trend_signal(prices[trend_asset], lookback)
    signal = signal.loc[rets.index]

    w0 = pd.Series(0.0, index=rets.columns)
    for k, v in base_weights.items():
        w0[k] = v
    w0 = w0 / w0.sum()

    eq_w = w0[trend_asset]
    w = pd.DataFrame(np.tile(w0.values, (len(rets), 1)),
                     index=rets.index, columns=rets.columns)

    off = ~signal
    w.loc[off, trend_asset] = w0[trend_asset] - eq_w
    w.loc[off, safe_asset] = w0[safe_asset] + eq_w

    w = w.div(w.sum(axis=1), axis=0)
    return (w * rets).sum(axis=1)
