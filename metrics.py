import numpy as np
import pandas as pd


def annualize_stats(returns_df: pd.DataFrame, periods_per_year: int = 252):
    """
    Given a DataFrame of periodic (e.g. daily) returns, compute:
      - annualized expected returns (mu)
      - annualized covariance matrix (cov)
    """
    mu = returns_df.mean() * periods_per_year
    cov = returns_df.cov() * periods_per_year
    return mu, cov


def portfolio_statistics(weights, mu, cov, risk_free_rate: float = 0.0):
    """
    Compute portfolio annualized return, volatility and Sharpe ratio
    using mean returns (mu) and covariance (cov).

    weights: 1D array-like
    mu: pd.Series of annualized expected returns
    cov: pd.DataFrame of annualized covariance
    """
    w = np.array(weights)
    port_return = float(w @ mu.values)
    port_vol = float(np.sqrt(w @ cov.values @ w))
    sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else np.nan
    return port_return, port_vol, sharpe


def portfolio_returns_series(weights, returns_df: pd.DataFrame):
    """
    Given weights and a DataFrame of periodic asset returns (columns = assets),
    return a pd.Series of the portfolio's periodic returns.
    """
    w = np.array(weights)
    return returns_df @ w


def sharpe_ratio(returns: pd.Series,
                 risk_free_rate: float = 0.0,
                 periods_per_year: int = 252):
    """
    Sharpe ratio computed from a series of periodic returns.
    """
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    ann_excess_return = excess.mean() * periods_per_year
    ann_vol = returns.std(ddof=1) * np.sqrt(periods_per_year)
    if ann_vol == 0:
        return np.nan
    return ann_excess_return / ann_vol


def downside_deviation(returns: pd.Series,
                       target: float = 0.0,
                       periods_per_year: int = 252):
    """
    Downside deviation relative to a target (annual) return.

    target: annual target return (e.g. 0.0 or risk-free rate)
    """
    target_per_period = target / periods_per_year
    diff = returns - target_per_period
    downside = np.minimum(diff, 0.0)
    dd = np.sqrt((downside ** 2).mean() * periods_per_year)
    return dd


def sortino_ratio(returns: pd.Series,
                  risk_free_rate: float = 0.0,
                  periods_per_year: int = 252,
                  target: float = 0.0):
    """
    Sortino ratio: uses downside deviation instead of full volatility.

    target: annual target return (often 0 or RF).
    """
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    ann_excess_return = excess.mean() * periods_per_year
    dd = downside_deviation(returns, target=target, periods_per_year=periods_per_year)
    if dd == 0:
        return np.nan
    return ann_excess_return / dd


def equity_curve(returns: pd.Series):
    """
    Convert a return series into an equity curve (cumulative wealth index).
    Assumes returns are simple returns (not log).
    """
    return (1.0 + returns).cumprod()


def max_drawdown(returns: pd.Series):
    """
    Maximum drawdown of the return series.
    Returns a negative number (e.g. -0.35 = -35%).
    """
    curve = equity_curve(returns)
    running_max = curve.cummax()
    drawdowns = (curve - running_max) / running_max
    return float(drawdowns.min())


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252):
    """
    Calmar ratio = annualized return / |max drawdown|.
    """
    ann_return = returns.mean() * periods_per_year
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return ann_return / abs(mdd)


def m2_measure(returns: pd.Series,
               benchmark_returns: pd.Series,
               risk_free_rate: float = 0.0,
               periods_per_year: int = 252):
    """
    Proper M^2 (Modigliani–Modigliani) measure.

    M2 = R_f + Sharpe_portfolio * sigma_benchmark
    """
    sr_port = sharpe_ratio(returns, risk_free_rate, periods_per_year)
    sigma_bench = benchmark_returns.std(ddof=1) * np.sqrt(periods_per_year)

    if sigma_bench == 0 or np.isnan(sigma_bench) or np.isnan(sr_port):
        return np.nan

    return risk_free_rate + sr_port * sigma_bench
