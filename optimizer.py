import numpy as np
from scipy.optimize import minimize

from metrics import portfolio_statistics


def _constraints(num_assets):
    """
    Sum of weights = 1, all weights >= 0 (long-only).
    """
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    return cons, bounds


def min_variance_portfolio(mu, cov):
    """
    Find the minimum variance portfolio (long-only, weights sum to 1).
    """
    num_assets = len(mu)
    cons, bounds = _constraints(num_assets)

    def objective(w):
        # minimize variance = volatility^2
        _, vol, _ = portfolio_statistics(w, mu, cov, risk_free_rate=0.0)
        return vol**2

    w0 = np.ones(num_assets) / num_assets
    result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)
    if not result.success:
        raise RuntimeError(f"Min-variance optimization failed: {result.message}")
    return result.x


def max_sharpe_portfolio(mu, cov, risk_free_rate=0.0):
    """
    Find the maximum Sharpe ratio portfolio (tangency portfolio).
    """
    num_assets = len(mu)
    cons, bounds = _constraints(num_assets)

    def objective(w):
        # maximize Sharpe <=> minimize negative Sharpe
        _, _, sharpe = portfolio_statistics(w, mu, cov, risk_free_rate)
        return -sharpe

    w0 = np.ones(num_assets) / num_assets
    result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)
    if not result.success:
        raise RuntimeError(f"Max-Sharpe optimization failed: {result.message}")
    return result.x


def crra_optimal_portfolio(mu, cov, gamma=2.0):
    """
    Find the portfolio that maximizes CRRA mean-variance style utility:

        U(w) = mu_p - 0.5 * gamma * sigma_p^2

    under:
        sum(w) = 1,  0 <= w_i <= 1
    """
    mu_vec = mu.values
    cov_mat = cov.values
    n = len(mu_vec)

    def objective(w):
        ret = float(w @ mu_vec)
        var = float(w @ cov_mat @ w)
        return -(ret - 0.5 * gamma * var)  # minimize negative utility

    w0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)
    if not result.success:
        raise RuntimeError(f"CRRA optimization failed: {result.message}")
    return result.x


def max_return_with_bounds(mu, bounds):
    """
    Maximize expected return subject to:
      - sum(w)=1
      - bounds per asset

    bounds: list of (low, high) aligned with mu.index ordering
    """
    mu_vec = np.asarray(mu.values if hasattr(mu, "values") else mu, dtype=float)
    n = len(mu_vec)

    if len(bounds) != n:
        raise ValueError("bounds length must match number of assets")

    def objective(w):
        return -(w @ mu_vec)  # maximize return

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n

    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)
    if not res.success:
        raise RuntimeError(f"Max-return (bounded) optimization failed: {res.message}")
    return res.x


def sample_efficient_frontier(mu, cov, risk_free_rate=0.0, n_portfolios=5000, random_state=None):
    """
    Generate random portfolios (Monte Carlo) to approximate the efficient frontier.

    frontier[:, 0] = portfolio volatility (sigma)
    frontier[:, 1] = portfolio expected return (mu)
    """
    num_assets = len(mu)
    mu_vec = mu.values
    cov_mat = cov.values

    rng = np.random.default_rng(random_state)
    frontier = np.zeros((n_portfolios, 2), dtype=float)

    for i in range(n_portfolios):
        w = rng.random(num_assets)
        w /= w.sum()

        port_return = float(w @ mu_vec)
        port_vol = float(np.sqrt(w @ cov_mat @ w))

        frontier[i, 0] = port_vol
        frontier[i, 1] = port_return

    return frontier


def efficient_frontier_curve(mu, cov, n_points=50):
    """
    Compute Markowitz efficient frontier (long-only):

        min_w   w' Σ w
        s.t.    w' μ = R_target
                sum(w) = 1
                0 <= w_i <= 1
    """
    mu_vec = mu.values
    cov_mat = cov.values
    n_assets = len(mu_vec)

    mu_min = float(mu_vec.min())
    mu_max = float(mu_vec.max())
    target_returns = np.linspace(mu_min, mu_max, n_points)

    frontier_vols = []
    frontier_rets = []
    frontier_weights = []

    bounds = [(0.0, 1.0)] * n_assets

    for R_target in target_returns:

        def objective(w):
            return float(w @ cov_mat @ w)

        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, target=R_target: float(w @ mu_vec - target)},
        )

        w0 = np.ones(n_assets) / n_assets
        res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)

        if not res.success:
            continue

        w_opt = res.x
        ret_opt = float(w_opt @ mu_vec)
        vol_opt = float(np.sqrt(w_opt @ cov_mat @ w_opt))

        frontier_rets.append(ret_opt)
        frontier_vols.append(vol_opt)
        frontier_weights.append(w_opt)

    if len(frontier_vols) == 0:
        raise RuntimeError("Efficient frontier optimization failed for all targets.")

    return (
        np.array(frontier_vols),
        np.array(frontier_rets),
        np.vstack(frontier_weights),
    )
