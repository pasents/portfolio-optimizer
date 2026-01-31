import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# EFFICIENT FRONTIER PLOT
# ============================================================
def plot_efficient_frontier(
    frontier,
    min_var_point=None,
    max_sharpe_point=None,
    current_point=None,
    crra_point=None,
    ef_curve=None,
    title="Efficient Frontier",
    save_path=None,
    show=True,
):
    """
    frontier: np.ndarray (N, 2) -> [vol, ret]
    ef_curve: (ef_vols, ef_rets)
    points: (vol, ret, label)
    """

    vols = frontier[:, 0]
    rets = frontier[:, 1]

    plt.figure(figsize=(10, 6))
    plt.scatter(vols, rets, alpha=0.3, s=12, label="Random Portfolios")

    # Efficient frontier curve
    if ef_curve is not None:
        ef_vols, ef_rets = ef_curve
        order = np.argsort(ef_vols)
        plt.plot(
            np.array(ef_vols)[order],
            np.array(ef_rets)[order],
            linewidth=2.2,
            label="Efficient Frontier",
        )

    def _plot_point(pt, marker, color):
        if pt is None:
            return
        v, r, label = pt
        plt.scatter(v, r, marker=marker, s=140, color=color)
        plt.annotate(label, (v, r), xytext=(8, 8), textcoords="offset points")

    _plot_point(min_var_point, "o", "orange")
    _plot_point(max_sharpe_point, "*", "green")
    _plot_point(crra_point, "s", "purple")
    _plot_point(current_point, "X", "red")

    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


# ============================================================
# TREND FILTER VISUALIZATION
# ============================================================
def plot_trend_filter(
    prices,
    trend_asset,
    lookback=252,
    save_path=None,
    show=True,
):
    """
    Plot:
    - Asset price
    - Moving average
    - Trend regime (ON / OFF)
    """

    if trend_asset not in prices.columns:
        raise ValueError(f"{trend_asset} not found in prices DataFrame")

    price = prices[trend_asset].dropna()
    ma = price.rolling(lookback).mean()
    regime = (price > ma).astype(int)

    fig, ax1 = plt.subplots(figsize=(11, 6))

    ax1.plot(price.index, price, label="Price", linewidth=1.8)
    ax1.plot(ma.index, ma, label=f"{lookback}d MA", linewidth=1.8)
    ax1.set_ylabel("Price")
    ax1.set_title(f"Trend Filter – {trend_asset}")
    ax1.grid(True)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(regime.index, regime, alpha=0.35)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["OFF", "ON"])
    ax2.set_ylabel("Trend Regime")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


# ============================================================
# STATIC VS TREND EQUITY CURVES
# ============================================================
def plot_equity_curves(
    static_returns,
    trend_returns,
    title="Static vs Trend Overlay",
    save_path=None,
    show=True,
):
    """
    Compare equity curves of:
    - Static portfolio
    - Trend overlay portfolio
    """

    static_returns = static_returns.dropna()
    trend_returns = trend_returns.dropna()

    idx = static_returns.index.intersection(trend_returns.index)
    static_curve = (1 + static_returns.loc[idx]).cumprod()
    trend_curve = (1 + trend_returns.loc[idx]).cumprod()

    plt.figure(figsize=(11, 6))
    plt.plot(static_curve, label="Static Portfolio", linewidth=2.0)
    plt.plot(trend_curve, label="Trend Overlay", linewidth=2.0)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Growth of €1")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
