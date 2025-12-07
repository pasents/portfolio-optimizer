import numpy as np
import matplotlib.pyplot as plt


def plot_efficient_frontier(
    frontier,
    min_var_point=None,
    max_sharpe_point=None,
    current_point=None,
    crra_point=None,   # (vol, ret, label)
    ef_curve=None,     # (ef_vols, ef_rets)
    title="Efficient Frontier",
    save_path=None,
    show=True,
):
    """
    Plot random portfolios, the analytic efficient frontier, and special portfolios.
    """

    # 1) RANDOM PORTFOLIOS CLOUD
    arr = np.asarray(frontier)
    if arr.ndim == 2 and arr.shape[1] == 2 and not isinstance(frontier, dict):
        vols = arr[:, 0].astype(float)
        rets = arr[:, 1].astype(float)
    else:
        vols = []
        rets = []
        for p in frontier:
            if isinstance(p, dict):
                v = p.get("vol") or p.get("volatility") or p.get("sigma")
                r = p.get("ret") or p.get("return") or p.get("mu")
            else:
                v, r = p[0], p[1]
            try:
                vols.append(float(v))
                rets.append(float(r))
            except (TypeError, ValueError):
                continue
        vols = np.array(vols, dtype=float)
        rets = np.array(rets, dtype=float)

    plt.figure(figsize=(10, 6))
    plt.scatter(vols, rets, alpha=0.35, label="Random Portfolios")

    # 2) TRUE FRONTIER CURVE — COLOUR EFFICIENT vs INEFFICIENT
    if ef_curve is not None:
        ef_vols, ef_rets = ef_curve
        ef_vols = np.asarray(ef_vols, dtype=float)
        ef_rets = np.asarray(ef_rets, dtype=float)

        order = np.argsort(ef_vols)
        ef_vols = ef_vols[order]
        ef_rets = ef_rets[order]

        efficient_mask = ef_rets >= np.maximum.accumulate(ef_rets)
        inefficient_mask = ~efficient_mask

        if inefficient_mask.any():
            plt.plot(
                ef_vols[inefficient_mask],
                ef_rets[inefficient_mask],
                linestyle="--",
                linewidth=1.5,
                color="grey",
                label="Inefficient Frontier",
            )

        if efficient_mask.any():
            plt.plot(
                ef_vols[efficient_mask],
                ef_rets[efficient_mask],
                linestyle="-",
                linewidth=2.0,
                color="tab:blue",
                label="Efficient Frontier",
            )

    # 3) SPECIAL PORTFOLIOS
    if min_var_point is not None:
        v, r, label = min_var_point
        plt.scatter(v, r, c="orange", s=120, marker="o", label=label)

    if max_sharpe_point is not None:
        v, r, label = max_sharpe_point
        plt.scatter(v, r, c="green", s=150, marker="*", label=label)

    if current_point is not None:
        v, r, label = current_point
        plt.scatter(v, r, c="red", s=120, marker="x", label=label)

    if crra_point is not None:
        v, r, label = crra_point
        plt.scatter(v, r, c="purple", s=180, marker="X", label=label)

    # 4) STYLING
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
