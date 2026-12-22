"""Gradient boosting with and without a monotonic constraint."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 137


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n, 2))
    y = np.log1p(X[:, 0]) * 3 + np.sin(X[:, 1]) + rng.normal(0, 1.5, n)
    return X, y


def violations(curve):
    """Share of steps where the curve goes down although it should not."""
    return float(np.mean(np.diff(curve) < -1e-9))


def run():
    Xtr, ytr = make_data(300, SEED)
    Xte, yte = make_data(3000, SEED + 1)
    grid = np.column_stack([np.linspace(0, 10, 100), np.full(100, 5.0)])
    rows, curves = [], {}
    for name, cst in [("free", None), ("monotonic in x0", [1, 0])]:
        m = HistGradientBoostingRegressor(monotonic_cst=cst, random_state=SEED).fit(Xtr, ytr)
        curves[name] = m.predict(grid)
        rows.append({"model": name, "test_mse": np.mean((m.predict(Xte) - yte) ** 2),
                     "downward_steps": violations(curves[name])})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, c in curves.items():
        ax.plot(grid[:, 0], c, label=name)
    ax.legend()
    ax.set_xlabel("x0")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
