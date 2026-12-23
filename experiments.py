import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from dataset import generate, FEATURES
from bot import run_bot

CONFIGS = [
    ("baseline", {}),
    ("no trend", {"trend": False}),
    ("quotes half tied to fair", {"fair_weight": 0.5}),
    ("quotes not tied to fair", {"fair_weight": 0.0}),
    ("no trend + not tied", {"trend": False, "fair_weight": 0.0}),
]


def to_arrays(data):
    X = np.array([[r[name] for name in FEATURES] for r in data])
    y = np.array([r["label"] for r in data])
    return X, y


def run_config(sim_kwargs):
    train = generate(20000, seed=1, sim_kwargs=sim_kwargs)
    test = generate(10000, seed=2, sim_kwargs=sim_kwargs)
    X_train, y_train = to_arrays(train)
    X_test, y_test = to_arrays(test)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    majority = max(y_test.mean(), 1 - y_test.mean())
    bot = run_bot(model, seed=3, n_ticks=10000, sim_kwargs=sim_kwargs, fee=1.0)
    rand = run_bot(None, seed=3, n_ticks=10000, sim_kwargs=sim_kwargs, fee=1.0)
    return accuracy, majority, bot["pnl"], rand["pnl"], bot["trades"]


if __name__ == "__main__":
    results = []
    print(f"{'setup':28s} {'accuracy':>9s} {'majority':>9s} {'bot pnl':>10s} {'random pnl':>11s} {'trades':>7s}")
    for name, kwargs in CONFIGS:
        acc, maj, pnl, rpnl, trades = run_config(kwargs)
        results.append((name, acc, maj, pnl))
        print(f"{name:28s} {acc:9.3f} {maj:9.3f} {pnl:+10.0f} {rpnl:+11.0f} {trades:7d}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    names = [r[0] for r in results]
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, [r[1] for r in results], 0.4, label="model", color="#3366cc")
    ax[0].bar(x + 0.2, [r[2] for r in results], 0.4, label="majority baseline", color="#aaaaaa")
    ax[0].set_ylim(0.4, 1.0)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names, rotation=20, ha="right")
    ax[0].set_title("Test accuracy")
    ax[0].legend()
    ax[1].bar(x, [r[3] for r in results], color=["#2e9e5b" if r[3] > 0 else "#d64545" for r in results])
    ax[1].axhline(0, color="gray", linewidth=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names, rotation=20, ha="right")
    ax[1].set_title("Model bot profit (paise)")
    fig.tight_layout()
    fig.savefig("experiments.png", dpi=130)
