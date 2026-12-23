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
from charts import plot_candles, plot_depth
from simulator import Simulator


def to_arrays(data):
    X = np.array([[r[name] for name in FEATURES] for r in data])
    y = np.array([r["label"] for r in data])
    return X, y


def experiment(informed_prob):
    train = generate(20000, seed=1, informed_prob=informed_prob)
    test = generate(10000, seed=2, informed_prob=informed_prob)
    X_train, y_train = to_arrays(train)
    X_test, y_test = to_arrays(test)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    majority = max(y_test.mean(), 1 - y_test.mean())
    result = run_bot(model, seed=3, n_ticks=10000, informed_prob=informed_prob, fee=1.0)
    random_result = run_bot(None, seed=3, n_ticks=10000, informed_prob=informed_prob, fee=1.0)
    return accuracy, majority, result, random_result


def plot_bot(result, path="bot_performance.png"):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    top.plot(result["equity_curve"], color="#2e9e5b")
    top.set_ylabel("equity (paise)")
    top.set_title("Bot equity over time")
    bottom.plot(result["inventory_curve"], color="#3366cc")
    bottom.axhline(0, color="gray", linewidth=0.8)
    bottom.set_ylabel("inventory (units)")
    bottom.set_xlabel("tick")
    bottom.set_title("Bot inventory over time")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sim = Simulator(seed=1)
    for _ in range(2000):
        sim.step()
    plot_candles(sim.trades)
    plot_depth(sim.book)

    rows = []
    first_result = None
    for informed_prob in (0.15, 0.03, 0.0):
        accuracy, majority, result, random_result = experiment(informed_prob)
        if first_result is None:
            first_result = result
        rows.append((informed_prob, accuracy, majority, result["pnl"], random_result["pnl"]))
        print(f"informed_prob={informed_prob}: accuracy {accuracy:.3f} (majority {majority:.3f}), "
              f"model bot pnl {result['pnl']:+.0f}, random bot pnl {random_result['pnl']:+.0f}")

    plot_bot(first_result)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    labels = [str(r[0]) for r in rows]
    ax[0].bar(labels, [r[1] for r in rows], color="#3366cc")
    ax[0].plot(labels, [r[2] for r in rows], "o--", color="gray", label="majority baseline")
    ax[0].set_ylim(0.4, 1.0)
    ax[0].set_title("Test accuracy")
    ax[0].set_xlabel("informed trader frequency")
    ax[0].legend()
    ax[1].bar(labels, [r[3] for r in rows], color=["#2e9e5b" if r[3] > 0 else "#d64545" for r in rows])
    ax[1].axhline(0, color="gray", linewidth=0.8)
    ax[1].set_title("Bot profit (paise)")
    ax[1].set_xlabel("informed trader frequency")
    fig.tight_layout()
    fig.savefig("accuracy_vs_profit.png", dpi=130)
    plt.close(fig)
    print("saved candles.png, depth.png, bot_performance.png, accuracy_vs_profit.png")
