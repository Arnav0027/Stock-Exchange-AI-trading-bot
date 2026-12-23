import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator import Simulator


def build_candles(trades, width):
    buckets = {}
    for tick, price, qty, side in trades:
        buckets.setdefault(tick // width, []).append(price)
    candles = []
    for key in sorted(buckets):
        prices = buckets[key]
        candles.append((key, prices[0], max(prices), min(prices), prices[-1]))
    return candles


def plot_candles(trades, width=20, path="candles.png"):
    candles = build_candles(trades, width)
    fig, ax = plt.subplots(figsize=(12, 5))
    for key, o, h, l, c in candles:
        color = "#2e9e5b" if c >= o else "#d64545"
        ax.plot([key, key], [l, h], color=color, linewidth=1)
        ax.bar(key, max(abs(c - o), 1), bottom=min(o, c), width=0.7, color=color)
    ax.set_title(f"Price candles ({width} ticks each)")
    ax.set_xlabel("candle number")
    ax.set_ylabel("price (paise)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_depth(book, path="depth.png"):
    bids = book.depth("buy")
    asks = book.depth("sell")
    fig, ax = plt.subplots(figsize=(9, 5))
    total = 0
    xs, ys = [], []
    for price, qty in bids:
        total += qty
        xs.append(price)
        ys.append(total)
    ax.step(xs, ys, where="post", color="#2e9e5b")
    ax.fill_between(xs, ys, step="post", alpha=0.25, color="#2e9e5b", label="bids")
    total = 0
    xs, ys = [], []
    for price, qty in asks:
        total += qty
        xs.append(price)
        ys.append(total)
    ax.step(xs, ys, where="pre", color="#d64545")
    ax.fill_between(xs, ys, step="pre", alpha=0.25, color="#d64545", label="asks")
    ax.set_title("Order book depth")
    ax.set_xlabel("price (paise)")
    ax.set_ylabel("cumulative quantity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sim = Simulator(seed=1)
    for _ in range(2000):
        sim.step()
    plot_candles(sim.trades)
    plot_depth(sim.book)
    print("saved candles.png and depth.png")
