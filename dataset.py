import csv
from collections import deque
from simulator import Simulator

FEATURES = ["spread", "imbalance_top1", "imbalance_top5", "bid_qty_top5", "ask_qty_top5",
            "flow_20", "ret_5", "ret_20"]


def top_levels(levels, n):
    return levels[:n]


def book_features(book):
    bids = book.depth("buy")
    asks = book.depth("sell")
    if not bids or not asks:
        return None
    spread = asks[0][0] - bids[0][0]
    b1, a1 = bids[0][1], asks[0][1]
    b5 = sum(q for _, q in top_levels(bids, 5))
    a5 = sum(q for _, q in top_levels(asks, 5))
    return {
        "spread": spread,
        "imbalance_top1": (b1 - a1) / (b1 + a1),
        "imbalance_top5": (b5 - a5) / (b5 + a5),
        "bid_qty_top5": b5,
        "ask_qty_top5": a5,
        "mid": (bids[0][0] + asks[0][0]) / 2,
    }


def generate(n_ticks, seed, horizon=10, warmup=30, informed_prob=0.15, sim_kwargs=None):
    sim = Simulator(seed=seed, informed_prob=informed_prob, **(sim_kwargs or {}))
    rows = []
    mids = []
    flow = deque(maxlen=20)
    seen = 0
    for _ in range(n_ticks):
        sim.step()
        tick_flow = 0
        for tick, price, qty, side in sim.trades[seen:]:
            tick_flow += qty if side == "buy" else -qty
        seen = len(sim.trades)
        flow.append(tick_flow)
        feats = book_features(sim.book)
        if feats is None:
            mids.append(mids[-1] if mids else sim.last_price)
            rows.append(None)
            continue
        mids.append(feats["mid"])
        t = len(mids) - 1
        if t < warmup:
            rows.append(None)
            continue
        feats["flow_20"] = sum(flow)
        feats["ret_5"] = mids[t] - mids[t - 5]
        feats["ret_20"] = mids[t] - mids[t - 20]
        rows.append(feats)

    data = []
    for t, feats in enumerate(rows):
        if feats is None or t + horizon >= len(mids):
            continue
        change = mids[t + horizon] - mids[t]
        if change == 0:
            continue
        record = {"tick": t, "mid": feats["mid"]}
        record.update({name: feats[name] for name in FEATURES})
        record["label"] = 1 if change > 0 else 0
        data.append(record)
    return data


def save_csv(data, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tick", "mid"] + FEATURES + ["label"])
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    data = generate(30000, seed=1)
    save_csv(data, "features.csv")
    ups = sum(r["label"] for r in data)
    print(f"rows: {len(data)}")
    print(f"share of 'up' labels: {ups / len(data):.3f}")
    print("first row:", data[0])
