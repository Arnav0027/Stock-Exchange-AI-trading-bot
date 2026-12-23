import random
from collections import deque
import joblib
from simulator import Simulator
from dataset import book_features, FEATURES


class Bot:
    def __init__(self, model, threshold=0.6, fee=1.0, max_pos=20, qty=1, seed=0):
        self.model = model
        self.threshold = threshold
        self.fee = fee
        self.max_pos = max_pos
        self.qty = qty
        self.rng = random.Random(seed)
        self.cash = 0.0
        self.inventory = 0
        self.trade_count = 0
        self.fees_paid = 0.0
        self.last_fills = []

    def decide(self, features):
        if self.model is None:
            return self.rng.choice(["buy", "sell", None])
        x = [[features[name] for name in FEATURES]]
        p_up = self.model.predict_proba(x)[0][1]
        if p_up >= self.threshold:
            return "buy"
        if p_up <= 1 - self.threshold:
            return "sell"
        return None

    def execute(self, book, side, qty):
        if side == "buy":
            limit = book.best_ask() + 1000
        else:
            limit = max(1, book.best_bid() - 1000)
        oid, trades = book.submit(side, limit, qty)
        book.cancel(oid)
        self.last_fills = trades
        filled = 0
        for t in trades:
            sign = 1 if side == "buy" else -1
            self.cash -= sign * t.price * t.qty
            self.cash -= self.fee * t.qty
            self.fees_paid += self.fee * t.qty
            self.inventory += sign * t.qty
            filled += t.qty
        if filled:
            self.trade_count += 1
        return filled


def run_bot(model, seed, n_ticks=10000, warmup=30, informed_prob=0.15, sim_kwargs=None, **kwargs):
    sim = Simulator(seed=seed, informed_prob=informed_prob, **(sim_kwargs or {}))
    bot = Bot(model, **kwargs)
    mids = []
    flow = deque(maxlen=20)
    seen = 0
    peak = 0.0
    max_drawdown = 0.0
    max_inventory = 0
    equity_curve = []
    inventory_curve = []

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
            continue
        mids.append(feats["mid"])
        t = len(mids) - 1
        if t < warmup:
            continue
        feats["flow_20"] = sum(flow)
        feats["ret_5"] = mids[t] - mids[t - 5]
        feats["ret_20"] = mids[t] - mids[t - 20]

        action = bot.decide(feats)
        if action == "buy" and bot.inventory < bot.max_pos:
            bot.execute(sim.book, "buy", bot.qty)
        elif action == "sell" and bot.inventory > -bot.max_pos:
            bot.execute(sim.book, "sell", bot.qty)

        equity = bot.cash + bot.inventory * feats["mid"]
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
        max_inventory = max(max_inventory, abs(bot.inventory))
        equity_curve.append(equity)
        inventory_curve.append(bot.inventory)

    leftover = bot.inventory
    if leftover > 0:
        bot.execute(sim.book, "sell", leftover)
    elif leftover < 0:
        bot.execute(sim.book, "buy", -leftover)

    return {
        "pnl": bot.cash,
        "trades": bot.trade_count,
        "fees": bot.fees_paid,
        "max_inventory": max_inventory,
        "max_drawdown": max_drawdown,
        "leftover_closed": leftover,
        "equity_curve": equity_curve,
        "inventory_curve": inventory_curve,
    }


def show(name, result):
    print(f"{name}: pnl {result['pnl']:+.0f}  trades {result['trades']}  fees {result['fees']:.0f}  "
          f"max inventory {result['max_inventory']}  max drawdown {result['max_drawdown']:.0f}")


if __name__ == "__main__":
    logreg = joblib.load("logreg.joblib")
    mlp = joblib.load("mlp.joblib")
    seed = 3
    for fee in (0.0, 1.0):
        print(f"--- fee {fee} paise per unit ---")
        show("random bot", run_bot(None, seed, fee=fee))
        show("logistic regression bot", run_bot(logreg, seed, fee=fee))
        show("neural network bot", run_bot(mlp, seed, fee=fee))
