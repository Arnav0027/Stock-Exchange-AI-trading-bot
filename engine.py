import os
from collections import deque
import joblib
from simulator import Simulator
from dataset import book_features, FEATURES
from bot import Bot

BASE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SETTINGS = {
    "model": "logreg",
    "threshold": 0.6,
    "fee": 1.0,
    "max_pos": 20,
    "informed_prob": 0.15,
    "trend": True,
    "fair_weight": 1.0,
    "seed": 3,
}

MODEL_FILES = {"logreg": "logreg.joblib", "mlp": "mlp.joblib"}


def load_models():
    models = {"none": None}
    for name, filename in MODEL_FILES.items():
        path = os.path.join(BASE, filename)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def close_value(inventory, bids, asks, fee, mid):
    if inventory == 0:
        return 0.0
    levels = bids if inventory > 0 else asks
    remaining = abs(inventory)
    total = 0.0
    worst = levels[-1][0] if levels else mid
    for price, qty in levels:
        take = min(qty, remaining)
        total += price * take
        remaining -= take
        if remaining == 0:
            break
    total += remaining * worst
    total -= fee * abs(inventory)
    return total if inventory > 0 else -total


class Engine:
    def __init__(self, settings, models):
        self.settings = dict(settings)
        s = self.settings
        if s["model"] not in models:
            raise ValueError(f"model '{s['model']}' is not available, run train.py first")
        self.model = models[s["model"]]
        self.sim = Simulator(
            seed=s["seed"],
            informed_prob=s["informed_prob"],
            trend=s["trend"],
            fair_weight=s["fair_weight"],
        )
        self.bot = Bot(self.model, threshold=s["threshold"], fee=s["fee"], max_pos=s["max_pos"], seed=s["seed"])
        self.mids = []
        self.flow = deque(maxlen=20)
        self.seen = 0
        self.peak = 0.0
        self.max_drawdown = 0.0
        self.warmup = 30

    def decide(self, feats):
        if self.model is None:
            return None, self.bot.rng.choice(["buy", "sell", None])
        x = [[feats[name] for name in FEATURES]]
        p_up = float(self.model.predict_proba(x)[0][1])
        if p_up >= self.bot.threshold:
            return p_up, "buy"
        if p_up <= 1 - self.bot.threshold:
            return p_up, "sell"
        return p_up, None

    def step(self):
        sim = self.sim
        bot = self.bot
        sim.step()
        tick_trades = sim.trades[self.seen:]
        self.seen = len(sim.trades)
        self.flow.append(sum(q if side == "buy" else -q for _, _, q, side in tick_trades))

        feats = book_features(sim.book)
        p_up = None
        action = None
        filled = 0
        fill_price = None

        if feats is None:
            mid = self.mids[-1] if self.mids else float(sim.last_price)
            self.mids.append(mid)
        else:
            mid = feats["mid"]
            self.mids.append(mid)
            t = len(self.mids) - 1
            if t >= self.warmup:
                feats["flow_20"] = sum(self.flow)
                feats["ret_5"] = mid - self.mids[t - 5]
                feats["ret_20"] = mid - self.mids[t - 20]
                p_up, action = self.decide(feats)
                if action == "buy" and bot.inventory >= bot.max_pos:
                    action = None
                if action == "sell" and bot.inventory <= -bot.max_pos:
                    action = None
                if action:
                    filled = bot.execute(sim.book, action, bot.qty)
                    if filled:
                        fill_price = sum(f.price * f.qty for f in bot.last_fills) / filled

        all_bids = sim.book.depth("buy")
        all_asks = sim.book.depth("sell")
        equity = bot.cash + close_value(bot.inventory, all_bids, all_asks, bot.fee, mid)
        equity_mid = bot.cash + bot.inventory * mid
        self.peak = max(self.peak, equity)
        self.max_drawdown = max(self.max_drawdown, self.peak - equity)

        bids = all_bids[:15]
        asks = all_asks[:15]
        best_bid = sim.book.best_bid()
        best_ask = sim.book.best_ask()

        return {
            "tick": sim.tick,
            "mid": round(mid, 2),
            "fair": round(sim.fair, 2),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread": best_ask - best_bid if best_bid and best_ask else None,
            "bids": [[p, q] for p, q in bids],
            "asks": [[p, q] for p, q in asks],
            "trades": [
                {"tick": tick, "price": price, "qty": qty, "side": side}
                for tick, price, qty, side in tick_trades
            ],
            "bot": {
                "cash": round(bot.cash, 2),
                "inventory": bot.inventory,
                "equity": round(equity, 2),
                "pnl": round(equity, 2),
                "equity_mid": round(equity_mid, 2),
                "trade_count": bot.trade_count,
                "fees_paid": round(bot.fees_paid, 2),
                "p_up": None if p_up is None else round(p_up, 4),
                "action": action,
                "max_drawdown": round(self.max_drawdown, 2),
                "filled": filled,
                "fill_price": None if fill_price is None else round(fill_price, 2),
            },
        }
