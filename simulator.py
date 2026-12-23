import random
from orderbook import OrderBook


class Simulator:
    """Runs an OrderBook with random traders around a drifting hidden price."""

    def __init__(self, seed=0, start_price=10000, informed_prob=0.15, trend=True, fair_weight=1.0):
        self.rng = random.Random(seed)
        self.informed_prob = informed_prob
        self.trend = trend
        self.fair_weight = fair_weight
        self.book = OrderBook()
        self.fair = float(start_price)   # hidden "true" price, in paise
        self.drift = 0.0                 # slowly changing trend per tick
        self.live = []                   # ids of orders we may cancel later
        self.trades = []                 # (tick, price, qty, aggressor_side)
        self.tick = 0
        self.last_price = start_price
        # seed the book so it is not empty at the start
        for i in range(1, 11):
            self._send("buy", start_price - i * 5, 10)
            self._send("sell", start_price + i * 5, 10)

    def _send(self, side, price, qty, aggressor=False):
        price = max(1, int(round(price)))
        oid, trades = self.book.submit(side, price, qty)
        self.live.append(oid)
        for t in trades:
            self.trades.append((self.tick, t.price, t.qty, side))
            self.last_price = t.price
        return trades

    def step(self):
        r = self.rng
        self.tick += 1
        # 1. the hidden price drifts; the trend flips now and then
        if r.random() < 0.01:
            self.drift = r.choice([-0.5, 0.0, 0.5]) if self.trend else 0.0
        self.fair += self.drift + r.gauss(0, 1.0)
        ref = self.fair_weight * self.fair + (1 - self.fair_weight) * self.last_price

        # 2. noise traders: passive limit orders around the fair price
        for _ in range(r.randint(1, 3)):
            side = r.choice(["buy", "sell"])
            offset = r.expovariate(1 / 6) + 1
            price = ref - offset if side == "buy" else ref + offset
            self._send(side, price, r.randint(1, 10))

        # 3. noise traders: occasional aggressive order that crosses the spread
        if r.random() < 0.3:
            side = r.choice(["buy", "sell"])
            price = ref + 20 if side == "buy" else ref - 20
            self._send(side, price, r.randint(1, 8), aggressor=True)

        # 4. informed trader: knows the trend, trades in its direction
        if self.drift != 0 and r.random() < self.informed_prob:
            side = "buy" if self.drift > 0 else "sell"
            price = self.fair + 20 if side == "buy" else self.fair - 20
            self._send(side, price, r.randint(1, 5), aggressor=True)

        # 5. cancel some old orders so the book stays a sensible size
        for _ in range(r.randint(0, 3)):
            if len(self.live) > 40:
                self.book.cancel(self.live.pop(r.randrange(len(self.live) // 2)))

    def mid(self):
        bid, ask = self.book.best_bid(), self.book.best_ask()
        return (bid + ask) / 2 if bid and ask else self.last_price


if __name__ == "__main__":
    sim = Simulator(seed=1)
    for _ in range(2000):
        sim.step()
        if sim.tick % 400 == 0:
            print(f"tick {sim.tick}: bid={sim.book.best_bid()} ask={sim.book.best_ask()} "
                  f"mid={sim.mid():.1f} fair={sim.fair:.1f} trades={len(sim.trades)}")
