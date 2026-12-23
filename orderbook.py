import heapq
from dataclasses import dataclass
from itertools import count


@dataclass
class Order:
    id: int
    side: str   # "buy" or "sell"
    price: int  # in paise/cents, so there are no float errors
    qty: int


@dataclass
class Trade:
    price: int
    qty: int
    buy_id: int
    sell_id: int


class OrderBook:
    """Matches by best price first, then by arrival time."""

    def __init__(self):
        self.bids = []    # heap of (-price, id, order)
        self.asks = []    # heap of (price, id, order)
        self.orders = {}  # resting orders by id
        self.ids = count(1)

    def submit(self, side, price, qty):
        """Add a limit order. Returns (order_id, list of trades)."""
        if side not in ("buy", "sell") or price <= 0 or qty <= 0:
            raise ValueError("bad order")
        order = Order(next(self.ids), side, price, qty)
        other = self.asks if side == "buy" else self.bids
        trades = []
        while order.qty and (best := self._top(other)):
            crosses = price >= best.price if side == "buy" else price <= best.price
            if not crosses:
                break
            fill = min(order.qty, best.qty)
            order.qty -= fill
            best.qty -= fill
            buy, sell = (order, best) if side == "buy" else (best, order)
            # the trade happens at the price of the order that was waiting
            trades.append(Trade(best.price, fill, buy.id, sell.id))
            if best.qty == 0:
                del self.orders[best.id]
                heapq.heappop(other)
        if order.qty:
            book, key = (self.bids, -price) if side == "buy" else (self.asks, price)
            heapq.heappush(book, (key, order.id, order))
            self.orders[order.id] = order
        return order.id, trades

    def cancel(self, order_id):
        # removed from the heap later, when it reaches the top
        return self.orders.pop(order_id, None) is not None

    def _top(self, book):
        while book and book[0][2].id not in self.orders:
            heapq.heappop(book)
        return book[0][2] if book else None

    def best_bid(self):
        order = self._top(self.bids)
        return order.price if order else None

    def best_ask(self):
        order = self._top(self.asks)
        return order.price if order else None

    def depth(self, side):
        """Total quantity at each price, best price first."""
        levels = {}
        for o in self.orders.values():
            if o.side == side:
                levels[o.price] = levels.get(o.price, 0) + o.qty
        return sorted(levels.items(), reverse=(side == "buy"))
