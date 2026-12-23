from orderbook import OrderBook

book = OrderBook()
first, _ = book.submit("sell", 101, 5)
second, _ = book.submit("sell", 101, 5)
book.submit("sell", 102, 5)
book.submit("buy", 99, 10)
assert (book.best_bid(), book.best_ask()) == (99, 101)

# older order at the same price fills first
_, trades = book.submit("buy", 101, 7)
assert [(t.sell_id, t.qty) for t in trades] == [(first, 5), (second, 2)]

# cancelled orders never trade
assert book.cancel(second)
_, trades = book.submit("buy", 105, 8)
assert [(t.price, t.qty) for t in trades] == [(102, 5)]
assert book.depth("buy") == [(105, 3), (99, 10)]
assert book.depth("sell") == []
print("All tests passed")
