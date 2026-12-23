import random
import time
from orderbook import OrderBook

n = 200000
rng = random.Random(1)
book = OrderBook()
live = []
trades = 0
start = time.perf_counter()
for _ in range(n):
    if rng.randrange(100) < 20 and live:
        k = rng.randrange(len(live))
        book.cancel(live[k])
        live[k] = live[-1]
        live.pop()
    else:
        side = "buy" if rng.randrange(2) else "sell"
        oid, t = book.submit(side, 10000 + rng.randint(-50, 50), rng.randint(1, 10))
        trades += len(t)
        live.append(oid)
seconds = time.perf_counter() - start
print(f"{n} operations in {seconds:.2f} s ({n / seconds:.0f} ops/s), {trades} trades")
