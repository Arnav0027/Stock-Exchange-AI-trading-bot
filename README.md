# Order Book Lab

A stock exchange built from scratch, with a market simulator and an ML trading bot on top.

![Order Book Lab terminal](screenshot.png)

*The live terminal: candles with the bot's buys and sells, the order book and trade tape, the depth chart, and the bot's P&L, inventory and model confidence.*

- A limit order book that matches orders by price, then by time (Python, plus a faster C++ version)
- A simulator of random traders around a hidden, drifting price
- A feature pipeline, a logistic regression and a small neural network that predict whether the price will be higher 10 ticks later
- A bot that trades on those predictions and tracks profit, inventory and fees honestly
- A web terminal that shows all of it live

Everything is simulated. There is no real market data in this project.

## Files

| File | What it does |
|---|---|
| `orderbook.py`, `test_orderbook.py` | The order book and its tests |
| `orderbook.hpp`, `test_orderbook.cpp`, `bench.cpp`, `bench.py` | The C++ order book, its tests, and the speed comparison |
| `simulator.py` | Noise traders, an informed trader, a hidden price with a trend |
| `charts.py` | Candle and depth chart images |
| `dataset.py` | Turns the simulator into a table of 8 features and an up/down label |
| `train.py` | Trains the logistic regression and the neural network |
| `bot.py` | The bot, and a batch runner that closes the position at the end |
| `experiments.py`, `experiments_multi.py` | The experiments (one run, and 15 runs per setup) |
| `main.py` | Runs the whole pipeline once and saves the charts |
| `test_server.py` | Tests the live backend |
| `engine.py`, `server.py` | The live backend (FastAPI, WebSocket) |
| `web/index.html` | The web terminal |

## Run it

1. Install the packages: `pip install -r requirements.txt`
2. Train the models once: `python train.py`
3. Start the server: `python -m uvicorn server:app --port 8000`
4. Open `http://127.0.0.1:8000/` and press Play.

To check everything works, run `python test_orderbook.py`, then with the server running, `python test_server.py`.

To redo the multi-seed experiment: `python experiments_multi.py` (about 15 to 25 minutes on one core), then it writes `experiments.json`.

## How the bot decides

Each tick the bot computes 8 features from the order book: spread, buy/sell imbalance at the best price and over the top 5 levels, the total quantity on each side of the top 5 levels, the net quantity of aggressive trades over the last 20 ticks, and the mid price change over 5 and 20 ticks. The model returns a probability that the mid price is higher 10 ticks later. The bot buys 1 unit above 0.6, sells 1 unit below 0.4, and does nothing in between. It crosses the spread to trade, pays a fee per unit, and is limited to 20 units long or short.

## Results

A logistic regression is trained on one price path and tested on 15 other price paths it has never seen. Profit is in rupees, after closing the position at market prices, with a fee of ₹0.01 per unit, over 10,000 ticks.

| Setup | Accuracy | Majority baseline | Model bot profit (mean ± sd) | Profitable runs | Random bot profit |
|---|---|---|---|---|---|
| Baseline | 86.8% | 59.3% | +316.56 ± 116.24 | 15 / 15 | −1726.20 |
| No trend in the hidden price | 67.8% | 55.5% | −24.86 ± 23.03 | 2 / 15 | −253.51 |
| Quotes half tied to the fair price | 87.0% | 61.0% | +260.05 ± 118.44 | 15 / 15 | −1849.18 |
| Quotes not tied to the fair price | 70.7% | 51.1% | −53.63 ± 7.13 | 0 / 15 | −127.62 |
| No trend and not tied | 72.0% | 50.8% | −55.34 ± 6.59 | 0 / 15 | −127.28 |

## What the results show

1. **Accuracy is not profit.** In the last three setups the model is clearly better than the baseline, and the bot still loses money. The price moves it predicts are smaller than the spread it pays to trade.
2. **The profit in the baseline comes from the simulator.** The hidden price has a trend that lasts about 100 ticks, and the traders' quotes follow that price with a lag. The model picks up that lag from the order flow. Remove the trend, or loosen the link between quotes and the hidden price, and the profit disappears.
3. **The model bot still beats a random bot everywhere.** The model carries some information, but not enough to pay for crossing the spread outside the baseline.
4. **Results vary a lot between runs.** In the baseline, profit ranged from +111 to +559 across the 15 price paths.

My first explanation was wrong. I assumed the informed trader was the source of the edge, and weakening it did not reduce accuracy. Checking showed the signal came from the hidden trend and the lagging quotes, which is why the experiments above exist.

## Limits

- The market is a simulation. Nothing here says the bot would make money on a real exchange, where a model that is right 55% of the time is already good.
- The bot trades 1 unit at a time and never affects the hidden price, so there is no market impact.
- Fees are a flat amount per unit. There are no latency effects, no taxes and no partial fills beyond the book's depth.
- Each setup is tested on 15 price paths with one training run. More runs would give tighter estimates.
- The live P&L in the web terminal values the position as if it were closed right now at the book's prices, so it is lower than a mid-price valuation.

## Speed of the order book

On the same mix of orders and cancellations, the Python book handles about 341,000 operations per second and the C++ book about 2,460,000 operations per second.
