import json
import urllib.request
from websockets.sync.client import connect

URL = "http://127.0.0.1:8000"


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def next_tick(ws, timeout=3):
    while True:
        msg = json.loads(ws.recv(timeout=timeout))
        if "event" not in msg:
            return msg


state = call("GET", "/state")
assert state["running"] is False and "logreg" in state["models"], state

with connect("ws://127.0.0.1:8000/ws") as ws:
    call("POST", "/control", {"action": "play", "speed": 50})
    ticks = [next_tick(ws) for _ in range(60)]
    assert [t["tick"] for t in ticks] == list(range(ticks[0]["tick"], ticks[0]["tick"] + 60))
    for t in ticks:
        assert t["best_bid"] < t["best_ask"] and t["spread"] == t["best_ask"] - t["best_bid"]
        assert [b[0] for b in t["bids"]] == sorted((b[0] for b in t["bids"]), reverse=True)
        assert [a[0] for a in t["asks"]] == sorted(a[0] for a in t["asks"])
        assert len(t["bids"]) <= 15 and len(t["asks"]) <= 15
        for key in ("cash", "inventory", "equity", "pnl", "trade_count", "fees_paid", "p_up", "action", "max_drawdown"):
            assert key in t["bot"], key
    assert any(t["bot"]["p_up"] is not None for t in ticks[31:])

    call("POST", "/control", {"action": "pause"})
    try:
        while True:
            ws.recv(timeout=0.5)
    except TimeoutError:
        pass
    last = call("GET", "/state")["tick"]
    call("POST", "/control", {"action": "step"})
    stepped = next_tick(ws)
    assert stepped["tick"] == last + 1, (stepped["tick"], last)

    history = call("GET", "/history?n=20")
    assert len(history) == 20 and history[-1]["tick"] == stepped["tick"]

    call("POST", "/settings", {"model": "none", "threshold": 0.6, "fee": 1.0, "max_pos": 20,
                                "informed_prob": 0.15, "trend": True, "fair_weight": 1.0, "seed": 5})
    event = json.loads(ws.recv(timeout=3))
    assert event["event"] == "reset" and event["settings"]["model"] == "none"
    call("POST", "/control", {"action": "play", "speed": 50})
    after = [next_tick(ws) for _ in range(40)]
    assert after[0]["tick"] == 1
    assert all(t["bot"]["p_up"] is None for t in after)
    call("POST", "/control", {"action": "pause"})

experiments = call("GET", "/experiments")
assert len(experiments) == 5 and experiments[0]["name"] == "baseline"

try:
    call("POST", "/settings", {"model": "gpt", "threshold": 0.6, "fee": 1, "max_pos": 20,
                                "informed_prob": 0.1, "trend": True, "fair_weight": 1, "seed": 1})
    raise SystemExit("bad model should have been rejected")
except urllib.error.HTTPError as e:
    assert e.code == 422

print("Server tests passed")
