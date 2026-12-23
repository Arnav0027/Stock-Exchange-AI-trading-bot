import json
import os
import sys
from multiprocessing import Pool
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from dataset import generate
from bot import run_bot
from experiments import CONFIGS, to_arrays

SEEDS = list(range(100, 115))
TRAIN_SEED = 1


def train(sim_kwargs):
    X, y = to_arrays(generate(20000, seed=TRAIN_SEED, sim_kwargs=sim_kwargs))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    return model


def one_seed(args):
    model, sim_kwargs, seed = args
    X, y = to_arrays(generate(5000, seed=seed, sim_kwargs=sim_kwargs))
    accuracy = float(accuracy_score(y, model.predict(X)))
    majority = float(max(y.mean(), 1 - y.mean()))
    bot = run_bot(model, seed, n_ticks=10000, sim_kwargs=sim_kwargs, fee=1.0)
    rand = run_bot(None, seed, n_ticks=10000, sim_kwargs=sim_kwargs, fee=1.0)
    return {
        "seed": seed,
        "accuracy": accuracy,
        "majority": majority,
        "bot_pnl": bot["pnl"],
        "random_pnl": rand["pnl"],
        "trades": bot["trades"],
    }


def run_config(index):
    name, sim_kwargs = CONFIGS[index]
    model = train(sim_kwargs)
    jobs = [(model, sim_kwargs, seed) for seed in SEEDS]
    if (os.cpu_count() or 1) > 1:
        with Pool() as pool:
            runs = pool.map(one_seed, jobs)
    else:
        runs = [one_seed(j) for j in jobs]
    with open(f"experiments_part_{index}.json", "w") as f:
        json.dump({"name": name, "runs": runs}, f)
    pnls = [r["bot_pnl"] for r in runs]
    print(f"{name}: mean bot pnl {np.mean(pnls):+.0f}, profitable in {sum(p > 0 for p in pnls)}/{len(pnls)} seeds")


def summarize(part):
    runs = part["runs"]
    pnl = np.array([r["bot_pnl"] for r in runs])
    return {
        "name": part["name"],
        "accuracy": round(float(np.mean([r["accuracy"] for r in runs])), 4),
        "majority": round(float(np.mean([r["majority"] for r in runs])), 4),
        "bot_pnl": round(float(pnl.mean())),
        "bot_pnl_std": round(float(pnl.std(ddof=1))),
        "bot_pnl_min": round(float(pnl.min())),
        "bot_pnl_max": round(float(pnl.max())),
        "random_pnl": round(float(np.mean([r["random_pnl"] for r in runs]))),
        "trades": round(float(np.mean([r["trades"] for r in runs]))),
        "runs": len(runs),
        "profitable_runs": int((pnl > 0).sum()),
    }


def merge():
    parts = []
    for i in range(len(CONFIGS)):
        with open(f"experiments_part_{i}.json") as f:
            parts.append(json.load(f))
    summary = [summarize(p) for p in parts]
    with open("experiments.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open("experiments_multi.json", "w") as f:
        json.dump(parts, f)
    for s in summary:
        print(f"{s['name']:28s} acc {s['accuracy']:.3f} maj {s['majority']:.3f} "
              f"bot {s['bot_pnl']:+7d} (sd {s['bot_pnl_std']}, min {s['bot_pnl_min']}, max {s['bot_pnl_max']}) "
              f"random {s['random_pnl']:+7d} profitable {s['profitable_runs']}/{s['runs']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    elif len(sys.argv) > 2 and sys.argv[1] == "run":
        for i in sys.argv[2:]:
            run_config(int(i))
    else:
        for i in range(len(CONFIGS)):
            run_config(i)
        merge()
