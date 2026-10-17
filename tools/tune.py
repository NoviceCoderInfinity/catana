"""Tune evaluation weights on win rate against a mixed opponent pool (evolution strategy).

    python tools/tune.py --base agents/e3 --run t1 --gens 15 --pop 10 --games 160

Search space: log-multipliers on selected weights (F's and our extensions). Each generation, every
candidate plays the SAME boards and dice (common random numbers) against every pool opponent;
fitness = mean win rate over the pool (no-winner = loss). Uses the tuning boards (from 100000),
never the test boards. The best mean so far is written to tune/<run>/best.json, and every
candidate's result to tune/<run>/log.jsonl.

Pool: F, F-contender, noisy F, and the base agent itself (so a candidate cannot win by beating F
alone). Selection is (mu/mu, lambda) with log-normal steps, sigma halved when no progress.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402

ROOT = arena.ROOT
TUNED = {  # (group, key): bounds on the log-multiplier
    ("f", "production"): 1.0, ("f", "enemy_production"): 1.0, ("f", "reachable_production_1"): 1.5,
    ("f", "buildable_nodes"): 1.5, ("f", "hand_synergy"): 1.5, ("f", "longest_road"): 1.5,
    ("f", "num_tiles"): 2.0, ("f", "hand_devs"): 2.0, ("f", "army_size"): 2.0,
    ("ext", "road_lead"): 2.0, ("ext", "army_lead"): 2.0, ("ext", "knight_hand"): 2.0,
    ("ext", "dev_hand"): 2.0, ("ext", "port2"): 2.0, ("ext", "port3"): 2.0,
    ("ext", "discard_risk"): 2.0, ("ext", "steal"): 2.0, ("ext", "hidden_vp"): 3.0,
    ("ext", "opp_missing"): 2.0, ("ext", "concentration"): 2.0,
}
POOL = ["agents/f_copy/agent.py", "pool/f_contender.py", "pool/f_noisy.py"]

AGENT_TEMPLATE = '''import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search={search}, weights_file=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json"))
'''


def base_weights(agent_dir):
    """Defaults from the core, overridden by the base agent's weights.json if it has one."""
    sys.path.insert(0, os.path.join(ROOT, "core"))
    from brain import EXT_WEIGHTS
    from catanatron.players.value import DEFAULT_WEIGHTS
    w = {"f": dict(DEFAULT_WEIGHTS), "ext": dict(EXT_WEIGHTS)}
    path = os.path.join(ROOT, agent_dir, "weights.json")
    if os.path.exists(path):
        with open(path) as f:
            over = json.load(f)
        for g in w:
            w[g].update(over.get(g, {}))
    return w


def weights_from(x, base):
    w = json.loads(json.dumps(base))
    for (g, k), xi in zip(TUNED, x):
        w[g][k] = base[g][k] * math.exp(xi)
    return w


def make_agent(dirpath, weights, search):
    os.makedirs(dirpath, exist_ok=True)
    link = os.path.join(dirpath, "brain.py")
    if not os.path.exists(link):
        os.symlink(os.path.join(ROOT, "core", "brain.py"), link)
    with open(os.path.join(dirpath, "agent.py"), "w") as f:
        f.write(AGENT_TEMPLATE.format(search=search))
    with open(os.path.join(dirpath, "weights.json"), "w") as f:
        json.dump(weights, f, indent=1)
    return os.path.join(dirpath, "agent.py")


def fitness(agent_path, opponents, games, seed0, workers, cpu_scale=2.0):
    rates = []
    for b in opponents:
        res, _ = arena.match_up(agent_path, b, games, seed0, workers, clock_b=False, cpu_scale=cpu_scale)
        rates.append(res["win_rate"])
    return sum(rates) / len(rates), rates


def main():
    arena.ensure_hash_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="agents/e3", help="agent dir whose search setting is used; also a pool member")
    ap.add_argument("--run", required=True)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--games", type=int, default=160, help="games per opponent per candidate")
    ap.add_argument("--sigma", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--search", default="True")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu-scale", type=float, default=2.0,
                    help="clock charge multiplier; set so F's CPU/game here x scale ~ 130 ms (scoring machine)")
    ap.add_argument("--pool", nargs="*", default=None, help="override the opponent pool (agent files)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    run_dir = os.path.join(ROOT, "tune", args.run)
    os.makedirs(run_dir, exist_ok=True)
    base = base_weights(args.base)
    opponents = [os.path.join(ROOT, p) for p in (args.pool or POOL)] + [os.path.join(ROOT, args.base, "agent.py")]
    workers = args.workers or None
    bounds = list(TUNED.values())
    mean = [0.0] * len(TUNED)
    sigma = args.sigma
    mu = max(2, args.pop // 3)

    best_fit, best_x = None, list(mean)
    for gen in range(args.gens):
        seed0 = arena.TRAIN_SEED0 + gen * 1000  # new tuning boards each generation, shared by all candidates
        cands = [list(mean)]  # always re-score the current mean on this generation's boards
        while len(cands) < args.pop:
            cands.append([max(-b, min(b, m + rng.gauss(0, sigma))) for m, b in zip(mean, bounds)])
        scored = []
        for k, x in enumerate(cands):
            path = make_agent(os.path.join(run_dir, f"g{gen:02d}_c{k:02d}"), weights_from(x, base), args.search)
            t0 = time.time()
            fit, rates = fitness(path, opponents, args.games, seed0, workers, args.cpu_scale)
            scored.append((fit, x))
            with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
                f.write(json.dumps(dict(gen=gen, cand=k, fit=fit, rates=rates, x=x, sigma=sigma,
                                        secs=round(time.time() - t0))) + "\n")
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        scored.sort(key=lambda s: -s[0])
        mean_fit = scored_mean = next(f for f, x in scored if x is cands[0])
        elite = [x for _, x in scored[:mu]]
        new_mean = [sum(col) / mu for col in zip(*elite)]
        if scored[0][0] <= scored_mean + 0.01:
            sigma *= 0.7
        mean = new_mean
        if best_fit is None or scored[0][0] > best_fit:
            best_fit, best_x = scored[0]
        with open(os.path.join(run_dir, "best.json"), "w") as f:
            json.dump(dict(gen=gen, best_fit=best_fit, weights=weights_from(best_x, base),
                           mean_weights=weights_from(mean, base), x=best_x, mean_x=mean), f, indent=1)
        print(f"gen {gen:2d}: mean-cand {mean_fit:.3f}  best {scored[0][0]:.3f}  top-{mu} "
              f"{sum(f for f, _ in scored[:mu]) / mu:.3f}  sigma {sigma:.2f}", flush=True)


if __name__ == "__main__":
    main()
