"""Fast local arena: plays agent files against each other in one process per worker.

Mirrors catan_kit.match.play_game: same boards, same dice (seeded from the public default key),
seats alternated per board, each agent sees only catan_kit's masked copy through an Obs, forced
moves are not shown to agents, and the CPU clock is enforced (random moves once it runs out).
Differences from the official script: no process isolation, and CPU is measured in-process with
time.process_time(), so treat it as a fast proxy and verify with `python -m catan_kit.evaluate`.

    python tools/arena.py --a agents/f_copy/agent.py --b pool/f_contender.py --games 400

A game with no winner counts as a loss for both sides, as in the official scoring.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

KIT = os.environ.get("CATAN_KIT") or next(
    (p for p in (os.path.expanduser("~/Code/catan-hackathon-agent"), os.path.expanduser("~/catan-agent-hackathon"))
     if os.path.isdir(p)), None)
sys.path.insert(0, KIT)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from catan_kit._patch import ensure_hash_seed  # noqa: E402

TEST_SEED0 = 990000   # test boards (the kit default); never tune on these
TRAIN_SEED0 = 100000  # tuning boards
HOLDOUT_SEED0 = 500000  # touched only before an upload


def load_agent(path):
    path = os.path.abspath(path)
    name = "agent_" + hashlib.md5(path.encode()).hexdigest()[:8]
    # each agent gets its own copies of our helper modules: a packaged snapshot and a dev agent must
    # not silently share one `brain` (the first one imported would win)
    for shared in ("brain", "features", "opening"):
        sys.modules.pop(shared, None)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    sys.path.insert(0, os.path.dirname(path))
    os.chdir(os.path.dirname(path))  # agents load files relative to their own directory
    try:
        spec.loader.exec_module(mod)
        return mod.Agent()
    finally:
        os.chdir(cwd)
        sys.path.remove(os.path.dirname(path))


class LocalSeat:
    def __init__(self, path, clocked=True, cpu_scale=1.0):
        from catanatron.models.player import RandomPlayer
        self.path = path
        self.cpu_scale = cpu_scale  # 2.0 emulates a core twice as slow (the scoring machine)
        self.recorder = None  # optional fn(view_game, color), called outside the agent's clock
        self.agent = load_agent(path)
        self.clocked = clocked
        self._RandomPlayer = RandomPlayer

    def player(self, color):
        from catanatron.models.player import Player
        seat = self

        class P(Player):
            def decide(self, game, playable_actions):
                return seat.decide(game, playable_actions)
        p = P(color)
        self.color = color
        return p

    def begin_game(self, seed):
        from catan_kit import match
        self.match = match
        self.fallback = random.Random(seed)
        self.mask_rng = random.Random(seed ^ 0x5EED)
        self.agent_seed = int.from_bytes(hashlib.sha256(f"agent:{seed}".encode()).digest()[:8], "big")
        self.agent_rng_state = random.Random(self.agent_seed).getstate()
        self.cpu = 0.0
        self.calls = self.errors = self.random_moves = 0
        self.over = None

    def allowance(self):
        m = self.match
        return min(m.CPU_BASE_S + (self.calls + 1) * m.CPU_PER_DECISION_S, m.CPU_MAX_S)

    def decide(self, game, playable_actions):
        from catan_kit.obs import Obs, masked_copy
        actions = list(playable_actions)
        if len(actions) == 1:
            return actions[0]
        if self.over:
            self.random_moves += 1
            return self.fallback.choice(actions)
        allow = self.allowance()
        if self.clocked and self.cpu > allow:
            self.over = "cpu"
            self.random_moves += 1
            return self.fallback.choice(actions)
        view = masked_copy(game, self.color, self.mask_rng)
        view.state.players = [self._RandomPlayer(c) for c in view.state.colors]
        view.seed = 0
        if self.recorder is not None:
            self.recorder(view, self.color)
        self.calls += 1
        # the agent gets its own `random` stream, as in its own process; the engine's is restored
        engine_state = random.getstate()
        random.setstate(self.agent_rng_state)
        t0 = time.process_time()
        try:
            obs = Obs(view, self.color)
            obs.cpu_left = (allow - self.cpu) / self.cpu_scale if self.clocked else None
            idx = self.agent.decide(obs, actions)
        except Exception:
            idx = None
        self.cpu += (time.process_time() - t0) * self.cpu_scale
        self.agent_rng_state = random.getstate()
        random.setstate(engine_state)
        if self.clocked and self.cpu > allow:
            self.over = "cpu"  # the harness would have stopped waiting; this move is random
            self.random_moves += 1
            return self.fallback.choice(actions)
        if type(idx) is not int or not 0 <= idx < len(actions):
            self.errors += 1
            self.random_moves += 1
            return self.fallback.choice(actions)
        return actions[idx]

    def record(self):
        return dict(cpu_s=round(self.cpu, 5), decisions=self.calls, over=self.over,
                    random_moves=self.random_moves, errors=self.errors)


_SEATS = {}


def _seat(side, path, clocked, cpu_scale):
    key = (side, path, clocked, cpu_scale)
    if key not in _SEATS:
        _SEATS[key] = LocalSeat(path, clocked, cpu_scale)
    return _SEATS[key]


def play_one(job):
    """job = (path_a, path_b, board_seed, game_index, clock_a, clock_b, vps, cpu_scale)"""
    path_a, path_b, board_seed, gi, clock_a, clock_b, vps, cpu_scale = job
    import catan_kit  # noqa: F401  determinism patches
    from catan_kit import match
    from catanatron.game import Game
    a, b = _seat("a", path_a, clock_a, cpu_scale), _seat("b", path_b, clock_b, 1.0)
    swap = gi % 2 == 1
    color_a = match.COLORS[1] if swap else match.COLORS[0]
    color_b = match.COLORS[0] if swap else match.COLORS[1]
    pa, pb = a.player(color_a), b.player(color_b)
    random.seed(board_seed)
    game = Game([pb, pa] if swap else [pa, pb], seed=board_seed, vps_to_win=vps)
    random.seed(match.dice_seed(board_seed, gi // 2))
    s = (board_seed * 1_000_003 + gi) & 0xFFFFFFFF
    a.begin_game(s)
    b.begin_game(s ^ 0xABCDEF)
    winner = game.play()
    return dict(game=gi, board_seed=board_seed,
                winner=None if winner is None else ("a" if winner == color_a else "b"),
                turns=game.state.num_turns, a=a.record(), b=b.record())


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def match_up(path_a, path_b, games=400, seed0=TEST_SEED0, workers=None, clock_a=True, clock_b=True, vps=10,
             cpu_scale=1.0):
    jobs = [(os.path.abspath(path_a), os.path.abspath(path_b), seed0 + i // 2, i, clock_a, clock_b, vps, cpu_scale)
            for i in range(games)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    with Pool(workers) as pool:
        recs = pool.map(play_one, jobs, chunksize=max(1, games // (workers * 4)))
    wins = sum(r["winner"] == "a" for r in recs)
    p, lo, hi = wilson(wins, games)
    cpu = [r["a"]["cpu_s"] for r in recs]
    return dict(a=path_a, b=path_b, games=games, seed0=seed0, cpu_scale=cpu_scale, wins=wins, win_rate=p, lo=lo, hi=hi,
                no_winner=sum(r["winner"] is None for r in recs),
                a_mean_cpu_ms=1000 * sum(cpu) / games, a_worst_cpu_ms=1000 * max(cpu),
                a_over_budget=sum(r["a"]["over"] is not None for r in recs),
                a_errors=sum(r["a"]["errors"] for r in recs),
                a_decisions=sum(r["a"]["decisions"] for r in recs),
                b_mean_cpu_ms=1000 * sum(r["b"]["cpu_s"] for r in recs) / games,
                b_over_budget=sum(r["b"]["over"] is not None for r in recs),
                mean_turns=sum(r["turns"] for r in recs) / games, wall_s=time.time() - t0), recs


def fmt(res):
    rel = lambda p: os.path.relpath(p, ROOT)  # noqa: E731
    return (f"{rel(res['a'])} vs {rel(res['b'])}: {res['win_rate']:.3f} [{res['lo']:.3f}-{res['hi']:.3f}] "
            f"({res['wins']}/{res['games']}, no-winner {res['no_winner']}) | A cpu mean {res['a_mean_cpu_ms']:.0f} ms "
            f"worst {res['a_worst_cpu_ms']:.0f} ms, over-clock {res['a_over_budget']}, errors {res['a_errors']} | "
            f"x{res['cpu_scale']:g} | B over-clock {res['b_over_budget']} | turns {res['mean_turns']:.0f} | {res['wall_s']:.0f}s")


def log_run(res, tag=""):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    row = dict(res, tag=tag, time=time.strftime("%Y-%m-%d %H:%M:%S"),
               a=os.path.relpath(res["a"], ROOT), b=os.path.relpath(res["b"], ROOT))
    with open(os.path.join(ROOT, "results", "runs.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    ensure_hash_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", nargs="+", required=True, help="one or more opponents")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=TEST_SEED0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-clock-b", action="store_true", help="opponent plays without the CPU clock")
    ap.add_argument("--cpu-scale", type=float, default=2.0,
                    help="A's CPU is charged this many times what the laptop measures (2 = scoring machine)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    results = []
    for b in args.b:
        res, _ = match_up(args.a, b, args.games, args.seed0, args.workers or None, clock_b=not args.no_clock_b,
                          cpu_scale=args.cpu_scale)
        print(fmt(res), flush=True)
        log_run(res, args.tag)
        results.append(res)
    if len(results) > 1:
        rates = sorted(r["win_rate"] for r in results)
        worst = rates[:max(1, len(rates) // 2)]
        print(f"pool mean {sum(rates) / len(rates):.3f} | worst-half mean {sum(worst) / len(worst):.3f}")


if __name__ == "__main__":
    main()
