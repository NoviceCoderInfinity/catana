"""Generate (features, outcome) data for a learned value function.

    python tools/gen_data.py --out data/v1 --games 3000

Plays a mix of matchups (our agents vs the pool and each other) on the TUNING boards (from 100000,
never the test boards). At every real decision, records the features of the position from the
deciding player's point of view (on its masked view, so no hidden information), and labels it
with whether that player went on to win (games with no winner: loss for both).
"""
import argparse
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402

ROOT = arena.ROOT
sys.path.insert(0, os.path.join(ROOT, "core"))

MATCHUPS = [  # (a, b) agent files; a mix so the data is not one policy's games only
    ("agents/e3/agent.py", "agents/f_copy/agent.py"),
    ("agents/e3/agent.py", "pool/f_contender.py"),
    ("agents/e3/agent.py", "agents/e3/agent.py"),
    ("agents/f_copy/agent.py", "agents/f_copy/agent.py"),
    ("agents/e3/agent.py", "pool/f_noisy.py"),
]


def play_recorded(job):
    path_a, path_b, board_seed, gi = job
    import catan_kit  # noqa: F401
    from catan_kit import match
    from catanatron.game import Game
    from features import features
    a, b = arena._seat("a", path_a, False, 1.0), arena._seat("b", path_b, False, 1.0)
    rows = []
    for seat in (a, b):
        seat.recorder = lambda view, color: rows.append((color, features(view, color)))
    swap = gi % 2 == 1
    color_a = match.COLORS[1] if swap else match.COLORS[0]
    color_b = match.COLORS[0] if swap else match.COLORS[1]
    pa, pb = a.player(color_a), b.player(color_b)
    random.seed(board_seed)
    game = Game([pb, pa] if swap else [pa, pb], seed=board_seed, vps_to_win=10)
    random.seed(match.dice_seed(board_seed, gi // 2))
    s = (board_seed * 1_000_003 + gi) & 0xFFFFFFFF
    a.begin_game(s)
    b.begin_game(s ^ 0xABCDEF)
    winner = game.play()
    X = np.stack([f for _, f in rows]) if rows else np.zeros((0, 1), np.float32)
    y = np.asarray([1 if (winner is not None and c == winner) else 0 for c, _ in rows], np.int8)
    g = np.full(len(rows), board_seed * 2 + gi % 2, np.int64)
    return X, y, g


def main():
    arena.ensure_hash_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--seed0", type=int, default=arena.TRAIN_SEED0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    for m, (pa, pb) in enumerate(MATCHUPS):
        n = args.games // len(MATCHUPS)
        seed0 = args.seed0 + m * 20000
        jobs = [(os.path.join(ROOT, pa), os.path.join(ROOT, pb), seed0 + i // 2, i) for i in range(n)]
        with Pool(workers) as pool:
            parts = pool.map(play_recorded, jobs, chunksize=4)
        X = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        g = np.concatenate([p[2] for p in parts])
        np.savez_compressed(os.path.join(ROOT, args.out, f"m{m}.npz"), X=X, y=y, g=g)
        print(f"{pa} vs {pb}: {n} games, {len(y)} positions, win frac {y.mean():.3f} ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
