"""Round-3 re-ranker data: self-play where E18's own search proposes the moves.

    python tools/gen_e18.py --games 2000 --seed0 300000 --workers 10 --out data/r3_a.npz

Adapted from the team's other session's gen2.py (experiments/nn_value): there F proposed the
candidates; here E18's whole-turn search does, so the data covers the close calls the re-ranker
actually judges inside our agent (expert iteration). Per decision, on the mover's masked view:
5% a uniformly random legal move, 50% E18's own pick (search + current network on close calls),
otherwise a random one of the search's top 3. Half the chosen positions are recorded with
compact.vector from the mover's seat, labelled 1 if the mover won. Same format as gen2.py, so
train.py can mix rounds. The search gets a fixed 10 ms per decision (no clock in self-play).
"""
import argparse
import os
import random
import sys
import time
import types
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402

ROOT = arena.ROOT
AGENT = os.path.join(ROOT, "agents", "e18", "agent.py")
EPS, P_OWN, TOPK, KEEP = 0.05, 0.5, 3, 0.5
_AGENTS = {}


def _agent():
    if "a" not in _AGENTS:
        a = arena.load_agent(AGENT)
        a.budget = types.MethodType(lambda self, obs: 0.010, a)
        own_rerank = a.rerank

        def rerank(self, children, me, obs):
            self._children = children
            return own_rerank(children, me, obs)
        a.rerank = types.MethodType(rerank, a)
        _AGENTS["a"] = a
    return _AGENTS["a"]


def play(seed):
    import catan_kit  # noqa: F401
    from catan_kit.obs import Obs, masked_copy
    from catanatron.game import Game
    from catanatron.models.player import Color, Player, RandomPlayer
    sys.path.insert(0, os.path.dirname(AGENT))
    import compact
    agent = _agent()
    rng = random.Random(seed ^ 0x5EED)
    rows = []

    class Recorder(Player):
        def decide(self, game, actions):
            if len(actions) == 1:
                return actions[0]
            view = masked_copy(game, self.color, rng)
            view.state.players = [RandomPlayer(c) for c in view.state.colors]
            obs = Obs(view, self.color)
            agent._children = None
            engine_state = random.getstate()
            own = agent.search_move(obs, list(actions))
            random.setstate(engine_state)  # the agent's search must not move the engine's dice
            ch = agent._children
            u = rng.random()
            if ch is None or u < EPS:
                i = rng.randrange(len(actions))
                succ = None
            elif u < EPS + P_OWN:
                i = own
                succ = next((c[2] for c in ch if c[1] == i), None)
            else:
                c = rng.choice(ch[:TOPK])
                i, succ = c[1], c[2]
            if succ is not None and rng.random() < KEEP:
                rows.append((self.color, compact.vector(succ, self.color)))
            return actions[i]

    random.seed(seed)
    game = Game([Recorder(Color.RED), Recorder(Color.BLUE)], seed=seed)
    winner = game.play()
    X = np.asarray([v for _, v in rows], dtype=np.float32)
    y = np.asarray([c == winner for c, _ in rows], dtype=np.float32)
    return X, y, np.full(len(y), seed, dtype=np.int32)


def main():
    arena.ensure_hash_seed()
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--seed0", type=int, default=300000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)) or ".", exist_ok=True)
    t = time.time()
    with Pool(a.workers) as pool:
        parts = pool.map(play, range(a.seed0, a.seed0 + a.games), chunksize=4)
    X = np.concatenate([q[0] for q in parts])
    y = np.concatenate([q[1] for q in parts])
    g = np.concatenate([q[2] for q in parts])
    np.savez_compressed(os.path.join(ROOT, a.out), X=X, y=y, game=g)
    print(f"{a.games} games, {len(y)} positions x {X.shape[1]} features, {time.time() - t:.1f} s wall, "
          f"{a.workers} workers, win frac {y.mean():.3f}")


if __name__ == "__main__":
    main()
