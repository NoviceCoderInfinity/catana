"""E20: E18 with an ENSEMBLE of re-ranker networks (weights_*.npz averaged); based on the s2 re-ranker (team's other session) on our current core with E14's weights (denial + hex concentration).
catana's E7 (F value + extension terms + whole-turn beam search) proposes; our compact-feature
net picks between E7's two best first moves. config.json: {"gap": null} reranks always,
{"gap": 3e7} only when E7 scores the two within that many of F's units (1e8 = 1 card per roll).
Optional "budget": [cap_s, frac, reserve_s] replaces E7's per-decision CPU budget
min(cap, frac * (cpu_left - reserve)); E7's own is [0.15, 0.5, 0.06].
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import AT, Brain, Config  # noqa: E402
import compact  # noqa: E402

#: Below this much CPU left in the game, play a rule move (no copies, no evaluation).
RULE_BELOW_S = 0.06


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"))

    def __init__(self):
        super().__init__()
        import glob
        self.nets = []
        for f in sorted(glob.glob(os.path.join(HERE, "weights_*.npz"))):
            w = np.load(f)
            self.nets.append(tuple(w[k] for k in ("mu", "sd", "W1", "b1", "W2", "b2")))
        cfg = json.load(open(os.path.join(HERE, "config.json")))
        self.gap = cfg["gap"]
        self.cap, self.frac, self.reserve = cfg.get("budget", [0.15, 0.5, 0.06])

    def budget(self, obs):
        left = obs.cpu_left
        if left is None:
            return 0.010
        return max(0.0, min(self.cap, self.frac * (left - self.reserve)))

    def search_move(self, obs, actions):
        # Even with no time to deepen, E7 still scores every legal move with its heavier evaluator,
        # which costs more than the 12.5 ms a decision earns. Below the reserve, spend less:
        # F's 1-ply move, then a rule move with no game copies at all.
        left = obs.cpu_left
        if left is not None and left < RULE_BELOW_S:
            return self.rule_move(obs, actions)
        if left is not None and left < self.reserve:
            return self.f_move(obs, actions)
        # E7's search, unchanged, up to its sorted list of [value, index, successor]
        t0 = time.process_time()
        deadline = t0 + self.budget(obs)
        me = obs.me
        world = obs.sample_world(self.rng)
        children = []
        for i, a in enumerate(actions):
            v, g = self.score_action(world, a, me)
            children.append([v, i, g])
        children.sort(key=lambda c: -c[0])
        for depth in range(2, self.cfg.max_depth + 1):
            if time.process_time() > deadline:
                break
            improved = False
            for c in children[:self.cfg.beam]:
                g = c[2]
                if g is None or not self.my_turn_continues(g, me):
                    continue
                v = self.best_continuation(g, me, depth - 1, deadline)
                if v is not None and v > c[0]:
                    c[0] = v
                    improved = True
                if time.process_time() > deadline:
                    break
            children.sort(key=lambda c: -c[0])
            if not improved:
                break
        return self.rerank(children, me, obs)

    def rerank(self, children, me, obs):
        top = children[:2]
        if len(top) < 2 or any(c[2] is None for c in top):
            return top[0][1]
        if self.gap is not None and top[0][0] - top[1][0] > self.gap:
            return top[0][1]
        if obs.cpu_left is not None and obs.cpu_left < 0.05:
            return top[0][1]
        try:
            V = np.stack([compact.vector(c[2], me) for c in top])
            score = np.zeros(len(top))
            for mu, sd, W1, b1, W2, b2 in self.nets:  # average the members' logits
                score += np.maximum(((V - mu) / sd) @ W1 + b1, 0) @ W2 + b2
            return top[int(np.argmax(score))][1]
        except Exception:
            return top[0][1]
