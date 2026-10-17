"""Pool opponent: F's 1-ply search with catanatron's alternative CONTENDER_WEIGHTS."""
import random

from catanatron.players.value import CONTENDER_WEIGHTS, base_fn

VALUE_FN = base_fn(CONTENDER_WEIGHTS)


class Agent:
    def __init__(self):
        self.rng = random.Random(0)

    def decide(self, obs, playable_actions) -> int:
        world = obs.sample_world(self.rng)
        best_i, best_v = 0, None
        for i, action in enumerate(playable_actions):
            successor = world.copy()
            try:
                successor.execute(action)
            except Exception:
                continue
            v = VALUE_FN(successor, obs.me)
            if best_v is None or v > best_v:
                best_i, best_v = i, v
        return best_i
