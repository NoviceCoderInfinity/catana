"""Pool opponent: catanatron's SameTurnAlphaBetaPlayer (depth 2) on a sampled world.

Too slow for the official clock; the arena runs pool opponents unclocked (--no-clock-b), so this
stands in for a searching opponent, not for anything that could be submitted as is.
"""
import random

from catanatron.players.minimax import SameTurnAlphaBetaPlayer as _AB


class Agent:
    def __init__(self):
        self.rng = random.Random(0)
        self.players = {}

    def decide(self, obs, playable_actions) -> int:
        world = obs.sample_world(self.rng)
        p = self.players.get(obs.me)
        if p is None:
            p = self.players[obs.me] = _AB(obs.me, depth=2)
        choice = p.decide(world, list(playable_actions))
        return list(playable_actions).index(choice)
