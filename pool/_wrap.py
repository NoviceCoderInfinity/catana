"""Wrap a catanatron Player class as a kit agent that plays on a sampled world."""
import random


def make_agent(player_factory):
    class Agent:
        def __init__(self):
            self.rng = random.Random(0)
            self.players = {}

        def decide(self, obs, playable_actions):
            world = obs.sample_world(self.rng)
            p = self.players.get(obs.me)
            if p is None:
                p = self.players[obs.me] = player_factory(obs.me)
            acts = list(playable_actions)
            return acts.index(p.decide(world, acts))
    return Agent
