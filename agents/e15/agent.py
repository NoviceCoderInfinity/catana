"""E15: E7 + scarcity premium (+1e8 x production weighted by this board's resource scarcity)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"))
