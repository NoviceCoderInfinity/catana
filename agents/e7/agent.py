"""E7: E3 + opponent resource denial (bonus per resource the opponent cannot produce)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"))
