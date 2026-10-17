"""E6: E3 + resource-weighted production (wheat 1.25, ore 1.2, wood/brick 0.9, sheep 0.75)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"))
