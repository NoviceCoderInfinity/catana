"""E17: E14 with a wider clock safety margin (150 ms reserve, rule moves below 100 ms left)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"),
                    reserve=0.15, panic=0.10)
