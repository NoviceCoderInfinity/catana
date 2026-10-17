"""E10: E7 (F+ext+denial, whole-turn search) + 1e7 * learned P(win) logit as a low-tier term."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"),
                    value_model=os.path.join(HERE, "value.npz"), hybrid_scale=1e7)
