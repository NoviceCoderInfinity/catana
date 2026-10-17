"""E9: E3's whole-turn search, scored by the learned value (MLP, P(win) logit; core/value_v1.npz)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, value_model=os.path.join(HERE, "value.npz"))
