"""E3: F's value + extensions, whole-turn search."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain import Brain, Config  # noqa: E402


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True)
