"""Pool opponent: catanatron VictoryPointPlayer (greedy on VP, otherwise random): a different style."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _wrap import make_agent  # noqa: E402
from catanatron.players.search import VictoryPointPlayer  # noqa: E402

Agent = make_agent(VictoryPointPlayer)
