"""Pool opponent: F re-weighted toward roads and expansion (Longest Road always counts, big reach)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _wrap import make_agent  # noqa: E402
from catanatron.players.value import DEFAULT_WEIGHTS, ValueFunctionPlayer  # noqa: E402

W = dict(DEFAULT_WEIGHTS, longest_road=3e7, reachable_production_1=3e7, buildable_nodes=1e7)


class _P(ValueFunctionPlayer):
    def __init__(self, color):
        super().__init__(color, "C", W)


Agent = make_agent(_P)
