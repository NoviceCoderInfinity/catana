"""Pool opponent: F re-weighted toward development cards and the army (knights, dev cards in hand)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _wrap import make_agent  # noqa: E402
from catanatron.players.value import DEFAULT_WEIGHTS, ValueFunctionPlayer  # noqa: E402

W = dict(DEFAULT_WEIGHTS, hand_devs=3e7, army_size=4e7, hand_synergy=1e6)


class _P(ValueFunctionPlayer):
    def __init__(self, color):
        super().__init__(color, "C", W)


Agent = make_agent(_P)
