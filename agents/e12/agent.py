"""E12: committee search. One whole-turn search; every position scored by 5 evaluations; the move
is chosen by summed ranks (Borda). Members: E7 (main), plain F, E6 resource bias, E8 expansion
race, catanatron's contender weights (all on top of E7's weights unless overridden)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain import EXT_WEIGHTS, Brain, Config  # noqa: E402
from catanatron.players.value import CONTENDER_WEIGHTS  # noqa: E402

COMMITTEE = [
    {},                                                    # E7
    {"ext": {k: 0.0 for k in EXT_WEIGHTS}},                # plain F (no extensions)
    {"ext": {"res_bias": 1e8}},                            # E6
    {"ext": {"reach_race": 1e7}},                          # E8
    {"f": dict(CONTENDER_WEIGHTS)},                        # contender weights + E7 extensions
]


class Agent(Brain):
    CONFIG = Config(extensions=True, search=True, weights_file=os.path.join(HERE, "weights.json"),
                    committee=COMMITTEE)
