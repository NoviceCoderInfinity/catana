"""Compact position encoding, from the mover's seat (P0 = me, P1 = opponent).

Derived features only: production, reachability, ports, hands, VPs, bank. No per-node or per-tile
one-hots, which let a net memorise boards instead of learning what a good position is.
"""
import numpy as np
from catanatron import features as cf
from catanatron.models.enums import RESOURCES
from catanatron.state_functions import player_key

#: Port distance is inf when a player has no road route to a port; use a large finite distance.
NO_ROUTE = 20.0
_PROD_ROBBER = cf.build_production_features(True)
_PROD_TOTAL = cf.build_production_features(False)


def _dicts(game, color):
    yield _PROD_ROBBER(game, color)
    yield _PROD_TOTAL(game, color)
    yield cf.reachability_features(game, color, 2)
    yield cf.port_distance_features(game, color)
    yield cf.player_features(game, color)
    yield cf.resource_hand_features(game, color)
    yield cf.game_features(game, color)


def _extra(game, color):
    st = game.state
    opp = next(c for c in st.colors if c != color)
    ko, ps = player_key(st, opp), st.player_state
    return {
        **{f"P1_{r}_IN_HAND_EXACT": ps[f"{ko}_{r}_IN_HAND"] for r in RESOURCES},
        "P0_BUILDABLE_NODES": len(st.board.buildable_node_ids(color)),
        "P1_BUILDABLE_NODES": len(st.board.buildable_node_ids(opp)),
        "TURN": st.num_turns,
    }


_NAMES = None


def vector(game, color):
    global _NAMES
    merged = {}
    for d in _dicts(game, color):
        merged.update(d)
    merged.update(_extra(game, color))
    if _NAMES is None:
        _NAMES = sorted(merged)
    v = np.fromiter((float(merged[n]) for n in _NAMES), dtype=np.float32, count=len(_NAMES))
    v[np.isinf(v)] = NO_ROUTE
    return v
