"""Observable position features for a learned value function, from `me`'s point of view.

Only uses what an agent may see: own hand and VP cards, opponent's public VP, resource hand
(public in 2-player), dev-card COUNT, played dev cards, the board. Works on a sampled world
(obs.sample_world), where the opponent's hidden cards are random and therefore never read.
"""
import numpy as np
from catanatron.features import build_production_features, reachability_features
from catanatron.state_functions import get_longest_road_length, get_played_dev_cards, player_key

RES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]
DEVS = ["KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT"]
_prod_fn = build_production_features(True)

NAMES = (
    ["my_vp", "my_hidden_vp", "opp_vp", "vp_diff", "my_to_win", "opp_to_win"]
    + [f"my_prod_{r}" for r in RES] + [f"opp_prod_{r}" for r in RES]
    + ["my_prod", "opp_prod", "my_variety", "opp_variety"]
    + ["my_reach0", "my_reach1", "opp_reach0", "opp_reach1", "my_buildable"]
    + [f"my_hand_{r}" for r in RES] + ["my_hand", "opp_hand", "my_over7", "opp_over7"]
    + ["my_knight_hand", "my_other_dev_hand", "opp_dev_hand", "my_knights", "opp_knights", "army_lead",
       "my_army", "opp_army"]
    + ["my_lr", "opp_lr", "lr_lead", "my_road", "opp_road"]
    + ["my_port3", "my_port2_prod", "opp_port3", "opp_port2_prod"]
    + ["my_settle", "my_city", "opp_settle", "opp_city", "turn", "my_turn", "deck_left"]
)
DIM = len(NAMES)


def _ports(st, color, prod):
    p3, p2 = 0.0, 0.0
    for port in st.board.get_player_port_resources(color):
        if port is None:
            p3 = 1.0
        else:
            p2 += prod[port]
    return p3, p2


def features(game, me):
    st = game.state
    ps = st.player_state
    opp = next(c for c in st.colors if c != me)
    mk, ok = player_key(st, me), player_key(st, opp)
    pf = _prod_fn(game, me)
    myp = {r: pf[f"EFFECTIVE_P0_{r}_PRODUCTION"] for r in RES}
    opp_p = {r: pf[f"EFFECTIVE_P1_{r}_PRODUCTION"] for r in RES}
    rf = reachability_features(game, me, 2)
    reach = lambda p, k: sum(rf[f"{p}_{k}_ROAD_REACHABLE_{r}"] for r in RES)  # noqa: E731
    my_vp, opp_vp = ps[f"{mk}_ACTUAL_VICTORY_POINTS"], ps[f"{ok}_VICTORY_POINTS"]
    my_hand = [ps[f"{mk}_{r}_IN_HAND"] for r in RES]
    opp_hand = sum(ps[f"{ok}_{r}_IN_HAND"] for r in RES)
    mk_n, ok_n = get_played_dev_cards(st, me, "KNIGHT"), get_played_dev_cards(st, opp, "KNIGHT")
    my_lr, opp_lr = get_longest_road_length(st, me), get_longest_road_length(st, opp)
    m3, m2 = _ports(st, me, myp)
    o3, o2 = _ports(st, opp, opp_p)
    b_me, b_opp = st.buildings_by_color[me], st.buildings_by_color[opp]
    x = (
        [my_vp, my_vp - ps[f"{mk}_VICTORY_POINTS"], opp_vp, my_vp - opp_vp, max(0, 10 - my_vp), max(0, 10 - opp_vp)]
        + [myp[r] for r in RES] + [opp_p[r] for r in RES]
        + [sum(myp.values()), sum(opp_p.values()), sum(v > 0 for v in myp.values()), sum(v > 0 for v in opp_p.values())]
        + [reach("P0", 0), reach("P0", 1), reach("P1", 0), reach("P1", 1),
           len(st.board.buildable_node_ids(me))]
        + my_hand + [sum(my_hand), opp_hand, float(sum(my_hand) > 7), float(opp_hand > 7)]
        + [ps[f"{mk}_KNIGHT_IN_HAND"], sum(ps[f"{mk}_{d}_IN_HAND"] for d in DEVS[1:4]),
           sum(ps[f"{ok}_{d}_IN_HAND"] for d in DEVS), mk_n, ok_n, max(-3, min(3, mk_n - ok_n)),
           float(ps[f"{mk}_HAS_ARMY"]), float(ps[f"{ok}_HAS_ARMY"])]
        + [my_lr, opp_lr, max(-4, min(4, my_lr - opp_lr)), float(ps[f"{mk}_HAS_ROAD"]), float(ps[f"{ok}_HAS_ROAD"])]
        + [m3, m2, o3, o2]
        + [len(b_me["SETTLEMENT"]), len(b_me["CITY"]), len(b_opp["SETTLEMENT"]), len(b_opp["CITY"]),
           min(st.num_turns, 200) / 100, float(st.current_color() == me), len(st.development_listdeck)]
    )
    return np.asarray(x, np.float32)


assert len(NAMES) == DIM
