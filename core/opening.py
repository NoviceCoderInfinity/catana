"""Opening placement: plan our two settlements as a pair instead of greedily.

2-player snake order: first player places 1, second player places 2, first player places 1.
For each candidate first settlement we assume the opponent then takes its greedy best spots
(1 or 2, depending on seat), and we add the value of our best compatible second settlement.
The pair value rewards total production, resource variety across both settlements, and ports
that fit what we produce. No game copies: everything comes from the static map, so it is cheap.
"""
from catanatron.models.board import STATIC_GRAPH

RESOURCES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]
# early-game resource bias: wood/brick for expansion, wheat/ore for cities and dev cards
BIAS = {"WOOD": 1.0, "BRICK": 1.0, "SHEEP": 0.8, "WHEAT": 1.1, "ORE": 1.0}
VARIETY = 0.04      # per distinct resource across the pair (~1.5 pips each)
PORT2 = 0.5         # 2:1 port: * our production of that resource
PORT3 = 0.15        # 3:1 port: * our total production


def _ports(cmap):
    by_node = {}
    for res, nodes in cmap.port_nodes.items():
        for n in nodes:
            by_node[n] = res  # None = 3:1
    return by_node


def node_prod(cmap, n):
    return {r: p for r, p in cmap.node_production[n].items()}


def single_value(cmap, n):
    return sum(p * BIAS.get(r, 1.0) for r, p in cmap.node_production[n].items())


def pair_value(cmap, nodes, ports):
    prod = dict.fromkeys(RESOURCES, 0.0)
    for n in nodes:
        for r, p in cmap.node_production[n].items():
            prod[r] += p
    v = sum(p * BIAS[r] for r, p in prod.items())
    v += VARIETY * sum(1 for p in prod.values() if p > 0)
    total = sum(prod.values())
    for n in nodes:
        if n in ports:
            res = ports[n]
            v += PORT3 * total if res is None else PORT2 * prod[res]
    return v


def _blocked(occupied):
    out = set(occupied)
    for n in occupied:
        out.update(STATIC_GRAPH.neighbors(n))
    return out


def _greedy(cmap, free, k):
    picks = []
    free = set(free)
    for _ in range(k):
        if not free:
            break
        n = max(free, key=lambda x: (single_value(cmap, x), -x))
        picks.append(n)
        free -= _blocked([n])
    return picks


def choose_settlement(game, me, candidates):
    """candidates: list of node ids we may build on now. Returns the node to build."""
    st = game.state
    cmap = st.board.map
    ports = _ports(cmap)
    mine = list(st.buildings_by_color[me]["SETTLEMENT"])
    land = set(cmap.land_nodes)
    occupied = list(st.board.buildings.keys())
    if mine:  # second settlement: complete the pair
        return max(candidates, key=lambda n: (pair_value(cmap, mine + [n], ports), -n))
    # first settlement: how many opponent picks happen before our second one?
    n_opp_before = 2 if not occupied else 0  # first player: opp places 2; second player: we place 2 in a row
    best, best_v = None, None
    shortlist = sorted(candidates, key=lambda n: -single_value(cmap, n))[:12]
    for s1 in shortlist:
        blocked = _blocked(occupied + [s1])
        free = [n for n in land if n not in blocked]
        opp = _greedy(cmap, free, n_opp_before)
        free2 = set(free) - _blocked(opp)
        if not free2:
            continue
        v = max(pair_value(cmap, [s1, s2], ports) for s2 in free2)
        if best_v is None or v > best_v:
            best, best_v = s1, v
    return best if best is not None else shortlist[0]
