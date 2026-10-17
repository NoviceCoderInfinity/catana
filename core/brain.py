"""Search + evaluation agent core.

    value(state)  = F's 13 features (catanatron ValueFunctionPlayer, DEFAULT_WEIGHTS)
                  + optional extensions (Longest Road / Largest Army races, ports, discard risk,
                    dev cards, own hidden VP cards)
    search        = whole-turn search over our own moves (until END_TURN / dice), beam-limited and
                    stopped by a CPU budget derived from obs.cpu_left
    chance moves  = never "peeked": ROLL is scored as the position before rolling, a dev-card buy is
                    averaged over the cards that may be drawn, a robber steal adds a fixed bonus
    safety        = every decide() is wrapped: on any error fall back to F's 1-ply move, then index 0;
                    when the clock is nearly spent, a no-copy rule-based move

Everything the agent reads comes from obs and obs.sample_world (hidden info is redrawn there).
"""
import json
import os
import random
import time

from catanatron.models.enums import Action, ActionType
from catanatron.features import reachability_features
from catanatron.players.value import DEFAULT_WEIGHTS, base_fn
from catanatron.state_functions import (
    get_longest_road_length, get_played_dev_cards, player_key, player_num_resource_cards,
)

AT = ActionType
RESOURCES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]
PLAYABLE_DEVS = ["KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING"]

# Extension weights, in F's units (1 VP = 3e14, 1 expected card per roll = 1e8).
EXT_WEIGHTS = dict(
    hidden_vp=3e14,        # own VP cards: F counts public VPs only, so never values them
    road_lead=5e6,         # * clip(my longest road - opp longest road, -3, 3)
    army_lead=5e6,         # * clip(my knights played - opp knights played, -2, 2)
    knight_hand=3e6,       # per unplayed knight
    dev_hand=3e6,          # per unplayed YoP / Monopoly / Road Building
    port2=3e7,             # 2:1 port * my production of that resource
    port3=1e7,             # 3:1 port * my total production
    discard_risk=-2e6,     # * cards I would lose on a 7 (floor(n/2) if n > 7), * P(7) ~ 1/6
    steal=2e6,             # bonus for a robber move that steals
    # added after the strategy research; 0 = off, so earlier agents are unchanged
    res_bias=0.0,          # * sum_r my_prod[r] * (RES_BIAS[r] - 1): wheat/ore > wood/brick > sheep
    opp_missing=0.0,       # per resource the opponent has no production of (denial / robber scarcity)
    reach_race=0.0,        # * (my - opp) production reachable with 0-1 more roads (expansion race)
    concentration=0.0,     # * largest share of my production coming from one hex (robber target)
    scarcity=0.0,          # * sum_r my_prod[r] * (scarcity[r] - 1); scarce = few pips on this board
)
RES_BIAS = {"WHEAT": 1.25, "ORE": 1.2, "WOOD": 0.9, "BRICK": 0.9, "SHEEP": 0.75}


class Config:
    def __init__(self, extensions=True, search=True, beam=4, max_depth=4, weights_file=None, opening=False,
                 value_model=None, hybrid_scale=None, committee=None, opening_search=False,
                 reserve=0.06, panic=0.025):
        # clock safety: keep `reserve` seconds of the allowance unspent by search, and switch to the
        # copy-free rule move below `panic` seconds (covers per-decision harness costs in long games)
        self.reserve, self.panic = reserve, panic
        # opening_search: for initial settlements, simulate the rest of the setup (our road, the
        # opponent's greedy replies by our own evaluation from its side, our next pick) and score
        # the final setup position, instead of scoring the settlement alone
        self.opening_search = opening_search
        # committee: list of weight dicts {"f": {...}, "ext": {...}} (overrides on top of this config's
        # weights). Every searched position is scored by each member; the move is chosen by summed
        # ranks (Borda). Member 0 should be the main evaluation: it orders the beam.
        self.committee = committee
        self.hybrid_scale = hybrid_scale  # if set: value = F+ext + hybrid_scale * learned logit
        self.value_model = value_model  # path to a learned P(win) model (tools/train_value.py); None = F + ext
        self.extensions = extensions
        self.opening = opening  # plan the two initial settlements as a pair (core/opening.py)
        self.search = search
        self.beam = beam
        self.max_depth = max_depth
        self.f_weights = dict(DEFAULT_WEIGHTS)
        self.ext_weights = dict(EXT_WEIGHTS)
        if weights_file and os.path.exists(weights_file):
            with open(weights_file) as f:
                w = json.load(f)
            self.f_weights.update(w.get("f", {}))
            self.ext_weights.update(w.get("ext", {}))


def _tile_production(state, color):
    """My expected cards per roll from each hex (robber-aware), keyed by hex id."""
    board = state.board
    robbed = board.map.land_tiles.get(board.robber_coordinate)
    per = {}
    b = state.buildings_by_color[color]
    for mult, nodes in ((1, b["SETTLEMENT"]), (2, b["CITY"])):
        for n in nodes:
            for tile in board.map.adjacent_tiles[n]:
                if tile.resource is not None and tile is not robbed:
                    per[tile.id] = per.get(tile.id, 0.0) + mult * (6 - abs(7 - tile.number)) / 36
    return per


def _scarcity(cmap):
    """Per-resource multiplier: mean board pips per resource / this resource's pips, clipped."""
    pips = dict.fromkeys(RESOURCES, 0.0)
    for tile in cmap.land_tiles.values():
        if tile.resource is not None:
            pips[tile.resource] += 6 - abs(7 - tile.number)
    mean = sum(pips.values()) / 5
    return {r: max(0.8, min(1.5, mean / max(p, 1.0))) for r, p in pips.items()}


def _production(state, color):
    """Expected cards per roll for `color`, per resource, robber-aware."""
    board = state.board
    robbed = board.map.land_tiles.get(board.robber_coordinate)
    prod = dict.fromkeys(RESOURCES, 0.0)
    b = state.buildings_by_color[color]
    for mult, nodes in ((1, b["SETTLEMENT"]), (2, b["CITY"])):
        for n in nodes:
            for tile in board.map.adjacent_tiles[n]:
                if tile.resource is not None and tile is not robbed:
                    prod[tile.resource] += mult * (6 - abs(7 - tile.number)) / 36
    return prod


class Evaluator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.f_fn = base_fn(cfg.f_weights)

    def __call__(self, game, me):
        v = self.f_fn(game, me)
        if not self.cfg.extensions:
            return v
        w = self.cfg.ext_weights
        st = game.state
        ps = st.player_state
        mk = player_key(st, me)
        opp = next(c for c in st.colors if c != me)
        ok = player_key(st, opp)
        v += w["hidden_vp"] * (ps[f"{mk}_ACTUAL_VICTORY_POINTS"] - ps[f"{mk}_VICTORY_POINTS"])
        lr = get_longest_road_length(st, me) - get_longest_road_length(st, opp)
        v += w["road_lead"] * max(-3, min(3, lr))
        army = get_played_dev_cards(st, me, "KNIGHT") - get_played_dev_cards(st, opp, "KNIGHT")
        v += w["army_lead"] * max(-2, min(2, army))
        v += w["knight_hand"] * ps[f"{mk}_KNIGHT_IN_HAND"]
        v += w["dev_hand"] * sum(ps[f"{mk}_{d}_IN_HAND"] for d in PLAYABLE_DEVS[1:])
        prod = _production(st, me)
        total = sum(prod.values())
        for port in st.board.get_player_port_resources(me):
            v += w["port3"] * total if port is None else w["port2"] * prod[port]
        if w["res_bias"]:
            v += w["res_bias"] * sum(p * (RES_BIAS[r] - 1) for r, p in prod.items())
        if w["opp_missing"]:
            oprod = _production(st, opp)
            v += w["opp_missing"] * sum(1 for p in oprod.values() if p == 0)
        if w["concentration"]:
            per = _tile_production(st, me)
            if per:
                v += w["concentration"] * max(per.values())
        if w["scarcity"]:
            sc = _scarcity(st.board.map)
            v += w["scarcity"] * sum(p * (sc[r] - 1) for r, p in prod.items())
        if w["reach_race"]:
            rf = reachability_features(game, me, 2)
            race = sum(rf[f"P0_{k}_ROAD_REACHABLE_{r}"] - rf[f"P1_{k}_ROAD_REACHABLE_{r}"]
                       for k in (0, 1) for r in RESOURCES)
            v += w["reach_race"] * race
        n = player_num_resource_cards(st, me)
        if n > st.discard_limit:
            v += w["discard_risk"] * (n // 2) / 6
        return v


class LearnedValue:
    """logit P(win) from core/features.py, with numpy inference (linear or one-hidden-layer MLP)."""

    def __init__(self, path):
        import numpy as np
        from features import features
        self.np, self.features = np, features
        z = np.load(path)
        self.kind = str(z["kind"])
        self.mean, self.scale = z["mean"], z["scale"]
        if self.kind == "linear":
            self.w, self.b = z["w"], float(z["b"][0])
        else:
            self.W1, self.b1, self.W2, self.b2 = z["W1"], z["b1"], z["W2"], float(z["b2"][0])

    def __call__(self, game, me):
        win = game.winning_color()
        if win is not None:
            return 1e3 if win == me else -1e3
        x = (self.features(game, me) - self.mean) / self.scale
        if self.kind == "linear":
            return float(x @ self.w + self.b)
        h = self.np.maximum(x @ self.W1 + self.b1, 0.0)
        return float(h @ self.W2 + self.b2)


class Brain:
    """Base class for our agents. Subclasses set CONFIG (a Config)."""
    CONFIG = Config()

    def __init__(self):
        self.cfg = self.CONFIG
        self.rng = random.Random(0)
        if self.cfg.value_model and self.cfg.hybrid_scale:
            base, learned, k = Evaluator(self.cfg), LearnedValue(self.cfg.value_model), self.cfg.hybrid_scale
            self.value = lambda game, me: base(game, me) + k * learned(game, me)
        elif self.cfg.value_model:
            self.value = LearnedValue(self.cfg.value_model)
        else:
            self.value = Evaluator(self.cfg)
        self.K = None
        if self.cfg.committee:
            import copy
            import numpy as np
            members = []
            for over in self.cfg.committee:
                c = copy.copy(self.cfg)
                c.f_weights = dict(self.cfg.f_weights, **over.get("f", {}))
                c.ext_weights = dict(self.cfg.ext_weights, **over.get("ext", {}))
                members.append(Evaluator(c))
            self.K = len(members)
            self.value = lambda game, me: np.array([m(game, me) for m in members])
            self._np = np
        self.f_value = base_fn(DEFAULT_WEIGHTS)
        self.stats = dict(decisions=0, fallbacks=0, panic=0, nodes=0)
        self._last_turn = None

    # ---------------------------------------------------------------- budget
    def budget(self, obs):
        """Seconds of CPU for this decision. Self-balancing: spends a fraction of what is banked
        above a reserve, so the average settles near the 12.5 ms increment."""
        left = obs.cpu_left
        if left is None:
            return 0.010
        return max(0.0, min(0.15, 0.5 * (left - self.cfg.reserve)))

    # ---------------------------------------------------------------- decide
    def decide(self, obs, playable_actions):
        self.stats["decisions"] += 1
        if self._last_turn is None or obs.turn < self._last_turn:
            # new game: reseed our world-sampling stream from the module `random`, which the harness
            # reseeds per game, so a game replays the same alone or mid-run
            self.rng.seed(random.getrandbits(64))
        self._last_turn = obs.turn
        try:
            left = obs.cpu_left
            if left is not None and left < self.cfg.panic:
                self.stats["panic"] += 1
                return self.rule_move(obs, playable_actions)
            return self.search_move(obs, playable_actions)
        except Exception:
            self.stats["fallbacks"] += 1
            try:
                return self.f_move(obs, playable_actions)
            except Exception:
                return 0

    def f_move(self, obs, actions):
        world = obs.sample_world(self.rng)
        best_i, best_v = 0, None
        for i, a in enumerate(actions):
            g = world.copy()
            try:
                g.execute(a)
            except Exception:
                continue
            v = self.f_value(g, obs.me)
            if best_v is None or v > best_v:
                best_i, best_v = i, v
        return best_i

    @staticmethod
    def rule_move(obs, actions):
        """No copies, no search: used only when the clock is almost spent."""
        order = {AT.ROLL: 0, AT.BUILD_CITY: 1, AT.BUILD_SETTLEMENT: 2, AT.MOVE_ROBBER: 3,
                 AT.DISCARD_RESOURCE: 3, AT.BUY_DEVELOPMENT_CARD: 4, AT.BUILD_ROAD: 5, AT.END_TURN: 6}
        best = min(range(len(actions)), key=lambda i: order.get(actions[i].action_type, 7))
        if actions[best].action_type == AT.MOVE_ROBBER:  # prefer a move that steals
            steals = [i for i, a in enumerate(actions) if a.action_type == AT.MOVE_ROBBER and a.value[1]]
            if steals:
                return steals[0]
        if actions[best].action_type == AT.DISCARD_RESOURCE:  # discard what we hold most of
            mine = obs.my_resources
            return max((i for i, a in enumerate(actions) if a.action_type == AT.DISCARD_RESOURCE),
                       key=lambda i: mine.get(actions[i].value, 0))
        return best

    # ---------------------------------------------------------------- search
    def search_move(self, obs, actions):
        t0 = time.process_time()
        deadline = t0 + self.budget(obs)
        me = obs.me
        world = obs.sample_world(self.rng)
        if self.cfg.opening and world.state.is_initial_build_phase:
            cands = [a.value for a in actions if a.action_type == AT.BUILD_SETTLEMENT]
            if len(cands) == len(actions):
                from opening import choose_settlement
                node = choose_settlement(world, me, cands)
                return next(i for i, a in enumerate(actions) if a.value == node)
        if (self.cfg.opening_search and world.state.is_initial_build_phase
                and all(a.action_type == AT.BUILD_SETTLEMENT for a in actions)):
            return self.opening_move(world, actions, me, deadline)
        # level 1: every legal move, scored statically (chance moves by expectation)
        children = []
        for i, a in enumerate(actions):
            v, g = self.score_action(world, a, me)
            children.append([v, i, g])
        if not self.cfg.search and not self.K:
            return max(children, key=lambda c: c[0])[1]
        # deepen the most promising moves while our turn continues, until the budget is spent
        children.sort(key=lambda c: -self._prim(c[0]))
        for depth in range(2, self.cfg.max_depth + 1):
            if time.process_time() > deadline:
                break
            improved = False
            for c in children[:self.cfg.beam]:
                g = c[2]
                if g is None or not self.my_turn_continues(g, me):
                    continue
                v = self.best_continuation(g, me, depth - 1, deadline)
                if v is not None and self._better(v, c[0]):
                    c[0] = self._vmax(v, c[0])
                    improved = True
                if time.process_time() > deadline:
                    break
            children.sort(key=lambda c: -self._prim(c[0]))
            if not improved:
                break
        if self.K:
            return self._borda(children)
        return children[0][1]

    # scalar values (one evaluation) or vectors (committee): helpers
    def _prim(self, v):
        return v[0] if self.K else v

    def _better(self, a, b):
        return bool((a > b).any()) if self.K else a > b

    def _vmax(self, a, b):
        return self._np.maximum(a, b) if self.K else max(a, b)

    def _borda(self, children):
        np = self._np
        V = np.stack([c[0] for c in children])            # (n_moves, K)
        ranks = V.argsort(0).argsort(0).sum(1)            # higher = better, summed over members
        best = max(range(len(children)), key=lambda j: (ranks[j], V[j, 0]))
        return children[best][1]

    def opening_move(self, world, actions, me, deadline):
        """Rank settlement spots by 1-ply value, then re-score the best ones by playing out the
        setup greedily (both sides use our evaluation from their own seat) until our next
        settlement is placed or setup ends; stop at the deadline."""
        first = []
        for i, a in enumerate(actions):
            v, g = self.score_action(world, a, me)
            first.append((v, i, g))
        first.sort(key=lambda x: -x[0])
        best_i, best_v = first[0][1], None
        for v, i, g in first[:8]:
            if time.process_time() > deadline:
                break
            sim = g
            mine_placed = False
            for _ in range(8):  # at most: our road, 2 x (opp settlement + road), our settlement + road
                st = sim.state
                if sim.winning_color() is not None or not st.is_initial_build_phase:
                    break
                mover = st.current_color()
                acts = sim.playable_actions
                if mover == me and acts[0].action_type == AT.BUILD_SETTLEMENT:
                    if mine_placed:
                        break
                    mine_placed = True
                nxt = None
                nxt_v = None
                for a in acts:
                    c = sim.copy()
                    c.execute(a, validate_action=False)
                    cv = self.value(c, mover)
                    if nxt_v is None or cv > nxt_v:
                        nxt, nxt_v = c, cv
                    if time.process_time() > deadline:
                        break
                sim = nxt
                if time.process_time() > deadline:
                    break
            final = self.value(sim, me)
            if best_v is None or final > best_v:
                best_i, best_v = i, final
        return best_i

    @staticmethod
    def my_turn_continues(game, me):
        st = game.state
        if game.winning_color() is not None:
            return False
        return st.current_color() == me and not st.is_initial_build_phase

    def best_continuation(self, game, me, depth, deadline):
        """Best value reachable by continuing our own turn from `game` (beam search)."""
        acts = game.playable_actions
        scored = []
        for a in acts:
            v, g = self.score_action(game, a, me)
            scored.append((v, g))
            if time.process_time() > deadline:
                break
        if not scored:
            return None
        scored.sort(key=lambda x: -self._prim(x[0]))
        best = scored[0][0]
        if self.K:  # each member keeps its own best continuation
            for v, _ in scored[1:]:
                best = self._np.maximum(best, v)
        if depth > 1:
            for v, g in scored[:max(1, self.cfg.beam // 2)]:
                if g is None or not self.my_turn_continues(g, me) or time.process_time() > deadline:
                    continue
                cv = self.best_continuation(g, me, depth - 1, deadline)
                if cv is not None and self._better(cv, best):
                    best = self._vmax(cv, best)
        return best

    def score_action(self, game, action, me):
        """(value, successor game or None if the successor is a chance outcome we must not expand)."""
        self.stats["nodes"] += 1
        t = action.action_type
        if t == AT.ROLL:
            return self.value(game, me), None  # never peek at the dice
        if t == AT.BUY_DEVELOPMENT_CARD:
            deck = game.state.development_listdeck
            if not deck:
                return (self._np.full(self.K, -1e30) if self.K else float("-inf")), None
            total = 0.0
            for card in sorted(set(deck)):
                g = game.copy()
                d = g.state.development_listdeck
                d.remove(card)
                d.append(card)  # the engine draws with pop()
                g.execute(action, validate_action=False)
                total += deck.count(card) / len(deck) * self.value(g, me)
            return total, None
        if t == AT.MOVE_ROBBER:
            coord, victim = action.value[0], action.value[1]
            g = game.copy()
            g.execute(Action(action.color, t, (coord, None) + tuple(action.value[2:])), validate_action=False)
            bonus = (self.cfg.ext_weights["steal"]
                     if (victim is not None and self.cfg.extensions
                         and (not self.cfg.value_model or self.cfg.hybrid_scale)) else 0.0)
            return self.value(g, me) + bonus, g
        g = game.copy()
        g.execute(action, validate_action=False)
        return self.value(g, me), g
