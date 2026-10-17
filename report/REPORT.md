# Search, a tiered evaluation and a learned tie-breaker for 2-player Catan

Team catana. Hyde AI Builder Hackathon, IIT Bombay, 17 October 2026.

## 1. Problem and constraints

The agent plays 2-player base Catan (10 VP, no trading between players, standard robber and
7-card discard) in the organisers' patched catanatron engine. It sees everything except the
opponent's unplayed development cards, and must decide on **one CPU core with about 12.5 ms per
decision** (a game clock of 300 ms + 12.5 ms per decision, at most 1.5 s per game). Strength is the
mean win rate against two anchors, F (catanatron's `ValueFunctionPlayer`, a 1-ply search over a
13-feature evaluation) and O (the organisers' trained bot); robustness is the mean win rate against
the half of the group-stage opponents we do worst against.

These constraints shaped every choice. The clock rules out deep search and large networks, and the
robustness score punishes an agent that only exploits F. So we aimed for a sound general player:
a cheap but well-shaped evaluation, a shallow search that fits the clock, and only those changes
that held up against a varied opponent pool and on boards we never tuned on.

## 2. Method

**Search.** At each decision we sample one world consistent with what we can see
(`obs.sample_world`) and score every legal move. We then deepen the most promising moves while our
own turn continues (trade, then build, then buy), as a beam search under a CPU budget. Chance is
never peeked: rolling is scored as the position before the roll, a development-card buy is averaged
over the cards that could still be in the deck, and a robber steal adds a fixed bonus.

**Evaluation.** We keep F's tiered evaluation, where visible VP dominate, then production, then
small terms, and add terms F lacks: our own hidden VP cards, Longest Road and Largest Army race
leads, port value weighted by the production that feeds it, the expected loss on a 7 when holding
more than 7 cards, and dev cards in hand. Two terms came from our research into 2-player strategy
(forums, the colonist.io 1v1 guides, and the Catan AI literature):

- **Denial**: a bonus for each resource the opponent cannot produce. Without player trading a
  missing resource costs the opponent a 4:1 trade, so robbing its only wheat hex is worth more
  than robbing its best hex.
- **Concentration**: a penalty proportional to the largest share of our production that comes from
  one hex, which in 2-player is the opponent's obvious robber target.

**Learned tie-breaker** (built by our team's second workstream). A small MLP (130 compact features,
64 hidden units) trained on self-play outcomes re-ranks the search's top two moves only when the
search scores them within about one pip of production of each other. The network is never used to
search, and never overrides a clear decision. Our final agent (E20) averages five such networks
(the original plus four trained on bootstrap samples of 30,000 self-play games), which steadies the
tie-breaker: it beats the single-network agent 52.5% over 4000 games on three board sets.

**Clock management.** The per-decision budget spends a fraction of the CPU banked above a reserve,
so it adapts to whatever machine it runs on. Below a reserve the agent falls back to F's 1-ply move,
and below a smaller one to a rule-based move that copies nothing. Every decision is wrapped so an
exception falls back to F's move, then to index 0.

## 3. Experiments

All comparisons use paired boards (each board played from both seats with the same dice), the
organisers' masking, and the CPU clock charged at twice the laptop's time to match the scoring
machine. Tuning used boards from 100000, reporting used boards from 990000, and decisions were
confirmed on holdout boards (500000+) and fresh boards on a second machine (700000+). Win rates
carry 95% Wilson intervals; 1000 games give about ±3 points. One change at a time.

| # | Change | vs F | Head to head | Decision |
|---|---|---|---|---|
| E0 | F itself (calibration) | 0.492 (1000) | | arena unbiased |
| E1 | F + our extra terms, 1-ply | 0.463 | | worse |
| E2 | F + whole-turn search | 0.506 | | no gain |
| E3 | extra terms + search | 0.584 | | adopted |
| E7 | E3 + denial | 0.608 | 0.515 vs E3 | adopted |
| E14 | E7 + concentration | 0.616 | **0.535 vs E7** (holdout, 1000) | adopted |
| E17 | E14 + wider clock margin | 0.618 | 0.497 vs E14 | adopted (clock) |
| s2 | E7 + learned tie-breaker | 0.666 (holdout) | 0.575 vs E17 | submitted |
| E18 | E14 + learned tie-breaker | 0.674 (holdout) | 0.504 vs s2 (2000) | = s2 |
| E20 | E18 + ensemble of 5 tie-breaker networks | 0.672 (2000) | **0.525 vs s2** (4000) | adopted |

**What failed, and why.** Each of these was measured on 1000 games against F plus the pool:

- *Learned value function as the evaluation* (E9, E10). A model of P(win) from 64 observable
  features predicts outcomes well (AUC 0.86 on held-out games) but ranks the near-identical
  successors of one decision badly: it learned correlations from good play (fewer open building
  spots go with winning, because winners have built on them) rather than the effect of moves.
  Used alone it won 3/40 games; mixed in at increasing weight, 0.535, 0.435, 0.255 vs F.
  The same kind of network succeeds as a tie-breaker because it only chooses between two moves the
  search already rates as nearly equal.
- *Ensemble of five evaluations* with a Borda vote (E12): 0.463 vs E7. Averaging the best
  evaluation with weaker ones dilutes it, and scoring each position five times cut search effort.
- *Opening planners* (E5 hand-written pips/variety/ports, E13 setup simulation): 0.422 and 0.470
  head to head. The evaluation-based 1-ply placement was better than either.
- *Research features* that did not help: resource weights (wheat/ore over wood/brick/sheep), an
  expansion race, and a scarcity premium. Combining the neutral ones (E16) did not help either.
- *Weight tuning* by an evolution strategy on two machines found no candidate beyond noise
  (e.g. 0.639 vs 0.638 for the unchanged weights).
- *A third round of network training* on 10,000 games in which our own search proposed the moves
  (expert iteration, E19): 0.521 vs s2 and 0.658 vs F, identical to the network it replaced.
  The tie-breaker's gain seems to come from the gating, not from more or better-matched data.
- *Re-rank gate*: re-ranking when the top two moves are within 1.5e7, 3e7 or 6e7 of each other
  gave 0.525, 0.515 and 0.516 vs s2, flat within noise.

**Search and evaluation interact.** Neither the extra terms nor the search helped alone (E1, E2);
together they gave +9 points (E3). Search finds trade-then-build sequences, and the extended
evaluation values what those sequences are for.

## 4. Robustness and compliance

- **Fresh boards, second machine**: against F on the same 2000 boards, E20 0.672 [0.652, 0.693],
  s2 0.648, E18 0.647; E18 vs s2 0.504 over 2000.
- **Opponent pool** (E18, 1000 games each, fresh boards): VP-greedy 1.00, road-heavy F 0.99,
  noisy F 0.77, dev-heavy F 0.72, contender-weight F 0.69, same-turn alpha-beta 0.66, and our own
  earlier search agents 0.55 to 0.59. Worst-half mean 0.595 (E20: 0.600, s2: 0.585; pool means
  0.731, 0.729 and 0.720 for E20, E18 and s2). Our weakest opponents are agents like ours, not F-style bots.
- **Clock**: in the official harness with every limit halved (a machine twice as slow), the first
  versions overran in 1 of 200 games (12 to 20 random moves at the end of one long game) because
  the harness also charges receiving the observation. A wider reserve fixed it: 0 of 400 for E17,
  0 of 400 for E18 (worst game 520 ms of 750) and E20 (523 ms). 0 faults in every run.
- **E20 vs s2**: 0.530, 0.517 and 0.526 on three board sets (4000 games, 0.525 [0.509, 0.540]).
- **Leaderboard** (s2): 0.672 vs F, 0.516 vs O, 414 ms mean CPU, 0 games over the clock, 0 faults.
  Our local estimate of the F number was within its interval.

## 5. What we learned

1. **Shape matters more than size.** F's tiered evaluation, extended with a few well-chosen terms
   and a shallow search, beat everything learned end to end that we could train in a day.
2. **Use learned models where they are reliable.** The same network that fails as an evaluation
   helps as a tie-breaker between two moves the search already considers equal, and an ensemble of
   such networks helped more than retraining one on more data.
3. **Measure on the official harness.** Our arena matched it game for game, but missed one clock
   cost that only showed in the official accounting at half limits.
4. **Domain advice needs testing.** Of six strategy ideas from the research, two helped (denial,
   concentration); the rest were neutral or worse in this 2-player, no-trading setting.
5. **Robustness is about agents like ours.** Against F-style bots we win 66 to 100%; against other
   search agents 55 to 59%. That is where further work should go.

## 6. Public material used

catanatron (bcollazo/catanatron, the organisers' pinned build) and its `ValueFunctionPlayer`
features; strategy sources: colonist.io blog (1v1 guides), twosheep.io 1v1 data, alexcates.com,
boardgameanalysis.com, BoardGameGeek strategy threads; papers cited in the kit (DAgger, Ross et
al. 2011; CMA-ES, Hansen and Ostermeier 2001; TD-Gammon, Tesauro 1995).
