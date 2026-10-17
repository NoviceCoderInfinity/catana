# Results

Test boards from 990000, both seats per board, same dice. Win rate of A with Wilson 95% interval.
CPU is A's mean per game, charged at x2 (scoring-machine emulation) unless noted.

## E0: baselines (F = catanatron ValueFunctionPlayer, the anchor)

| A | B | Games | Win rate | Notes |
|---|---|---|---|---|
| F | F | 1000 | 0.492 [0.461-0.523] | arena unbiased; F CPU 64 ms/game (laptop, x1) |
| F | F, contender weights | 400 | 0.545 [0.496-0.593] | |
| F | F, 10% random moves | 400 | 0.632 [0.584-0.678] | |
| F | random | 400 | 1.000 | |
| F | same-turn alpha-beta d2, unclocked | 200 | 0.480 [0.412-0.549] | searching opponent ~ F strength |

Arena check: on the same 40 games, the arena and `catan_kit.evaluate` gave identical results (18/40).

## E1-E3: extensions vs search (one change at a time), CPU charged x2

| Agent | vs F (1000) | vs contender (400) | vs noisy F (400) | vs alpha-beta (400) | worst-half | CPU mean / worst |
|---|---|---|---|---|---|---|
| F (E0) | 0.492 | 0.545 | 0.632 | 0.480 | - | 64 ms x1 |
| E1: F value + extensions, 1-ply | 0.463 [0.432-0.494] | 0.502 | 0.573 | 0.500 | 0.500 | 256 / 1154 ms |
| E2: F value, whole-turn search | 0.506 [0.475-0.537] | 0.537 | 0.618 | 0.487 | 0.487 | 446 / 1287 ms |
| **E3: extensions + search** | **0.584 [0.553-0.614]** | **0.610** | **0.705** | **0.570** | **0.570** | 443 / 1466 ms |
| E3, clock charged x3 (stress) | 0.590 [0.541-0.637] (400) | | | | | 572 / 1425 ms, 0 over clock |

Finding: neither part helps alone; together +9 pts vs F and better against every pool opponent.
Search can find trade-then-build sequences, and the extended value scores what those sequences
are for (road/army races, ports, discard risk). Suspected flaw in E1/E3: own VP cards weighted at
F's VP scale (3e14), so a dev-card buy (20% VP card) outranks all production -> tested in E4.
The CPU budget adapts to the machine: x3 clock gives the same win rate and no games over the clock.

Submission 2 = E3 (`submissions/sub2_e3.zip`, core sha1 8c62ecd).

## E4: own VP cards at production scale (1e8) instead of VP scale (3e14)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | worst-half |
|---|---|---|---|---|---|---|
| E4 | 0.584 [0.553-0.614] | 0.610 | 0.685 | 0.568 | 0.495 | 0.531 (pool incl. E3) |

Not adopted: no difference from E3 (same boards and dice, so near-identical games; 0.495 head to
head). The hypothesis that the VP-card scale caused E1's loss is rejected: both versions buy a dev
card whenever nothing better is affordable. E1's loss remains unexplained; E3 stays the reference.

## E5: opening planner (pair planning with static pip/variety/port values)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | worst-half |
|---|---|---|---|---|---|---|
| E5 | 0.550 [0.519-0.581] | 0.550 | 0.645 | 0.520 | **0.422 [0.375-0.471]** | 0.471 |

Rejected: worse than E3 everywhere, and loses 42% head to head. The static node value (pips x
resource bias + variety + ports) ignores what F's evaluation sees at placement time (reachable
production for expansion, buildable nodes, enemy production). Lesson: the opening matters a lot
(an 8-point swing head to head), but a hand-written planner is worse than the evaluation-based
1-ply choice. A better opening should reuse the full evaluation (e.g. pair search scored by it).

## E6, E7: features from the strategy research (one at a time, on top of E3)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | worst-half |
|---|---|---|---|---|---|---|
| E3 (reference) | 0.584 | 0.610 | 0.705 | 0.570 | - | - |
| E6: resource-weighted production (wheat 1.25, ore 1.2, wood/brick 0.9, sheep 0.75) | 0.573 | 0.590 | 0.688 | 0.585 | 0.485 | 0.535 |
| **E7: +1.1e7 per resource the opponent cannot produce** | **0.608 [0.577-0.638]** | **0.620** | **0.720** | **0.585** | **0.515** | **0.550** |

E6 rejected (no change; sources disagreed on the ranking anyway: wheat/ore first vs brick first).
E7 adopted provisionally: better than E3 in 5 of 5 matchups (each within its interval; a sign test
over 5 matchups gives p ~ 0.03). Denial captures the 2-player advice to rob the opponent's only
source of a resource and to block its expansion into a missing resource.

## Learned value function (stage 2)

Data: 5000 games on tuning boards (E3 vs F, E3 vs contender, E3 vs E3, F vs F, E3 vs noisy F),
532,834 positions, 64 observable features (core/features.py), label = mover won.
Validation on 500 held-out games: logistic regression logloss 0.471 / acc 0.756 / AUC 0.847;
MLP (64 hidden) logloss 0.468 / acc 0.765 / AUC 0.857 (exported as core/value_v1.npz).
Largest standardised linear weights: Longest Road lead +0.61, opponent's dev cards in hand -0.50
(the hidden-VP threat), VP difference +0.47, my cities +0.46, opponent cities -0.39, army lead +0.30.

| Agent | vs F | Notes |
|---|---|---|
| E9: whole-turn search scored by the learned value alone | 0.075 (3/40) | rejected at smoke test |

E9 failure: the model predicts outcomes well (AUC 0.86) but ranks moves badly. It learned
correlations in positions from decent play, not the effect of actions (e.g. "buildable nodes" has
a negative weight, so it avoids the roads that create them), and the search visits positions
unlike its data. Next: keep F's tiered evaluation and add the learned logit as a low tier (E10).

## E8: expansion race (+1e7 x (my - opponent) production reachable with 0-1 roads)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | worst-half |
|---|---|---|---|---|---|---|
| E8 | 0.590 [0.559-0.620] | 0.610 | 0.690 | 0.593 | 0.510 | 0.551 |

Neutral (3 of 5 matchups above E3, all within intervals): not adopted alone; combined with E7 in E11.

## E10: learned value as a low-tier term on top of E7 (400 games vs F, screen)

| hybrid scale (x logit) | vs F |
|---|---|
| 3e6 | 0.535 [0.486-0.583] |
| 1e7 | 0.435 [0.387-0.484] |
| 3e7 | 0.255 [0.215-0.300] |

Rejected: monotonically worse as the learned term gains weight (E7 alone: 0.608). The learned value
predicts outcomes across games but ranks the near-identical successors of one decision badly.

## E11: E7 + E8 (denial + expansion race)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | vs E7 | worst-half |
|---|---|---|---|---|---|---|---|
| E11 | 0.608 [0.577-0.638] | 0.623 | 0.705 | 0.573 | 0.520 | 0.512 | 0.516 |

Equal to E7 within noise: the expansion race adds nothing on top of denial. Not adopted (simpler E7 kept).

## E12: committee search (one search, 5 evaluations, Borda vote over moves)

Members: E7, plain F, E6 resource bias, E8 expansion race, contender weights.

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | vs E7 | worst-half | over clock |
|---|---|---|---|---|---|---|---|---|
| E12 | 0.564 [0.533-0.594] | 0.593 | 0.657 | 0.570 | 0.455 | 0.463 | 0.459 | 6 games |

Rejected. Scoring each position 5 times cut search effort (~23% fewer positions) and the vote
dilutes the best member (E7) with weaker ones; it also broke the clock in 6 of 3000 games (a
5x-costlier level-1 sweep can overrun the reserve). Ensembling evaluations that are each weaker
than the best does not help here.

## E7 final checks: holdout boards (from 500000) and clock stress

| Agent | Boards | Games | vs F | CPU mean / worst | Over clock |
|---|---|---|---|---|---|
| E7 | holdout | 1000 | **0.589 [0.558-0.619]** | 459 / 1435 ms (x2) | 0 |
| E3 | holdout | 1000 | 0.556 [0.525-0.587] | 454 / 1452 ms (x2) | 0 |
| E7 | test, clock x3 | 400 | 0.637 [0.589-0.683] | 604 / 1498 ms (x3) | 0 |

E7's lead over E3 holds on unseen boards (+3.3 pts holdout, +2.4 test). E7 confirmed as the
reference. The budget spends close to the 1.5 s ceiling in long games by design (worst 1498 ms at
x3); a wider reserve is planned before the final submission.

## E13: opening search (setup played out greedily with the full evaluation for both sides)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | vs E7 | worst-half |
|---|---|---|---|---|---|---|---|
| E13 | 0.606 [0.575-0.636] | 0.613 | 0.688 | 0.552 | 0.475 | 0.470 | 0.472 |

Rejected: equal vs F but loses head to head to E3 and E7, and spends ~20% more CPU per game
(less left for later turns). Second failed opening idea (after E5): E7's 1-ply placement stays.

## E14, E15: hex concentration penalty, scarcity premium (on top of E7)

| Agent | vs F (1000) | vs contender | vs noisy F | vs alpha-beta | vs E3 | vs E7 | worst-half |
|---|---|---|---|---|---|---|---|
| E14: -5e7 x largest single-hex production | 0.616 [0.585-0.646] | 0.610 | 0.743 | 0.585 | 0.510 | 0.500 | 0.505 |
| E15: +1e8 x scarcity-weighted production | 0.598 [0.567-0.628] | 0.588 | 0.735 | 0.565 | 0.485 | 0.468 | 0.476 |

E14 neutral/slightly positive (ties E7): kept as a candidate for combination. E15 rejected.

## Harness fixes after the kit analysis (results/ notes)

- arena: each agent loads its own copy of brain/features/opening (no silent module sharing).
- core: the world-sampling RNG is reseeded from the per-game `random` at each new game, so a game
  replays the same alone or mid-run (the harness reseeds `random` per game, not private RNGs).
- pool: added style-diverse opponents vp_greedy (catanatron VictoryPointPlayer), f_road (F weighted
  to roads/expansion), f_dev (F weighted to dev cards/army). F beats them 100% / 95% / 72.5% (40 games).

## E16: E7 + E14 + E6 + E8 combined (the neutral features together)

| Agent | vs F (1000) | contender | noisy F | alpha-beta | VP-greedy | F-road | F-dev | vs E3 | vs E7 | vs E14 |
|---|---|---|---|---|---|---|---|---|---|---|
| E16 | 0.587 | 0.613 | 0.720 | 0.595 | 1.000 | 0.995 | 0.685 | 0.507 | 0.517 | 0.525 |
| E7 (baseline on new bots) | 0.608 | 0.620 | 0.720 | 0.585 | 0.998 | 0.998 | 0.630 | 0.515 | - | - |
| E14 (baseline on new bots) | 0.616 | 0.610 | 0.743 | 0.585 | 0.998 | 0.995 | 0.647 | 0.510 | 0.500 | - |

Neutral: slightly ahead head to head (51.7% vs E7, 52.5% vs E14) and best vs F-dev, but lower vs F;
nothing beyond its interval. Not adopted. New style-diverse bots: VP-greedy and F-road are no
threat (99-100%); F-dev (dev cards/army) is the hardest, 63-69%, the weakest matchup in the pool.

## E14 holdout checks (boards from 500000, never used for decisions)

| Agent | vs | Games | Win rate [95%] |
|---|---|---|---|
| E14 | F | 1000 | 0.598 [0.567-0.628] (E7 on the same boards: 0.589) |
| **E14** | **E7** | **1000** | **0.535 [0.504-0.566]** |

E14 adopted as the new best: the first head-to-head result whose interval clears 50%. Pooled with
the test-board head to head (0.500 over 400): 735/1400 = 0.525. The concentration penalty (robber
risk of depending on one hex, from the strategy research) is the second research item that helped.

## Clock compliance in the official harness, and E17

Official `catan_kit` harness (`evaluate.run`) with every CPU limit halved (base 150 ms, +6.25 ms
per decision, max 750 ms) = a core twice as slow as this laptop. The official clock also charges
unpickling the observation, which our arena does not.

| Agent | Games | vs F | Games over budget | Worst game CPU | Errors |
|---|---|---|---|---|---|
| E14 (reserve 60 ms, panic 25 ms) | 200 | 0.630 | **1** (20 random moves at the end of one long game) | 750.7 ms | 0 / 9635 |
| E7 (reserve 60 ms, panic 25 ms) | 200 | 0.655 | **1** (12 random moves at the end of one long game) | 750.5 ms | 0 / 9937 |
| **E17 (reserve 150 ms, panic 100 ms)** | **400** | **0.633** | **0** | 737.1 ms | 0 / 19210 |

E17 arena check: vs F 0.618 [0.587-0.648] (1000), vs E14 0.497 (400): same strength.
E17 = submission candidate (`submissions/sub5_e17.zip`). Note for the report: the agent's search is
CPU-time budgeted, so individual games are not bit-for-bit reproducible across machines or load;
boards, dice and sampled hidden cards are.

## External check: the team's other session's "s2" hybrid (E7 search + network re-ranks close calls)

Agent: ~/Code/catan-hackathon-agent/submissions/s2_e7_nn (built by the team's other session from our
E7 core). Measured in our arena, clock x2:

| Match | Games | s2 win rate [95%] |
|---|---|---|
| s2 vs E17 (our best), test boards | 400 | **0.575 [0.526-0.623]** |
| s2 vs F, holdout boards (500000+) | 1000 | **0.666 [0.636-0.695]** (E14 on the same boards: 0.598) |

Its own official-harness numbers: 0.695 vs F over 1000 (E7 0.615 on the same boards), 0 over budget
at normal and half clock, 0.558 vs E7 head to head. s2 is the strongest agent the team has.

## E18: s2's network re-ranker on our core with E14's weights

| Match | Games | E18 win rate [95%] |
|---|---|---|
| E18 vs s2 | 1000 | 0.515 [0.484-0.546] |
| E18 vs F, test boards | 1000 | 0.658 [0.628-0.687] |
| E18 vs F, holdout boards | 1000 | 0.674 [0.644-0.702] (s2: 0.666 on the same boards) |

E18 = s2 within noise (0 over clock, 0 errors, worst game 1057 ms at x2). The concentration
feature adds little once the re-ranker decides close calls.

## Re-rank gate (how close E18's top two moves must be before the network chooses)

| Gate (F units) | vs s2 | Games |
|---|---|---|
| 1.5e7 | 0.525 [0.490-0.559] | 800 |
| 3e7 (s2 / E18 default) | 0.515 [0.484-0.546] | 1000 |
| 6e7 | 0.516 [0.482-0.551] | 800 |

Flat within noise: the s2/E18 family plateaus at ~66-67% vs F. Further gains need a better network
(e.g. retrained on positions E18 itself reaches), not a different gate.

## E18 compliance (official harness, half limits) and HPC confirmation

| Check | Games | Result |
|---|---|---|
| E18, official harness, CPU limits halved | 400 | 0.663 vs F; **0 over budget**; worst game 519.5 ms of 750; 0 errors / 19864 decisions |
| HPC run 1: E18 vs s2, fresh boards 700000+, clock x1 (HPC F speed = scoring machine) | 2000 | **0.504 [0.483-0.526]**; 0 over clock |

HPC environment verified from results/hpc_env.txt on the hpc-results branch: catanatron at the
pinned commit d3f4ad05, catana 8b47ae3, commands as specified. E18 and s2 are confirmed equal.

## HPC confirmation runs (fresh boards 700000+, 2000 games each, clock x1 at scoring-machine speed)

| Match | Win rate [95%] | Over clock | Errors |
|---|---|---|---|
| E18 vs s2 | 0.504 [0.483-0.526] | 0 | 0 |
| E18 vs F | 0.647 [0.626-0.668] | 0 | 0 |
| s2 vs F | 0.648 [0.627-0.669] | 0 | 0 |

Verified from hpc_env.txt (hpc-results branch, commit 9431271): engine at d3f4ad05, catana 8b47ae3,
exact commands and wall times recorded. On boards nobody tuned on, E18 and s2 are identical (~65% vs
F), consistent with the laptop (E18 0.658 test / 0.674 holdout; s2 0.666 holdout).

## HPC robustness sweep: E18 vs the whole pool (fresh boards 710000+, 1000 games each, clock x1)

| Opponent | E18 win rate |
|---|---|
| VP-greedy | 1.000 |
| F-road | 0.994 |
| noisy F | 0.774 |
| F-dev | 0.723 |
| F-contender | 0.694 |
| alpha-beta | 0.663 |
| E3 | 0.592 |
| E7 | 0.574 |
| E14 | 0.549 |

Pool mean 0.729, worst-half mean 0.595 (the robustness measure); 0 over clock, 0 errors.
The weakest matchups are our own earlier search agents, not F-style bots. (s2 block skipped for time.)

## E19: round-3 re-ranker (trained on E18's own self-play), stopped

Data: 10,000 games where E18's search proposed moves (5% random, 50% own pick, else random top 3),
428k positions, plus round 1 (20k F-proposed games). Network: val logloss 0.475, acc 0.756.

| Match | Games | E19 |
|---|---|---|
| E19 vs s2 | 1000 | 0.521 [0.490-0.552] |
| E19 vs F | 1000 | 0.658 [0.628-0.687] (E18: 0.658 on the same boards) |

No measurable gain: round 3 stopped (HPC generation cancelled).

## E18_b2: more search compute (budget cap 150 ms, frac 0.5, reserve 0.2 s instead of 80 ms, 0.35, 0.25 s)

| Match | Games | E18_b2 |
|---|---|---|
| vs s2 | 1000 | 0.510 [0.479-0.541] |
| vs F | 1000 | 0.678 [0.648-0.706] (E18 0.658 on the same boards) |

Not adopted: within noise of E18 and s2, ~20% more CPU. More search time does not buy measurable
strength (as with E3 at a x3 clock this morning).

## E20: ensemble of 5 re-ranker networks (s2's network + 4 bootstrap members on round 1 + round 3 data)

| Match | Boards | Games | E20 win rate [95%] |
|---|---|---|---|
| vs s2 | test 990000+ (laptop, x2) | 1000 | 0.530 [0.499-0.561] |
| vs s2 | holdout 500000+ (laptop, x2) | 1000 | 0.517 [0.486-0.548] |
| vs s2 | fresh 720000+ (HPC, x1) | 2000 | 0.526 [0.504-0.548] |
| **vs s2, combined** | | **4000** | **0.525 [0.509-0.540]** |
| vs F | test (laptop, x2) | 1000 | 0.659 [0.629-0.688] |
| vs F | official harness, half limits | 400 | 0.673; 0 over budget; worst 523 ms of 750; 0 errors / 20314 |

E20 adopted: the first agent to beat s2 beyond noise (ahead on all three board sets). Averaging
several networks steadies the tie-breaker; a single retrained network (E19) did not help.
Packaged as submissions/sub7_e20.zip (171 KB).

## HPC robustness sweep: s2 vs the whole pool (fresh boards 710000+, 1000 games each, clock x1)

| Opponent | s2 | E18 |
|---|---|---|
| VP-greedy | 1.000 | 1.000 |
| F-road | 0.994 | 0.994 |
| noisy F | 0.752 | 0.774 |
| F-dev | 0.719 | 0.723 |
| F-contender | 0.678 | 0.694 |
| alpha-beta | 0.649 | 0.663 |
| E3 | 0.583 | 0.592 |
| E7 | 0.566 | 0.574 |
| E14 | 0.540 | 0.549 |
| **pool mean / worst-half** | **0.720 / 0.585** | **0.729 / 0.595** |

E18 marginally above s2 on every opponent (all within noise), consistent with ~50% head to head.

## HPC robustness sweep: E20 (fresh boards 710000+, 1000 games each, clock x1)

contender 0.683, noisy F 0.769, alpha-beta 0.652, VP-greedy 0.999, F-road 0.994, F-dev 0.732,
E3 0.594, E7 0.588, E14 0.564; 0 over clock, 0 errors.

| Agent | Pool mean | Worst-half mean |
|---|---|---|
| **E20** | **0.731** | **0.600** |
| E18 | 0.729 | 0.595 |
| s2 | 0.720 | 0.585 |

## E20 vs F on the HPC's fresh boards (700000+, 2000 games, clock x1)

| Agent | vs F, same 2000 boards |
|---|---|
| **E20** | **0.672 [0.652-0.693]** |
| s2 | 0.648 [0.627-0.669] |
| E18 | 0.647 [0.626-0.668] |

0 over clock, 0 errors. E20 is the best of the three against F, head to head (0.525 vs s2 over 4000)
and on the pool (0.731 / 0.600).
