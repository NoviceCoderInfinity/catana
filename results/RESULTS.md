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
