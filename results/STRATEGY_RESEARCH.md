# Strategy research (web + forums), merged

Five research passes on 17 Oct 2026: opening placement, mid/end game, 2-player specifics, Catan AI
literature, and a browser pass over BoardGameGeek, Medium, colonist.io and YouTube descriptions.
Reddit could not be read (blocked for crawlers and by the browser extension); Reddit appears only
via search snippets and mirrors. N = rough number of independent sources agreeing.
**[RULE]** = depends on rules we do not have (colonist/twosheep 1v1: 15 VP, 9-card limit, friendly
robber, balanced dice; or trading between players).

Our rules: 2 players, 10 VP, no player trading, 7-card discard, standard robber and dev deck,
snake setup P1, P2, P2, P1.

## Opening placement
1. Pips first: 6/8 = 5, 5/9 = 4, 4/10 = 3, 3/11 = 2, 2/12 = 1. Good single spot >= 11 pips; good pair ~20-22. (N~10, consensus)
   - 1v1 data (twosheep, 15 VP): win rate 43% at 19 starting pips, 51% at 21, 61% at 24, but 45% at 25 (over-concentrated). [RULE: 15 VP]
2. Resource value: wheat ~ ore > wood ~ brick > sheep (N~9). Simulation weights 1.35 / 1.33 / 0.78 / 0.78 / 0.76.
   Disputed: 1v1 data says missing brick loses most (36% win) vs missing wheat (49%).
   **Our test E6 (resource-weighted production): no effect.**
3. Cover all 5 resources, or own a port for the missing one; no wheat or no ore is near-fatal without trading (N~8).
4. Number diversity: mostly favoured, especially in 2-player (doubling a number is worth <= ~1 pip; concentration is a 3+-player gamble) (N~6, some dissent).
5. Avoid both settlements depending on one hex: in 2-player it is the opponent's obvious robber target (N~3).
6. Scarcity premium: take the rarest resource on this board; the opponent cannot trade for it (N~7).
7. 2:1 port only with strong matching production (two hexes, ~5+6 pips); 3:1 port valued more without trading (N~7).
8. First settlement maximises pips and denial; second fills gaps and sets the starting hand (wood+brick => turn-1 road; ore+wheat+sheep => early dev card) (N~6).
9. P2 places twice in a row: plan the pair jointly; P1 should ask "what if P2 plays defensively against my pick?" (N~3).
10. Starting road toward a realistic next spot or port; not at a spot the opponent takes next; in 1v1 P1's last road can cut P2 off (N~6).
11. Leave room for ~5 sites in total (N~3).
    **Our test E5 (hand-written pair planner): worse than evaluation-based placement (42% head to head).**

## Early game
1. Settlements before cities; after the 3rd settlement, cities snowball (data from ~300 games; N~5, some dissent for ore/wheat starts).
2. Win expansion races: a 4:1 trade to claim a contested spot is worth it (N~4).
3. Build a road only when road + settlement can follow quickly; a lone road reveals the target (N~4).
4. Get a port early (3:1 makes any 8-card hand useful) (N~7).
5. Track the opponent's hand exactly (fully determined in 2-player) (N~5).
   **Our test E8 (expansion race: my minus opponent's reachable production) - running.**

## Mid game
1. Robber: block what the opponent needs (its only wheat, then ore, then whatever completes its next build), not simply its best hex; never a hex we produce from (N~8).
   **Our test E7 (bonus per resource the opponent cannot produce): +2.4 pts vs F, better in 5/5 matchups - adopted provisionally.**
2. Steal from the stronger player; count unrevealed dev cards as possible points (N~5).
3. Knights: hold 1-2 for defence; play before rolling if blocked unless holding 7 cards; in 1v1 hold longer, don't waste them offensively (N~5).
4. Keep pace on dev cards (the top 1v1 tip; robber control swings 10-30 pips). <3 dev cards per game correlates with losing; 4 vs 8 about equal (N~5).
5. Hand size: end turns at <= 7 cards; P(7) over the two rolls before our next turn ~ 31% (N~6). Disputed: whether to 4:1 just to avoid discarding.
6. Monopoly: strongest late; with exact hand tracking name the opponent's biggest pile (N~5).
7. Road Building is the best card in 1v1 (open board); Year of Plenty the weakest (N~5).
8. Port + flood plans (2:1 port with heavy matching production) work but are board dependent (N~5).

## Longest Road and Largest Army
1. A 2-VP title that changes hands is a 4-VP swing in 2-player; contest harder than in 4-player (N~4).
2. Usually need one of LR/LA; if the opponent leads army, go road/cities and vice versa (N~6).
3. Take LR late; an early holder rarely wins; Road Building to join segments is a strong finisher (N~4).
4. LA is rarely contested once taken (holders keep it ~90%) (N~3). 1v1 data: both titles 97% win, neither 12% (correlation). [RULE: 15 VP]

## End game
1. Opponent's hidden VP: expected VP cards = their unplayed dev cards x (unseen VP cards / unseen cards) (N~3).
2. Search for a one-turn win every turn (VP cards can be revealed together; one dev card per turn otherwise) (N~3).
3. Deny when the opponent is one turn from winning: robber on its missing resource, cut its road, retake LR/LA (N~3).
4. At 9 VP save for a settlement or city rather than gambling on a VP card (N~1).

## 2-player specifics
- Zero sum: a block that costs us a little but the opponent more is correct (N~5).
- No catch-up mechanism: the leader runs away; defence is our job (N~4).
- Much colonist "1v1 meta" (stack dev cards early, 9-card hands, 15 VP via LR/LA/VP cards) does not transfer. [RULE]

## AI literature (what bots found)
- Evaluation quality beats search depth; rescaling F's lexicographic tiers broke one bot (21% -> 6%).
- catanatron's execute_spectrum has chance-node bugs (re-rolls, peeks at the real dev draw); we do not use it.
- Random-rollout MCTS is weak in Catan; determinized MCTS with a learned policy is strong.
- Strongest published 2-player bot: imitation of F + self-play PPO, ~90% vs F (15 VP). Expect O to be strong.
- JSettlers opening: minimise "building speed" (expected rolls to afford each build) over settlement pairs.

Sources: see the individual reports (colonist.io blog, twosheep.io blog, alexcates.com,
boardgameanalysis.com, BGG threads 1398478, 3306, 261721, 2973751, 30062, 1434429, 2809502,
3112801 and others, Medium (Noah Miller), catanatron GitHub issues 350/381 and PRs 385/387,
mcrco/catanrl, TSVRN9, HexMachina arXiv 2506.04651, Gendre & Kaneko arXiv 2008.07079,
JSettlers2 OpeningBuildStrategy.java).
