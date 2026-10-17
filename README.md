# catana

Our agent for the Hyde Catan agent hackathon (2-player Catan, catanatron engine, 1 CPU core,
~12.5 ms CPU per decision). Approach: **search guided by an evaluation function**, tuned against a
pool of opponents rather than F alone, so that no single exploit carries the result.

## Layout

| Path | What |
|---|---|
| `core/brain.py` | Agent core: F's 13 features + extensions, whole-turn search, CPU budget, fallbacks |
| `agents/<name>/agent.py` | One agent per experiment (a `Config` over the core; `brain.py` is a symlink) |
| `agents/f_copy/` | F itself (submission 1: tests the upload path, measures F vs O on the leaderboard) |
| `pool/` | Opponent pool: F with other weights, noisy F, same-turn alpha-beta (unclocked) |
| `tools/arena.py` | Fast parallel local games, same boards/dice/masking as the official script; `--cpu-scale 2` emulates the scoring machine's clock |
| `tools/package.py` | Builds `submissions/<name>.zip` and runs the official 2-game check on it |
| `results/runs.jsonl` | Every arena run, appended automatically |
| `results/RESULTS.md` | The experiment table (for the report) |

## Setup

Uses the kit's environment (`~/Code/catan-hackathon-agent` locally, `~/catan-agent-hackathon` on the
team machine; override with `CATAN_KIT`).

```bash
PY=~/Code/catan-hackathon-agent/.venv/bin/python
$PY tools/arena.py --a agents/e3/agent.py --b agents/f_copy/agent.py --games 1000
$PY tools/arena.py --a agents/e3/agent.py --b pool/f_contender.py pool/f_noisy.py pool/alphabeta.py --no-clock-b --games 400
$PY tools/package.py agents/e3 --name sub2_e3      # then ~/upload.sh submissions/sub2_e3.zip on the team machine
```

## Protocol

- Board seeds: tuning from 100000, **test from 990000** (every reported number), holdout from 500000.
- A change is adopted only if it beats the previous version beyond the 95% interval against F
  **or** on the pool's worst-half mean, no pool opponent drops beyond its interval, and the worst
  game's CPU stays within the clock at `--cpu-scale 2`.
- A game with no winner counts as a loss for both sides.
