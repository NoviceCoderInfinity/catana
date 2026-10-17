"""Build the experiment table from results/runs.jsonl.

    python tools/report.py

Writes results/EXPERIMENTS.md (for GitHub) and results/experiments.json (for the dashboard).
One row per experiment; one column per opponent; each cell = win rate of the experiment's agent
with its Wilson 95% interval and game count. Smoke tests (< 200 games) are left out.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# experiment -> (what changed, decision); order is the order of the table
EXPERIMENTS = [
    ("F", "F itself (catanatron ValueFunctionPlayer), the anchor", "baseline"),
    ("e1", "F + our extensions, 1-ply (no search)", "rejected: worse"),
    ("e2", "F + whole-turn search", "rejected: no gain"),
    ("e3", "extensions + whole-turn search", "adopted: submission 2"),
    ("e4", "E3 with own VP cards at production scale", "rejected: no difference"),
    ("e5", "E3 + hand-written opening planner", "rejected: worse"),
    ("e6", "E3 + resource weights (wheat/ore up, sheep down)", "rejected: no gain"),
    ("e7", "E3 + opponent denial (bonus per resource it cannot produce)", "adopted: superseded by E14"),
    ("e8", "E3 + expansion race", "neutral"),
    ("e10_3e6", "E7 + learned value as tie-breaker (x3e6)", "rejected: worse"),
    ("e10_1e7", "E7 + learned value as tie-breaker (x1e7)", "rejected: worse"),
    ("e10_3e7", "E7 + learned value as tie-breaker (x3e7)", "rejected: worse"),
    ("e11", "E7 + E8", "neutral: = E7"),
    ("e12", "committee of 5 evaluations, Borda vote", "rejected: worse, over clock"),
    ("e13", "E7 + opening search with the full evaluation", "rejected: worse"),
    ("e14", "E7 + hex concentration penalty", "adopted: superseded by E17 (same play, safer clock)"),
    ("e15", "E7 + scarcity premium", "rejected: worse"),
    ("e16", "E7 + E14 + E6 + E8 combined", "neutral: not adopted"),
    ("e17", "E14 with a wider clock margin (150 ms reserve, rule moves below 100 ms)", "adopted: clock fix"),
    ("s2", "team's other session: E7 + network re-ranks close calls (submitted)", "submitted: 0.672 F / 0.516 O"),
    ("e18", "s2's re-ranker on E14 (our core)", "= s2"),
    ("e18_g1.5e7", "E18 with re-rank gate 1.5e7", "= s2"),
    ("e18_g6e7", "E18 with re-rank gate 6e7", "= s2"),
    ("e19", "E18 with a network retrained on E18's own games", "stopped: no gain"),
    ("e18_b2", "E18 with a larger search budget (150 ms cap)", "not adopted: = E18"),
    ("e20", "E18 with an ensemble of 5 re-ranker networks", "adopted: best, beats s2 (0.525 over 4000)"),
]
OPPONENTS = [("F", "F"), ("contender", "contender"), ("noisyF", "noisy F"), ("AB", "alpha-beta"),
             ("VPgreedy", "VP-greedy"), ("F-road", "F-road"), ("F-dev", "F-dev"), ("random", "random"),
             ("e3", "E3"), ("e7", "E7"), ("e14", "E14"), ("s2", "s2")]
SHORT_NAME = {o: n for o, n in [("F", "F"), ("contender", "contender"), ("noisyF", "noisy F"), ("AB", "alpha-beta"),
              ("VPgreedy", "VP-greedy"), ("F-road", "F-road"), ("F-dev", "F-dev"), ("random", "random"),
              ("e3", "E3"), ("e7", "E7"), ("e14", "E14")]}
SHORT = {"f_copy": "F", "f_contender": "contender", "f_noisy": "noisyF", "alphabeta": "AB",
         "random_agent": "random", "vp_greedy": "VPgreedy", "f_road": "F-road", "f_dev": "F-dev"}


def short(p):
    if "s2_e7_nn" in p or p.rstrip("/").endswith("agents/s2/agent.py"):
        return "s2"
    if "submissions/" in p:  # a packaged zip's folder name, e.g. sub3_e7 -> zip E7
        return "zip " + os.path.basename(os.path.dirname(p)).split("_", 1)[-1]
    p = os.path.basename(os.path.dirname(p)) if p.endswith("agent.py") and "/agents/" in "/" + p else p
    p = os.path.splitext(os.path.basename(p))[0] if p.endswith(".py") else p
    return SHORT.get(p, p)


def board_name(seed0):
    if seed0 == 500000:
        return "holdout boards"
    if 700000 <= seed0 < 900000:
        return f"HPC fresh boards {seed0}+"
    return "test boards"


def main():
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "results", "runs.jsonl"))]
    hpc = os.path.join(ROOT, "results", "hpc_runs.jsonl")  # pulled from the hpc-results branch
    if os.path.exists(hpc):
        rows += [dict(json.loads(line), hpc=True) for line in open(hpc)]
    main_cells, checks = {}, []
    for r in rows:
        if r.get("tag") == "smoke" or r["games"] < 200:
            continue
        a, b = short(r["a"]), short(r["b"])
        cell = dict(win=r["win_rate"], lo=r["lo"], hi=r["hi"], n=r["games"], over=r["a_over_budget"],
                    cpu=round(r["a_mean_cpu_ms"]), scale=r.get("cpu_scale", 1.0), seed0=r["seed0"], tag=r["tag"])
        is_check = (r.get("hpc") or r["seed0"] != 990000 or r.get("cpu_scale", 1.0) not in (1.0, 2.0)
                    or "submissions/" in r["a"] or r["tag"].startswith(("packaged", "newpool")))
        if a == "F" and r["tag"] == "E0":
            a = "F"
        if is_check:
            checks.append(dict(agent=a, opp=b, **cell))
        else:
            main_cells[(a, b)] = cell  # later runs of the same pairing replace earlier ones
    table = []
    for key, what, decision in EXPERIMENTS:
        cells = {o: main_cells.get((key, o)) for o, _ in OPPONENTS}
        if any(cells.values()):
            table.append(dict(key=key, what=what, decision=decision, cells=cells))
    total = sum(r["games"] for r in rows if r.get("tag") != "smoke")
    with open(os.path.join(ROOT, "results", "experiments.json"), "w") as f:
        json.dump(dict(opponents=OPPONENTS, table=table, checks=checks, total_games=total), f, indent=1)

    # flat rows for the dashboard: one row per (experiment, opponent), one per check
    flat = []
    for i, t in enumerate(table):
        for o, oname in OPPONENTS:
            c = t["cells"][o]
            if c:
                flat.append(dict(order=i, exp=t["key"].upper(), what=t["what"], decision=t["decision"],
                                 opponent=oname, win=round(c["win"], 4), lo=round(c["lo"], 4), hi=round(c["hi"], 4),
                                 games=c["n"], cpu_ms=c["cpu"], over_clock=c["over"]))
    with open(os.path.join(ROOT, "results", "dash_runs.json"), "w") as f:
        json.dump(flat, f)
    chk = [dict(check=f"{c['agent'].upper()} vs {SHORT_NAME.get(c['opp'], c['opp'])}, "
                      f"{board_name(c['seed0'])}, clock x{c['scale']:g}"
                      + (", packaged zip" if c["tag"].startswith("packaged") else ""),
                agent=c["agent"].upper(), opponent=SHORT_NAME.get(c["opp"], c["opp"]),
                boards=board_name(c["seed0"]), clock=f"x{c['scale']:g}",
                win=round(c["win"], 4), lo=round(c["lo"], 4), hi=round(c["hi"], 4), games=c["n"],
                over_clock=c["over"]) for c in checks]
    with open(os.path.join(ROOT, "results", "dash_checks.json"), "w") as f:
        json.dump(chk, f)

    def fmt(c):
        return "" if c is None else f"{c['win']*100:.1f}% ({c['n']})"
    lines = ["# Experiment table", "",
             f"Generated by `tools/report.py` from `results/runs.jsonl` ({total:,} games logged).",
             "Cell = win rate of the row's agent vs the column's opponent (games). Test boards from 990000,",
             "clock charged x2 (scoring-machine emulation) except E0 (x1). Wilson 95% intervals in experiments.json.", "",
             "| Exp | What changed | " + " | ".join(n for _, n in OPPONENTS) + " | Decision |",
             "|---|---|" + "---|" * len(OPPONENTS) + "---|"]
    for t in table:
        lines.append(f"| {t['key'].upper()} | {t['what']} | "
                     + " | ".join(fmt(t["cells"][o]) for o, _ in OPPONENTS) + f" | {t['decision']} |")
    lines += ["", "## Checks (holdout boards, clock stress, packaged zips, new style-diverse opponents)", "",
              "| Agent | vs | Games | Boards | Clock | Win rate [95%] | Over clock |", "|---|---|---|---|---|---|---|"]
    for c in checks:
        boards = "holdout" if c["seed0"] == 500000 else "test"
        lines.append(f"| {c['agent']} | {c['opp']} | {c['n']} | {boards} | x{c['scale']:g} | "
                     f"{c['win']*100:.1f}% [{c['lo']*100:.1f}-{c['hi']*100:.1f}] | {c['over']} |")
    lines += ["", "E9 (search scored by the learned value alone) was stopped at a 40-game smoke test: 3/40 vs F."]
    with open(os.path.join(ROOT, "results", "EXPERIMENTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(table)} experiments, {len(checks)} checks, {total} games -> results/EXPERIMENTS.md, experiments.json")


if __name__ == "__main__":
    main()
