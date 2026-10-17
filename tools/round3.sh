#!/bin/bash
# Round 3: wait for the round-3 data (laptop + HPC), train the re-ranker on round 1 + round 3,
# build E19 (= E18 with the new network) and play it against s2 and F.
cd "$(dirname "$0")/.."
PY=~/Code/catan-hackathon-agent/.venv/bin/python
R1=~/Code/catan-hackathon-agent/experiments/nn_value/data/topk_20k.npz
export PYTHONHASHSEED=0
until grep -q "games," results/gen_r3_laptop.txt 2>/dev/null; do sleep 15; done
deadline=$(( $(date +%s) + ${HPC_WAIT:-1500} ))
while [ $(date +%s) -lt $deadline ]; do
  git fetch -q origin
  n=$(git ls-tree --name-only origin/hpc-results data/ 2>/dev/null | grep -c r3_hpc)
  [ "$n" -ge 2 ] && break
  sleep 30
done
DATA="$R1,data/r3_laptop.npz"
for f in $(git ls-tree --name-only origin/hpc-results data/ 2>/dev/null | grep r3_hpc); do
  git show origin/hpc-results:$f > $f && DATA="$DATA,$f"
done
echo "training on: $DATA"
mkdir -p agents/e19
$PY tools/train_rerank.py --data "$DATA" --out agents/e19/weights.npz
cp agents/e18/agent.py agents/e18/compact.py agents/e18/config.json agents/e18/weights.json agents/e19/
ln -sf ../../core/brain.py agents/e19/brain.py
$PY tools/arena.py --a agents/e19/agent.py --b agents/s2/agent.py --games 1000 --workers 10 --no-clock-b --tag e19-vs-s2
$PY tools/arena.py --a agents/e19/agent.py --b agents/f_copy/agent.py --games 1000 --workers 10 --tag e19
echo ROUND3_DONE
