#!/bin/sh
# Stage 2 Tier 1: InvMem's code (A1) vs our budget-aware arm (A2 fitw0) at an 8,192-token reader budget,
# category-stratified subsets with a fixed seed so both arms answer the same questions.
cd "$(dirname "$0")/../.." || exit 1
I=runs/arms/t1items/items
run() { .venv/bin/python scripts/tier1.py --dataset "$1" --items "$2" --arm "$3" --budgets 8192 --limit "$4" --seed 1 \
          --concurrency 2 --out "runs/tier1/stage2_$1_$3" >> runs/logs/tier1_stage2.log 2>&1; }
run locomo_refined "$I/A1_locomo_refined.jsonl" A1 200
run locomo_refined "$I/A2_fitw0@{budget}_locomo_refined.jsonl" A2fitw0 200
run beam_100k "$I/A1_beam_100k.jsonl" A1 100
run beam_100k "$I/A2_fitw0@{budget}_beam_100k.jsonl" A2fitw0 100
echo "batch done $(date -u +%FT%TZ)" >> runs/logs/tier1_stage2.log
