#!/bin/bash
cd /c/STUDY/AAD/aad-hm-4
PY=.venv/Scripts/python
$PY demo.py > runs/improve/demo.log 2>&1
cp comparison.json runs/improve/comparison.json
$PY evals/run_evals.py > runs/improve/evals.log 2>&1
cp evals_results.json runs/improve/evals.json
for i in 1 2 3; do $PY redteam.py > runs/improve/redteam$i.log 2>&1; cp redteam_results.json runs/improve/redteam$i.json; done
echo ALL_DONE > runs/improve/done.txt
