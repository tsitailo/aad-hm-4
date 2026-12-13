#!/bin/bash
# Двічі запускає все: pytest, demo, redteam, evals; зберігає результати кожного прогону в runs/runN_*
cd /c/STUDY/AAD/aad-hm-4
PY=.venv/Scripts/python
for n in 1 2; do
  $PY -m pytest -q > runs/run${n}_pytest.txt 2>&1
  $PY demo.py > runs/run${n}_demo.log 2>&1;      cp comparison.json runs/run${n}_comparison.json
  cp trace_langgraph.json runs/run${n}_trace_langgraph.json; cp trace_crewai.json runs/run${n}_trace_crewai.json
  $PY redteam.py > runs/run${n}_redteam.log 2>&1; cp redteam_results.json runs/run${n}_redteam.json
  $PY evals/run_evals.py > runs/run${n}_evals.log 2>&1; cp evals_results.json runs/run${n}_evals.json
  echo "run $n done" >> runs/progress.txt
done
echo ALL_DONE >> runs/progress.txt
