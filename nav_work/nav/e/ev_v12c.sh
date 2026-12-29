PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
for r in s8_L1 s8_L2 s9_L1; do $PY $EV ex_${r}_v12.jsonl ex_${r}_v12.png > ev_${r}_v12.txt 2>&1 & done; wait
$PY $EV ex_s9_L2_v12.jsonl ex_s9_L2_v12.png > ev_s9_L2_v12.txt 2>&1
for r in s8_L1 s8_L2 s9_L1 s9_L2; do ln -sf ex_${r}_v12.mov.jsonl ex_${r}_v12.jsonl.mov.jsonl; echo "== $r"; $PY mvcontact.py ex_${r}_v12.jsonl 2>&1 | tail -8; done
