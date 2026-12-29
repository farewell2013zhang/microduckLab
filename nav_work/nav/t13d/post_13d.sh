#!/bin/zsh
# t13d/post_13d.sh TAG... (copy of t11/post_11.sh on t13a/runs with the t13a copies)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13d
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_13d.py $T > runs/sync_$T.log 2>&1 && $PY truth_13d.py $T > runs/truth_$T.log 2>&1 && $PY conv_13d.py $T > runs/conv_$T.log 2>&1 && TRUTH=v $PY score_h13lived.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_13d.py $T > runs/anal_$T.log 2>&1
  $PY types_13d.py $T > runs/types_$T.log 2>&1
  $PY why_13d.py live $T > runs/why_$T.log 2>&1
  echo "post $T done $(date)"
done
