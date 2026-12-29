#!/bin/zsh
# t13d/post_13d.sh TAG... (copy of t11/post_11.sh on t13a/runs with the t13a copies)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t14
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_14.py $T > runs/sync_$T.log 2>&1 && $PY truth_14.py $T > runs/truth_$T.log 2>&1 && $PY conv_14.py $T > runs/conv_$T.log 2>&1 && TRUTH=v $PY score_h14lived.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_14.py $T > runs/anal_$T.log 2>&1
  $PY types_14.py $T > runs/types_$T.log 2>&1
  $PY why_14.py live $T > runs/why_$T.log 2>&1
  echo "post $T done $(date)"
done
