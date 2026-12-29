#!/bin/zsh
# t21/post21.sh TAG...: copy of t18/post_17.sh on t21 (t21 copies of sync/truth/conv/score/anal/types/why) + truth v19 score (truth21.py, score_h21.py)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26c
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_17.py $T > runs/sync_$T.log 2>&1 && $PY truth_17.py $T > runs/truth_$T.log 2>&1 && $PY conv_17.py $T > runs/conv_$T.log 2>&1 && TRUTH=v $PY score_h17lived.py $T live > runs/score_$T.log 2>&1
  $PY truth21.py $T > runs/truth19_$T.log 2>&1 && TRUTH=v19 $PY score_h21.py $T live > runs/score19_$T.log 2>&1
  $PY anal_16.py $T > runs/anal_$T.log 2>&1
  $PY types_16.py $T > runs/types_$T.log 2>&1
  $PY why_17.py live $T > runs/why_$T.log 2>&1
  echo "post $T done $(date)"
done
