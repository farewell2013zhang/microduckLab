#!/bin/zsh
# t11/post_11.sh TAG... (copy of t9/post_9.sh on t11/runs with the t11 copies). t9/post_9.sh TAG...: offline score of T9 closed-loop runs (copy of t8/post_8.sh for t9/runs): sync, truth (T7v keys), live rows onto
# recorded frames, score_h9live TRUTH=v --draw, anal, types, why_9 live (segment types for the slide share).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t12b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_12b.py $T > runs/sync_$T.log 2>&1 && $PY truth_12b.py $T > runs/truth_$T.log 2>&1 && $PY conv_12b.py $T > runs/conv_$T.log 2>&1 && TRUTH=v $PY score_h12blive.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_12b.py $T > runs/anal_$T.log 2>&1
  $PY types_12b.py $T > runs/types_$T.log 2>&1
  $PY why_12b.py live $T > runs/why_$T.log 2>&1
  echo "post $T done $(date)"
done
