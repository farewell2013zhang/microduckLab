#!/bin/zsh
# t7o/post_o.sh TAG...: offline score of T7o runs (sync, truth, live rows onto recorded frames, score_ho --draw, anal_o)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7o
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_o.py $T > runs/sync_$T.log 2>&1 && $PY truth_o.py $T > runs/truth_$T.log 2>&1 && $PY conv_o.py $T > runs/conv_$T.log 2>&1 && $PY score_ho.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_o.py $T > runs/anal_$T.log 2>&1
  echo "post $T done"
done
