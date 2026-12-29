#!/bin/zsh
# t8/post_8.sh TAG...: offline score of T8 real-tracker runs (sync, truth with T7v keys, live rows onto recorded frames,
# score_h8 TRUTH=v --draw, anal_8, types_8). Copy of t7o/post_o.sh for t8/runs.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t8
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_8.py $T > runs/sync_$T.log 2>&1 && $PY truth_8.py $T > runs/truth_$T.log 2>&1 && $PY conv_8.py $T > runs/conv_$T.log 2>&1 && TRUTH=v $PY score_h8.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_8.py $T > runs/anal_$T.log 2>&1
  $PY types_8.py $T > runs/types_$T.log 2>&1
  echo "post $T done $(date)"
done
