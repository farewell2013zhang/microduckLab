#!/bin/zsh
# t7p/post_p.sh TAG...: offline score of T7p online runs (copy of t7o/post_o.sh on t7p/runs) + score_retreat_o + types_p
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7p
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for T in "$@"; do
  $PY sync_p.py $T > runs/sync_$T.log 2>&1 && $PY truth_p.py $T > runs/truth_$T.log 2>&1 && $PY conv_p.py $T > runs/conv_$T.log 2>&1 && \
    env REC_RUNS=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/runs TRK_IN=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/runs $PY score_hp.py $T live --draw > runs/score_$T.log 2>&1
  $PY anal_p.py $T > runs/anal_$T.log 2>&1
  $PY ../t7o/score_retreat_o.py --draw runs/$T.jsonl > runs/retreat_$T.log 2>&1
  $PY types_p.py $T > runs/types_$T.log 2>&1
  echo "post $T done"
done
