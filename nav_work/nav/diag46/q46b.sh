#!/bin/zsh
# diag46 queue b: rerun base (vis fix) sensor+truth, + ALLOWALL variant (turning frames kept, sensor rotation pre-warp) -> logs/QB.DONE | QB.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/diag46; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/QB.DONE logs/QB.FAIL
fail() { echo "$1 $(date)" > logs/QB.FAIL; exit 1; }
for s in 217 218 233; do
  nice -n 19 $PY run46.py t42v_l_s$s > logs/r$s.log 2> logs/r$s.err &
  nice -n 19 $PY run46.py t42v_l_s$s tru > logs/t$s.log 2> logs/t$s.err &
  wait
  ALLOWALL=1 SFX=.aa nice -n 19 $PY run46.py t42v_l_s$s > logs/aa$s.log 2> logs/aa$s.err || fail aa$s
  [ -s out/t42v_l_s$s.d46.jsonl ] && [ -s out/t42v_l_s$s.d46.tru.jsonl ] && [ -s out/t42v_l_s$s.d46.aa.jsonl ] || fail run$s
done
date > logs/QB.DONE
