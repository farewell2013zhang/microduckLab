#!/bin/zsh
# diag46 queue: run46 sensor + truth pose for s217/218/233 -> logs/Q.DONE | logs/Q.FAIL (<= 2 processes, nice 19)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/diag46; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q.DONE logs/Q.FAIL
fail() { echo "$1 $(date)" > logs/Q.FAIL; exit 1; }
for s in 217 218 233; do
  nice -n 19 $PY run46.py t42v_l_s$s > logs/r$s.log 2> logs/r$s.err &
  nice -n 19 $PY run46.py t42v_l_s$s tru > logs/t$s.log 2> logs/t$s.err &
  wait
  [ -s out/t42v_l_s$s.d46.jsonl ] && [ -s out/t42v_l_s$s.d46.tru.jsonl ] || fail run$s
done
date > logs/Q.DONE
