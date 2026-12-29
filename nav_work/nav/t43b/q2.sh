#!/bin/zsh
# t43b/q2.sh: wait for the NEW 12 mask dumps of q1.sh, stop q1 (resumed later; it skips finished dumps), then evaluate NEW 12
# (em43 + rel43b variants). Marker logs/Q2.DONE | Q2.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; LG=$N/t43b/logs; cd $N/t43b
NEW="$(for a in b f1 f2 f12; do for s in 37 39 42; do echo -n "t9n${a}_l_s$s "; done; done)"
while true; do
  c=0; for T in ${=NEW}; do [ -f out/$T.emask_lg.npz ] && c=$((c+1)); done
  [ $c -eq 12 ] && break; [ -f $LG/Q1.FAIL ] && { touch $LG/Q2.FAIL; exit 1; }; sleep 30
done
Q1P=16422; for P in ${=Q1P}; do CH=$(pgrep -P $P); kill $P; [ -n "$CH" ] && kill ${=CH}; done; sleep 2
for T in $(ls out | grep -E "^t9(b|f)" | grep trk_rp_lg | sed 's/.trk_rp_lg.jsonl//'); do [ -f out/$T.emask_lg.npz ] || rm -f out/$T.trk_rp_lg.jsonl out/$T.emo_lg.jsonl; done
echo "q1 stopped after NEW $(date)"
taskpolicy -b $PY eval43b.py new res/new_v1.npz "base=,pk5=PK:0.5,tm35=TM0:0.35" > $LG/eval_new_v1.log 2>&1 || { touch $LG/Q2.FAIL; exit 1; }
$PY sum43b.py res/new_v1.npz > res/new_v1.md 2>&1
touch $LG/Q2.DONE; echo "Q2 DONE $(date)"
