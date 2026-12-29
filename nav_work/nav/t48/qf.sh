#!/bin/bash
# T48 final queue: gate on user clips -> frozen tune eval -> post tune -> frozen held-out eval (s233, once) -> post held -> DONE/FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/QF.DONE $L/QF.FAIL
fail() { echo "FAIL at $1" >> $L/qf.out; touch $L/QF.FAIL; exit 1; }
df -h /Users/samsung-pc | tail -1 >> $L/qf.out
nice -n 19 $PY gate48.py > $L/gate48.log 2>&1 || fail gate
for S in tune held; do
  OTHER=$(pgrep -f "python" | xargs -n1 ps -o pid=,command= -p 2>/dev/null | grep -v "eval48\|dev48" | grep -c "nav_work\|t47")
  if [ "$OTHER" -gt 0 ]; then
    nice -n 19 $PY eval48.py run 0 $S > $L/ev_${S}0.log 2>&1 || fail run$S; nice -n 19 $PY eval48.py run 1 $S > $L/ev_${S}1.log 2>&1 || fail run$S
  else
    ( nice -n 19 $PY eval48.py run 0 $S > $L/ev_${S}0.log 2>&1 ) & P1=$!
    ( nice -n 19 $PY eval48.py run 1 $S > $L/ev_${S}1.log 2>&1 ) & P2=$!
    wait $P1 || fail run$S; wait $P2 || fail run$S
  fi
  ls out/eval48/*.fail >/dev/null 2>&1 && fail chunk$S
  nice -n 19 $PY eval48.py post $S > $L/post48_$S.log 2>&1 || fail post$S
done
touch $L/QF.DONE
