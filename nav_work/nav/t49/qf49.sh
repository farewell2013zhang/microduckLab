#!/bin/bash
# T49 final queue (eval49.FROZEN must be set first): gate on the 2 user clips (must pass) -> T48+rule5 re-score -> tune eval -> post tune
# -> held-out s233 eval (once, frozen) -> post held -> held per-video diagnosis -> QF49.DONE / QF49.FAIL (+ GATE.FAIL if the gate fails)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/QF49.DONE $L/QF49.FAIL $L/GATE.FAIL
fail() { echo "FAIL at $1" >> $L/qf49.out; touch $L/QF49.FAIL; exit 1; }
df -h /Users/samsung-pc | tail -1 >> $L/qf49.out
nice -n 19 $PY gate49.py > $L/gate49.log 2>&1 || fail gate
$PY - <<'PYEOF' >> $L/qf49.out 2>&1 || { touch $L/GATE.FAIL; fail gatecheck; }
import re, sys
s = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/logs/gate49.log').read()
nf = [int(x) for x in re.findall(r'false-flag frames: (\d+)/', s)]
off = int(re.search(r'-> offset ([+-]?\d+) frames', s).group(1)); mid = int(re.search(r'misses (\d+) \[', s).group(1))
iou = float(re.search(r'IoU on hit visible-moving frames: median ([\d.]+)', s).group(1))
ok = len(nf) == 2 and sum(nf) == 0 and abs(off) <= 3 and mid == 0 and iou >= 0.7
print('GATE', 'PASS' if ok else 'FAIL', 'false', nf, 'offset', off, 'mid', mid, 'iou', iou); sys.exit(0 if ok else 1)
PYEOF
$PY rs48.py /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/out/eval48 tune > $L/rs48.log 2>&1; $PY rs48.py /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/out/eval48 held >> $L/rs48.log 2>&1
for S in tune held; do
  ( nice -n 19 $PY eval49.py run 0 $S > $L/ev_${S}0.log 2>&1 ) & P1=$!
  ( nice -n 19 $PY eval49.py run 1 $S > $L/ev_${S}1.log 2>&1 ) & P2=$!
  wait $P1 || fail run$S; wait $P2 || fail run$S
  ls out/eval49/*.fail >/dev/null 2>&1 && fail chunk$S
  df -h /Users/samsung-pc | tail -1 >> $L/qf49.out
  nice -n 19 $PY eval49.py post $S > $L/post49_$S.log 2>&1 || fail post$S
done
$PY rs48.py /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/out/eval49 tune >> $L/rs48.log 2>&1; $PY rs48.py /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/out/eval49 held >> $L/rs48.log 2>&1
nice -n 19 $PY diagvid49.py held > $L/diagvid_held.log 2>&1 || fail diagvid
touch $L/QF49.DONE
