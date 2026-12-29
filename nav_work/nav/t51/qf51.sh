#!/bin/bash
# T51 final queue (eval51.FROZEN must be set first): gate on the 2 user clips (must pass: 0 false frames, 0 leak blobs, clip-1 start
# within 3 frames (rule a: spin before the translation counts as moving), clip 2 nothing labelled) -> T49 re-score (rule 5 + a)
# -> tune eval + post -> held-out s233 eval + post (once, frozen) -> QF51.DONE / QF51.FAIL (+ GATE.FAIL)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t51; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/QF51.DONE $L/QF51.FAIL $L/GATE.FAIL
fail() { echo "FAIL at $1" >> $L/qf51.out; touch $L/QF51.FAIL; exit 1; }
df -h /Users/samsung-pc | tail -1 >> $L/qf51.out
nice -n 19 $PY gate51.py > $L/gate51.log 2>&1 || fail gate
$PY - <<'PYEOF' >> $L/qf51.out 2>&1 || { touch $L/GATE.FAIL; fail gatecheck; }
import re, sys
s = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t51/logs/gate51.log').read()
nf = [int(x) for x in re.findall(r'false-flag frames: (\d+)/', s)]
lk = [int(x) for x in re.findall(r'leak blobs: (\d+) frames with blobs', s)]
lab = [int(x) for x in re.findall(r'labelled frames: (\d+)', s)]
off = int(re.search(r'-> offset ([+-]?\d+) frames', s).group(1)); offa = int(re.search(r'-> offset_a ([+-]?\d+) frames', s).group(1))
mid = int(re.search(r'misses (\d+) \[', s).group(1))
iou = float(re.search(r'IoU on hit visible-moving frames: median ([\d.]+)', s).group(1))
start_ok = off <= 3 and (off >= -3 or offa >= -3)
ok = len(nf) == 2 and sum(nf) == 0 and len(lk) == 2 and sum(lk) == 0 and start_ok and len(lab) == 2 and lab[1] == 0 and mid == 0 and iou >= 0.7
print('GATE', 'PASS' if ok else 'FAIL', 'false', nf, 'leak', lk, 'offset', off, 'offset_a', offa, 'clip2 labelled', lab[1:], 'mid', mid, 'iou', iou); sys.exit(0 if ok else 1)
PYEOF
for S in tune held; do
  ( nice -n 19 $PY eval51.py run 0 $S > $L/ev_${S}0.log 2>&1 ) & P1=$!
  ( nice -n 19 $PY eval51.py run 1 $S > $L/ev_${S}1.log 2>&1 ) & P2=$!
  wait $P1 || fail run$S; wait $P2 || fail run$S
  ls out/eval51/*.fail >/dev/null 2>&1 && fail chunk$S
  df -h /Users/samsung-pc | tail -1 >> $L/qf51.out
  nice -n 19 $PY eval51.py post $S > $L/post51_$S.log 2>&1 || fail post$S
  DNEAR=0.45 nice -n 19 $PY eval51.py post $S > $L/post51_${S}_near045.log 2>&1 || fail near$S
done
touch $L/QF51.DONE
