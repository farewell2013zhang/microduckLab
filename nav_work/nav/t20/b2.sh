#!/bin/zsh
# T20 B2: part A KT arms (kt20.py) on the 12 tuning recs; ktoff = KT never fires (TH 999) on 2 recs = 0-diff check vs c3f
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t20
C="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
(./rp20.sh ktoff "$C KT=0:999" "t9b_l_s37 t9f1_l_s39"; ./rp20.sh kt1 "$C KT=1:5"; ./rp20.sh kt1m "$C KT=1:5:1") > logs/b2a.out 2>&1 &
(./rp20.sh kt0 "$C KT=0:5"; ./rp20.sh kt2 "$C KT=2:5") > logs/b2b.out 2>&1 &
wait
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY sum20.py c3r trg5 kt0 kt1 kt1m kt2 > res/b2.txt 2>&1
for t in t9b_l_s37 t9f1_l_s39; do $PY -c "
import json,sys
a=[json.loads(l) for l in open('out/$t.trk_rp_c3f.jsonl')]; b=[json.loads(l) for l in open('out/$t.trk_rp_ktoff.jsonl')]
K=('st','u','v','half','id','path','tr','bb')
print('$t ktoff vs c3f rows',len(a),len(b),'diffs',sum(1 for x,y in zip(a,b) if any(x[k]!=y[k] for k in K)))" >> res/b2.txt
done
echo B2 DONE
