#!/bin/zsh
# t63/q63d_tail.sh R: scoring tail of q63d.sh (from dY scoring on)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t63; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; R=$1; O=out/dev/$R; L=logs/q63$R.log
fail() { echo "FAIL $* $(date)" > logs/Q63_$R.FAIL; exit 1; }
rm -f logs/Q63_$R.FAIL res/dev_$R.txt
TD=$N/t60 OUTD=$O/dY/main1/C12_S3+S4 $PY score61e.py devY dev${R}_C12_S3+S4 y60c_l_s603 y60f_l_s606 > logs/score_${R}_dY.log 2>&1 || fail sc_dY
for s in tw simdev dP; do $PY -c "
import json; d=json.load(open('$O/sc_$s.json')); r, n = d['refc'], d['newc']
f=lambda c: f\"{c['false']}/{c['spill_major']}/{c['hit']}/{c['seg_found']} of {c['seg']}\"
print('$s', 'base', f(r), '$R', f(n))" >> res/dev_$R.txt; done
echo "dY $(grep SUMMARY logs/score_${R}_dY.log | grep -o "'false_frames': [0-9]*\|'spill_major': [0-9]*\|'visits_found': [0-9]*\|'vm_hit': [0-9]*" | tr '\n' ' ')" >> res/dev_$R.txt
awk '$1=="t42v_l_s233" && $2>=2280 && $2<=2380' $O/list_dP.txt > res/s233_dev_$R.txt; echo "s233 2280-2380 lines $(wc -l < res/s233_dev_$R.txt) false/spill $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_dev_$R.txt)" >> res/dev_$R.txt
grep -h "ms/frame" logs/ev_${R}_*.log | awk '{s+=$9*$5; n+=$5} END {printf "detector %.0f ms/frame over %d frames\n", s/n, n}' >> res/dev_$R.txt
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q63_$R.DONE; echo "DONE $(date)" >> $L
