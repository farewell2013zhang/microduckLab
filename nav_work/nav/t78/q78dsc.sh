#!/bin/zsh
# t73/q73dsc.sh R O: dev scoring (= t72/q72d.sh after the hold) of a finished dev output dir O (tw, dP, dY, simdev) -> res/dev_R.txt
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t78; cd $D; T6=$N/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; O=$2; L=logs/q73d$R.log; rm -f logs/Q73D_$R.DONE logs/Q73D_$R.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q73D_$R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
( LIST=$O/list_tw.txt DRAWALL=1 DRAW=draw/dev_${R}_tw VNAME=T75$R $PY $T6/dsc61e.py t59 $B/tw/main1/C12_S3+S4 $O/tw t59a_l_s280 t59b_l_s281 > $O/sc_tw.json 2>>logs/dsc.err &&
  LIST=$O/list_simdev.txt DRAWALL=1 DRAW=draw/dev_${R}_simdev VNAME=T75$R $PY $T6/dsc61e.py t59 $SM $O/simdev $SD > $O/sc_simdev.json 2>>logs/dsc.err ) & a=$!
( LIST=$O/list_dP.txt DRAWALL=1 DRAW=draw/dev_${R}_dP VNAME=T75$R $PY $T6/dsc61e.py twin $B/dP/main1/C12_S3+S4 $O/dP t42v_l_s217 t42v_l_s233 > $O/sc_dP.json 2>>logs/dsc.err &&
  TD=$N/t60 OUTD=$O/dY DRAW=1 $PY $N/t78/score78.py devY dev${R}_T70 y60c_l_s603 y60f_l_s606 > logs/score_${R}_dY.log 2>&1 ) & b=$!
wait $a || fail scA; wait $b || fail scB
$PY $T6/heldchk64.py t59 fresh59 $O/tw t59a_l_s280 t59b_l_s281 > $O/hc_tw.json 2>>logs/dsc.err || fail hc
$PY $T6/heldchk64.py t59 sim $O/simdev $SD > $O/hc_simdev.json 2>>logs/dsc.err || fail hc
$PY $T6/heldchk64.py twin dP $O/dP t42v_l_s217 t42v_l_s233 > $O/hc_dP.json 2>>logs/dsc.err || fail hc
TD=$N/t60 $PY $T6/heldchk64.py yard dY $O/dY y60c_l_s603 y60f_l_s606 > $O/hc_dY.json 2>>logs/dsc.err || fail hc
: > res/dev_$R.txt; echo "HP=$HP" >> res/dev_$R.txt
for s in tw simdev dP; do $PY -c "
import json; d=json.load(open('$O/sc_$s.json')); r, n = d['refc'], d['newc']; h=json.load(open('$O/hc_$s.json'))
f=lambda c: f\"{c['false']}/{c['spill_major']}/{c['spill_minor']}/{c['hit']}/{c['seg_found']} of {c['seg']} osh {c['osh']}({c['mir']})+{c['refl']}\"
hf=sum(1 for x in d['fobj'] if x[2] >= 100000)
print('$s', 'base', f(r), '$R', f(n), 'held', h['held'], 'on', h['on'], 'wrong', h['wrong'], 'heldfalse_scored', hf)" >> res/dev_$R.txt; done
echo "dY $(grep SUMMARY logs/score_${R}_dY.log | grep -o "'false_frames': [0-9]*\|'spill_major': [0-9]*\|'spill_minor': [0-9]*\|'visits_found': [0-9]*\|'vm_hit': [0-9]*\|'seg_found': [0-9]*" | tr '\n' ' ') held $(cat $O/hc_dY.json)" >> res/dev_$R.txt
awk '$1=="t42v_l_s233" && $2>=2280 && $2<=2380' $O/list_dP.txt > res/s233_dev_$R.txt; echo "s233 2280-2380 lines $(wc -l < res/s233_dev_$R.txt) false/spill $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_dev_$R.txt)" >> res/dev_$R.txt
echo "DONE $(date)" > logs/Q73D_$R.DONE
