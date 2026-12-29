#!/bin/zsh
# t63/q63d.sh R TOK: dev round R (T63 tokens TOK appended to NEW+S1+S2+S3+S4+OVX=0+CVR) on dev only: twin s280+s281 (40 diag chunks of
# t62/diag/dumpchunks.txt), probe dP s217+s233 chunks, old yard dY y60c+y60f, sim dev room_wood_ball_s310 + boxes_tile_cardboard_s321 (full).
# -> pf61e (ALLDIR) -> combo C12_S3+S4 -> dsc61e / score61e vs the T61e dev base (t62/out/dev/base; sim: t61e final). Markers logs/Q63_R.DONE|FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t63; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; TOK=$2; CFG="NEW+S1+S2+S3+S4+OVX=0+CVR$TOK"
rm -f logs/Q63_$R.DONE logs/Q63_$R.FAIL; L=logs/q63$R.log
fail() { echo "FAIL $* $(date)" > logs/Q63_$R.FAIL; echo "FAIL $* $(date)" >> $L; pkill -f "evalrun63.py NEW.*0 1 ${R}_"; exit 1; }
echo "start $R $CFG $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"
ch() { grep "^$1 $2 " diag/dumpchunks.txt | cut -d' ' -f3; }
run() { CHUNKS=$(ch $1 $2) nice -n 10 $PY evalrun63.py $CFG 0 1 ${R}_$1$4 $3 $2 >> logs/ev_${R}_$1_$2.log 2>&1; }
runall() { nice -n 10 $PY evalrun63.py $CFG 0 1 ${R}_$1$4 $3 $2 >> logs/ev_${R}_$1_$2.log 2>&1; }
( run tw t59a_l_s280 t59 a && run dP t42v_l_s217 twin a && run dP t42v_l_s233 twin a && runall simdev vs59rea_room_wood_ball_s310 t59 a ) & a=$!
( run tw t59b_l_s281 t59 b && run dY y60c_l_s603 t60 b && run dY y60f_l_s606 t60 b && runall simdev vs59rea_boxes_tile_cardboard_s321 t59 b ) & b=$!
wait $a || fail detA; wait $b || fail detB
A=out/sets
for s in tw dP dY simdev; do mkdir -p $A/${R}_$s/$CFG; for w in a b; do [ -d $A/${R}_$s$w/$CFG ] && ln -sf $D/$A/${R}_$s$w/$CFG/*.pkl $A/${R}_$s/$CFG/; done; done
ls $A/${R}_*/$CFG/*.fail >/dev/null 2>&1 && fail "chunk fail"
echo "detector done $(date)" >> $L
O=out/dev/$R
( ALLDIR=$A/${R}_tw/$CFG OUT=$O/tw $PY pf61e.py fresh59 t59a_l_s280 t59b_l_s281 > logs/pf_${R}_tw.log 2>&1 && ALLDIR=$A/${R}_simdev/$CFG OUT=$O/simdev $PY pf61e.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > logs/pf_${R}_simdev.log 2>&1 ) & a=$!
( ALLDIR=$A/${R}_dP/$CFG OUT=$O/dP $PY pf61e.py dP t42v_l_s217 t42v_l_s233 > logs/pf_${R}_dP.log 2>&1 && ALLDIR=$A/${R}_dY/$CFG OUT=$O/dY $PY pf61e.py dY y60c_l_s603 y60f_l_s606 > logs/pf_${R}_dY.log 2>&1 ) & b=$!
wait $a || fail pfA; wait $b || fail pfB
for s in tw simdev dP dY; do $PY $T61/combo61.py self $O/$s/main1 "S3+S4" $O/$s/main1/C12_S3+S4 >> $L 2>&1 || fail combo; done
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
LIST=$O/list_tw.txt DRAWALL=1 DRAW=draw/dev_${R}_tw VNAME=T63$R $PY dsc61e.py t59 $B/tw/main1/C12_S3+S4 $O/tw/main1/C12_S3+S4 t59a_l_s280 t59b_l_s281 > $O/sc_tw.json 2>>logs/dsc.err || fail sc_tw
LIST=$O/list_simdev.txt $PY dsc61e.py t59 $SM $O/simdev/main1/C12_S3+S4 vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > $O/sc_simdev.json 2>>logs/dsc.err || fail sc_sim
LIST=$O/list_dP.txt $PY dsc61e.py twin $B/dP/main1/C12_S3+S4 $O/dP/main1/C12_S3+S4 t42v_l_s217 t42v_l_s233 > $O/sc_dP.json 2>>logs/dsc.err || fail sc_dP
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
