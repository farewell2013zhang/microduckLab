#!/bin/zsh
# t62/q62r1.sh: dev round 1 (CPOS + CVR, defaults CPF 0.35 / CPA 20 / CVN 40 / CVF 0.05) after q62d. Detector on the 40 dev chunks with
# detector-stage misses (diag/dumpchunks.txt) + sim real dev s310 / s321, DUMP=1 (stage dumps); then pf61e (ALLDIR) -> combos C12_S3+S4 ->
# scores vs the dev baseline on the same frames; miss62 rows. Markers logs/Q62R1.DONE | FAIL, log logs/q62r1.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t62; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=${R:-r1}; TOK=${TOK:-+CPOS+CVR}; CFG="NEW+S1+S2+S3+S4+OVX=0$TOK"
rm -f logs/Q62${(U)R}.DONE logs/Q62${(U)R}.FAIL; L=logs/q62$R.log
fail() { echo "FAIL $* $(date)" > logs/Q62${(U)R}.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
# worker A may start once q62d's worker A (tw s280 + dP) has finished; worker B waits for Q62D.DONE (<= 2 heavy processes)
# q62d was stopped by hand after its tw/dP part (its s218 step ran every tune chunk); worker B waits until the last dump run (dY y60f) ends
echo "start $R $CFG $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"
ch() { grep "^$1 $2 " diag/dumpchunks.txt | cut -d' ' -f3; }
run() { CHUNKS=$(ch $1 $2) DUMP=1 nice -n 10 $PY evalrun62.py $CFG 0 1 ${R}_$1 $3 $2 >> logs/ev_${R}_$1_$2.log 2>&1; }
runall() { DUMP=1 nice -n 10 $PY evalrun62.py $CFG 0 1 ${R}_$1 $3 $2 >> logs/ev_${R}_$1_$2.log 2>&1; }
( run tw t59a_l_s280 t59 && run dP t42v_l_s217 twin && run dP t42v_l_s233 twin && runall simdev vs59rea_room_wood_ball_s310 t59 ) & a=$!
( while pgrep -f "evalrun62.py.*dump_dY" > /dev/null; do sleep 60; done; run tw t59b_l_s281 t59 && run dY y60c_l_s603 t60 && run dY y60f_l_s606 t60 && runall simdev vs59rea_boxes_tile_cardboard_s321 t59 ) & b=$!
wait $a || fail detA; wait $b || fail detB
echo "detector done $(date)" >> $L
O=out/dev/$R; A=out/sets
( ALLDIR=$A/${R}_tw/$CFG OUT=$O/tw $PY pf61e.py fresh59 t59a_l_s280 t59b_l_s281 > logs/pf_${R}_tw.log 2>&1 && ALLDIR=$A/${R}_simdev/$CFG OUT=$O/simdev $PY pf61e.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > logs/pf_${R}_simdev.log 2>&1 ) & a=$!
( ALLDIR=$A/${R}_dP/$CFG OUT=$O/dP $PY pf61e.py dP t42v_l_s217 t42v_l_s233 > logs/pf_${R}_dP.log 2>&1 && ALLDIR=$A/${R}_dY/$CFG OUT=$O/dY $PY pf61e.py dY y60c_l_s603 y60f_l_s606 > logs/pf_${R}_dY.log 2>&1 ) & b=$!
wait $a || fail pfA; wait $b || fail pfB
for s in tw simdev dP dY; do $PY $T61/combo61.py self $O/$s/main1 "S3+S4" $O/$s/main1/C12_S3+S4 >> $L 2>&1 || fail combo; done
B=out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
LIST=$O/list_tw.txt $PY dsc61e.py t59 $B/tw/main1/C12_S3+S4 $O/tw/main1/C12_S3+S4 t59a_l_s280 t59b_l_s281 > $O/sc_tw.json 2>>logs/dsc.err || fail sc_tw
LIST=$O/list_simdev.txt $PY dsc61e.py t59 $SM $O/simdev/main1/C12_S3+S4 vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > $O/sc_simdev.json 2>>logs/dsc.err || fail sc_sim
LIST=$O/list_dP.txt $PY dsc61e.py twin $B/dP/main1/C12_S3+S4 $O/dP/main1/C12_S3+S4 t42v_l_s217 t42v_l_s233 > $O/sc_dP.json 2>>logs/dsc.err || fail sc_dP
TD=$N/t60 OUTD=$O/dY/main1/C12_S3+S4 $PY score61e.py devY dev${R}_C12_S3+S4 y60c_l_s603 y60f_l_s606 > logs/score_${R}_dY.log 2>&1 || fail sc_dY
for s in tw simdev dP dY; do FIN=$O/$s/main1/C12_S3+S4 $PY diag/miss62.py $s diag/rows_${s}_$R.json >> $L 2>&1; done
$PY diag/stage62.py diag/stage_tw_$R.json diag/rows_tw_$R.json $A/${R}_tw/$CFG >> $L 2>&1
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q62${(U)R}.DONE; echo "DONE $(date)" >> $L
