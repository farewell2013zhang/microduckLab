#!/bin/zsh
# t62/q62r3.sh: dev round 3 = r2 detector output (CVR) + pf61e TCB=1 (border / close-up aware coherent test); pf only.
# (r2 doc follows) dev round 2 = CVR only (CPOS dropped: r1 tw false 1 -> 39, all new false from CPOS seeds; s310 / s321 hits 133 -> 71).
# Detector NEW+S1+S2+S3+S4+OVX=0+CVR only on the 18 r1 chunks where CVR fired (diag/cvrchunks.txt + s321); every other r1 chunk = the
# baseline ALL output (CVR never fired there in r1, so CVR-only = baseline). Then pf61e (ALLDIR) -> combo -> scores vs base on the same
# frames, miss62 rows, dY stage split (y60f dump finished). Markers logs/Q62R3.DONE | FAIL, log logs/q62r3.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t62; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=r3; P=r2; CFG="NEW+S1+S2+S3+S4+OVX=0+CVR"; export TCB=1
rm -f logs/Q62R3.DONE logs/Q62R3.FAIL; L=logs/q62r3.log
fail() { echo "FAIL $* $(date)" > logs/Q62R3.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $R $CFG $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"
A=out/sets; O=out/dev/$R
( ALLDIR=$A/${P}_tw/$CFG OUT=$O/tw $PY pf61e.py fresh59 t59a_l_s280 t59b_l_s281 > logs/pf_${R}_tw.log 2>&1 && ALLDIR=$A/${P}_simdev/$CFG OUT=$O/simdev $PY pf61e.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > logs/pf_${R}_simdev.log 2>&1 ) & a=$!
( ALLDIR=$A/${P}_dP/$CFG OUT=$O/dP $PY pf61e.py dP t42v_l_s217 t42v_l_s233 > logs/pf_${R}_dP.log 2>&1 && ALLDIR=$A/${P}_dY/$CFG OUT=$O/dY $PY pf61e.py dY y60c_l_s603 y60f_l_s606 > logs/pf_${R}_dY.log 2>&1 ) & b=$!
wait $a || fail pfA; wait $b || fail pfB
for s in tw simdev dP dY; do $PY $T61/combo61.py self $O/$s/main1 "S3+S4" $O/$s/main1/C12_S3+S4 >> $L 2>&1 || fail combo; done
B=out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
LIST=$O/list_tw.txt $PY dsc61e.py t59 $B/tw/main1/C12_S3+S4 $O/tw/main1/C12_S3+S4 t59a_l_s280 t59b_l_s281 > $O/sc_tw.json 2>>logs/dsc.err || fail sc_tw
LIST=$O/list_simdev.txt $PY dsc61e.py t59 $SM $O/simdev/main1/C12_S3+S4 vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 > $O/sc_simdev.json 2>>logs/dsc.err || fail sc_sim
LIST=$O/list_dP.txt $PY dsc61e.py twin $B/dP/main1/C12_S3+S4 $O/dP/main1/C12_S3+S4 t42v_l_s217 t42v_l_s233 > $O/sc_dP.json 2>>logs/dsc.err || fail sc_dP
TD=$N/t60 OUTD=$O/dY/main1/C12_S3+S4 $PY score61e.py devY dev${R}_C12_S3+S4 y60c_l_s603 y60f_l_s606 > logs/score_${R}_dY.log 2>&1 || fail sc_dY
for s in tw simdev dP dY; do FIN=$O/$s/main1/C12_S3+S4 $PY diag/miss62.py $s diag/rows_${s}_$R.json >> $L 2>&1; done
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q62R3.DONE; echo "DONE $(date)" >> $L
