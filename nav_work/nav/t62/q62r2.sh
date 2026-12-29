#!/bin/zsh
# t62/q62r2.sh: dev round 2 = CVR only (CPOS dropped: r1 tw false 1 -> 39, all new false from CPOS seeds; s310 / s321 hits 133 -> 71).
# Detector NEW+S1+S2+S3+S4+OVX=0+CVR only on the 18 r1 chunks where CVR fired (diag/cvrchunks.txt + s321); every other r1 chunk = the
# baseline ALL output (CVR never fired there in r1, so CVR-only = baseline). Then pf61e (ALLDIR) -> combo -> scores vs base on the same
# frames, miss62 rows, dY stage split (y60f dump finished). Markers logs/Q62R2.DONE | FAIL, log logs/q62r2.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t62; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=r2; CFG="NEW+S1+S2+S3+S4+OVX=0+CVR"; BC="NEW+S1+S2+S3+S4+OVX=0"
rm -f logs/Q62R2.DONE logs/Q62R2.FAIL; L=logs/q62r2.log
fail() { echo "FAIL $* $(date)" > logs/Q62R2.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $R $CFG $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"
ch() { grep "^$1 $2 " diag/cvrchunks.txt | cut -d' ' -f3; }
run() { CHUNKS=$(ch $1 $2) nice -n 10 $PY evalrun62.py $CFG 0 1 ${R}_$1 $3 $2 >> logs/ev_${R}_$1_$2.log 2>&1; }
# (first try: two workers shared a run name -> dev dir collision; resumable re-run, distinct names per parallel worker)
( run tw t59a_l_s280 t59 && run tw t59b_l_s281 t59 && run dP t42v_l_s217 twin && run dP t42v_l_s233 twin ) & a=$!
( run dY y60c_l_s603 t60 && run dY y60f_l_s606 t60 && CHUNKS= nice -n 10 $PY evalrun62.py $CFG 0 1 ${R}_simdev t59 vs59rea_boxes_tile_cardboard_s321 >> logs/ev_${R}_simdev.log 2>&1 ) & b=$!
wait $a || fail detA; wait $b || fail detB
echo "detector done $(date)" >> $L
A=out/sets
for s in tw dP dY simdev; do
  case $s in tw) BD=$N/t61/out/sets/fresh59/$BC;; dP) BD=$N/t61b/out/sets/dP/$BC;; dY) BD=$N/t61b/out/sets/dY/$BC;; simdev) BD=$N/t61/out/sets/sim/$BC;; esac
  for f in $(ls $A/r1_$s/NEW+S1+S2+S3+S4+OVX=0+CPOS+CVR/ | grep -v "^dump_\|^s4rej"); do
    [ -f $A/${R}_$s/$CFG/$f ] || ln -s $BD/$f $A/${R}_$s/$CFG/$f || fail "link $f"; done
  echo "$s chunks $(ls $A/${R}_$s/$CFG/*.pkl | grep -v 's4rej' | wc -l)" >> $L
done
O=out/dev/$R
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
$PY diag/stage62.py diag/stage_dY.json diag/rows_dY.json $A/dump_dY/NEW+S1+S2+S3+S4+OVX=0 >> logs/stage_dY.log 2>&1 || echo "stage dY failed" >> $L
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q62R2.DONE; echo "DONE $(date)" >> $L
