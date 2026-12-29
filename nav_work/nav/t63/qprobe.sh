#!/bin/zsh
# t63/qprobe.sh NAME CFG: probe = detector on the 3 sim ball clips (s300 carpet + hall s321 = untuned probe pictures only, room s310 = dev)
# -> pf61e -> combo -> dsc61e vs T62 final. Marker logs/QP_NAME.DONE|FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t63; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
NM=$1; CFG=$2; L=logs/qp_$NM.log; rm -f logs/QP_$NM.DONE logs/QP_$NM.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP_$NM.FAIL; exit 1; }
T1=vs59seq_carpet_rolling_s300; T2=vs59rea_hall_wood_window_s321; T3=vs59rea_room_wood_ball_s310
( CHUNKS=$T1:0 $PY evalrun63.py $CFG 0 1 p_${NM}1 t59 $T1 > logs/ev_p_${NM}_1.log 2>&1 && CHUNKS=$T2:0 $PY evalrun63.py $CFG 0 1 p_${NM}1 t59 $T2 >> logs/ev_p_${NM}_1.log 2>&1 ) & a=$!
( $PY evalrun63.py $CFG 0 1 p_${NM}2 t59 $T3 > logs/ev_p_${NM}_2.log 2>&1 ) & b=$!
wait $a || fail det1; wait $b || fail det2
ls out/sets/p_${NM}[12]/$CFG/*.fail >/dev/null 2>&1 && fail chunkfail
mkdir -p out/sets/p_$NM/$CFG; ln -sf $D/out/sets/p_${NM}[12]/$CFG/*.pkl out/sets/p_$NM/$CFG/
./qprobe2.sh $NM $CFG; exit
$PY $T61/combo61.py self out/probe/$NM/main1 "S3+S4" out/probe/$NM/main1/C12_S3+S4 >> $L 2>&1 || fail combo
LIST=out/probe/$NM/list.txt $PY dsc61e.py t59 $N/t62/out/final/sim/main1/C12_S3+S4 out/probe/$NM/main1/C12_S3+S4 $T1 $T2 $T3 > out/probe/$NM/sc.json 2>>logs/dsc.err || fail dsc
echo "DONE $(date)" > logs/QP_$NM.DONE
