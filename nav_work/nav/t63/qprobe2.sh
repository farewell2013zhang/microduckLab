#!/bin/zsh
# t63/qprobe2.sh NAME CFG: pf + combo + dsc part of qprobe.sh (detector outputs exist)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t63; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
NM=$1; CFG=$2; L=logs/qp_$NM.log; rm -f logs/QP_$NM.DONE logs/QP_$NM.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP_$NM.FAIL; exit 1; }
T1=vs59seq_carpet_rolling_s300; T2=vs59rea_hall_wood_window_s321; T3=vs59rea_room_wood_ball_s310
ALLDIR=out/sets/p_$NM/$CFG OUT=out/probe/$NM $PY pf61e.py sim $T1 $T2 $T3 > logs/pf_p_$NM.log 2>&1 || fail pf
$PY $T61/combo61.py self out/probe/$NM/main1 "S3+S4" out/probe/$NM/main1/C12_S3+S4 >> $L 2>&1 || fail combo
LIST=out/probe/$NM/list.txt $PY dsc61e.py t59 $N/t62/out/final/sim/main1/C12_S3+S4 out/probe/$NM/main1/C12_S3+S4 $T1 $T2 $T3 > out/probe/$NM/sc.json 2>>logs/dsc.err || fail dsc
echo "DONE $(date)" > logs/QP_$NM.DONE
