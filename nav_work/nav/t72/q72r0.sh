#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
I=$N/t61e/out/final; X=out/repro; rm -rf $X; mkdir -p $X
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
T=(vs59hld_cylinder_tile_pulsing_s303 vs59rea_boxes_tile_cardboard_s320)
P71="WSBD=1" IN=$I/sim/main1/C12_S3+S4 OUT=$X/det/sim LOG71=$X/oos_sim.jsonl $PY $N/t71/oos71.py sim $T || { echo FAIL > logs/R0.FAIL; exit 1; }
$PY cmpdir72.py $X/det/sim $N/t71/out/det71b/sim/main1/C12_S3+S4 $T
HP=$V70 IN=$X/det/sim OUT=$X/fin/sim HLOG=$X/hold.jsonl $PY $N/t70/hold70.py sim $T > logs/r0_hold.log 2>&1 || { echo FAIL > logs/R0.FAIL; exit 1; }
$PY cmpdir72.py $X/fin/sim $N/t71/out/final_T71b/sim $T
echo DONE > logs/R0.DONE
