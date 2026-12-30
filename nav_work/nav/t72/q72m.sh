#!/bin/zsh
# MRG recorder (T71b flags, hold72 STA=0 = hold70) on the 5 user C clips from det71b + identity check vs final_T71b
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HP="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
O=out/mrg; rm -rf $O/sim; T=(vs59seq_walker_on_wood_s300 vs59hld_camo_wood_s304 vs59rea_boxes_tile_cardboard_s310 vs59phg_s9106 vs59phg_s9100)
IN=$N/t71/out/det71b/sim/main1/C12_S3+S4 OUT=$O/sim HLOG=$O/h.jsonl MRGLOG=$O/mrg_sim.pkl $PY mrglog72.py sim $T > logs/m72.log 2>&1 || { echo FAIL > logs/M72.FAIL; exit 1; }
$PY cmpdir72.py $O/sim $N/t71/out/final_T71b/sim $T >> logs/m72.log 2>&1
echo DONE > logs/M72.DONE
