#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t73; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qdiag.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QD.DONE; X=out/diag; mkdir -p $X/ns
T=(vs59phg_s9100 vs59phg_s9106 vs59hld_camo_wood_s304 vs59seq_walker_on_wood_s300 vs59rea_boxes_tile_cardboard_s310 vs59rea_boxes_tile_cardboard_s320 vs59rea_bedroom_carpet_walker_s310)
if [ -z "$SKIPH" ]; then HP="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1,MSPL=0" IN=$N/t72/out/det72/sim/main1/C12_S3+S4 OUT=$X/ns HLOG=$X/h.jsonl $PY $N/t72/hold72.py sim $T >> $L 2>&1; fi
W="vs59phg_s9100:20-60;vs59phg_s9106:80-120;vs59hld_camo_wood_s304:60-70;vs59seq_walker_on_wood_s300:140-148;vs59rea_boxes_tile_cardboard_s310:158-168;vs59rea_boxes_tile_cardboard_s320:60-76;vs59rea_bedroom_carpet_walker_s310:50-100"
rm -rf $X/t73$1; WATCH=$W DBG73=$X/dbg$1.pkl RP=$RPX IN=$X/ns OUT=$X/t73$1 RLOG=$X/r$1.jsonl $PY rco73.py sim $T >> $L 2>&1
echo DONE > logs/QD.DONE
