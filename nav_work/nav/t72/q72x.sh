#!/bin/zsh
# dP dev diagnosis: T71b (oos71 + hold70) and oos72 + hold70 (no STA/VEB) on dP s217+s233, scored like q72d
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"; B=$N/t62/out/dev/base/dP/main1/C12_S3+S4; X=out/dx; rm -rf $X; mkdir -p $X
( P71=WSBD=1 IN=$B OUT=$X/d71 LOG71=$X/o71.jsonl $PY $N/t71/oos71.py dP t42v_l_s217 t42v_l_s233 && HP=$V70 IN=$X/d71 OUT=$X/f71 HLOG=$X/h71.jsonl $PY $N/t70/hold70.py dP t42v_l_s217 t42v_l_s233 &&
  LIST=$X/l71.txt $PY $N/t66/dsc61e.py twin $B $X/f71 t42v_l_s217 t42v_l_s233 > $X/s71.json ) > $X/a.log 2>&1 & a=$!
( HP=$V70 IN=out/dev/det_r1/dP OUT=$X/f72h70 HLOG=$X/h72.jsonl $PY $N/t70/hold70.py dP t42v_l_s217 t42v_l_s233 &&
  LIST=$X/l72h70.txt $PY $N/t66/dsc61e.py twin $B $X/f72h70 t42v_l_s217 t42v_l_s233 > $X/s72h70.json ) > $X/b.log 2>&1 & b=$!
wait $a; wait $b; echo DONE > logs/X.DONE
