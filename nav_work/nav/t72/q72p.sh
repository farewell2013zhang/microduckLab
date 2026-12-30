#!/bin/zsh
# probe p3: oos72 (A2: RS residual shift + SLC 1.5) on twin s282+s283, 4 B sim clips, dev dP s233 (t62 base); then hold72 STA=0 / STA=1
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
I=$N/t61e/out/final; X=out/p4; rm -rf $X; mkdir -p $X; L=logs/p4.log; : > $L
fail() { echo "FAIL $*" > logs/P4.FAIL; exit 1; }
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
S4=(vs59hld_cylinder_tile_pulsing_s304 vs59pho_s9007 vs59phg_s9101 vs59hld_camo_wood_s304)
( DBG72=1 IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/det/tw LOG72=$X/oos_tw.jsonl $PY oos72.py fresh59 t59c_l_s282 t59d_l_s283 >> $L 2>&1 ) & a=$!
( DBG72=1 IN=$I/sim/main1/C12_S3+S4 OUT=$X/det/sim LOG72=$X/oos_sim.jsonl $PY oos72.py sim $S4 >> $L 2>&1 &&
  DBG72=1 IN=$N/t62/out/dev/base/dP/main1/C12_S3+S4 OUT=$X/det/dP LOG72=$X/oos_dP.jsonl $PY oos72.py dP t42v_l_s233 >> $L 2>&1 ) & b=$!
wait $a || fail oa; wait $b || fail ob
for s in 1; do
 ( HP="$V70,STA=$s,VEB=1" IN=$X/det/tw OUT=$X/fin$s/tw HLOG=$X/h${s}_tw.jsonl $PY hold72.py fresh59 t59c_l_s282 t59d_l_s283 >> $L 2>&1 ) & a=$!
 ( HP="$V70,STA=$s,VEB=1" IN=$X/det/sim OUT=$X/fin$s/sim HLOG=$X/h${s}_sim.jsonl $PY hold72.py sim $S4 >> $L 2>&1 &&
   HP="$V70,STA=$s,VEB=1" IN=$X/det/dP OUT=$X/fin$s/dP HLOG=$X/h${s}_dP.jsonl $PY hold72.py dP t42v_l_s233 >> $L 2>&1 ) & b=$!
 wait $a || fail h$s; wait $b || fail h$s
done
echo DONE > logs/P4.DONE
