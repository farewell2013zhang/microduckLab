#!/bin/zsh
# t71/q71m.sh: T70 hold on the finals with the MRG event recorder (output must equal t70/out/final_T70); markers logs/Q71M.DONE|FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t71; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HP="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
rm -f logs/Q71M.*; L=logs/q71m.log; fail() { echo "FAIL $*" > logs/Q71M.FAIL; exit 1; }
TW=(t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
I=$N/t61e/out/final; O=out/mrg70; rm -rf $O; mkdir -p $O
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$O/fresh59 HLOG=$O/h1.jsonl MRGLOG=$O/mrg_fresh59.pkl $PY mrglog71.py fresh59 $TW > logs/m_tw.log 2>&1 &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$O/yard61 HLOG=$O/h2.jsonl MRGLOG=$O/mrg_yard61.pkl $PY mrglog71.py yard61 $Y > logs/m_y.log 2>&1 ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$O/sim HLOG=$O/h3.jsonl MRGLOG=$O/mrg_sim.pkl $PY mrglog71.py sim $SIM > logs/m_sim.log 2>&1 ) & b=$!
wait $a || fail a; wait $b || fail b
$PY -c "
import pickle,glob,os,numpy as np
n=bad=0
for st in ('fresh59','sim','yard61'):
  for fn in sorted(glob.glob('out/mrg70/'+st+'/*.pkl')):
    a=pickle.load(open(fn,'rb')); b=pickle.load(open('../t70/out/final_T70/'+st+'/'+os.path.basename(fn),'rb'))
    for f in a['frames']:
      n+=1; x=a['frames'][f]; y=b['frames'][f]
      if len(x)!=len(y) or any(i!=j or not np.array_equal(p,q) for (i,p),(j,q) in zip(x,y)): bad+=1
print('repro frames',n,'diff',bad)" >> $L 2>&1
echo DONE > logs/Q71M.DONE
