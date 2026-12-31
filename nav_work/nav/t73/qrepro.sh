#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t73; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/repro.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/REPRO.DONE logs/REPRO.FAIL; I=$N/t61e/out/final; X=out/repro; rm -rf $X; mkdir -p $X/det $X/hold $X/holdns
T=vs59rea_bedroom_carpet_walker_s310
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
IN=$I/sim/main1/C12_S3+S4 OUT=$X/det LOG72=$X/oos.jsonl $PY $N/t72/oos72.py sim $T >> $L 2>&1 || { echo FAIL > logs/REPRO.FAIL; exit 1; }
HP=$V72 IN=$X/det OUT=$X/hold HLOG=$X/h.jsonl $PY $N/t72/hold72.py sim $T >> $L 2>&1 || { echo FAIL > logs/REPRO.FAIL; exit 1; }
HP=$V72,MSPL=0 IN=$X/det OUT=$X/holdns HLOG=$X/hns.jsonl $PY $N/t72/hold72.py sim $T >> $L 2>&1 || { echo FAIL > logs/REPRO.FAIL; exit 1; }
$PY - >> $L 2>&1 <<PYE
import pickle, glob, os, numpy as np
for a, b in (('$X/det', '$N/t72/out/det72/sim/main1/C12_S3+S4'), ('$X/hold', '$N/t72/out/final_T72/sim')):
    fs = sorted(glob.glob(a + '/$T*.pkl')); nd = 0
    for f in fs:
        A = pickle.load(open(f, 'rb'))['frames']; B = pickle.load(open(b + '/' + os.path.basename(f), 'rb'))['frames']
        for g in set(A) | set(B):
            x = sorted((o, p.tobytes()) for o, p in A.get(g, [])); y = sorted((o, p.tobytes()) for o, p in B.get(g, []))
            nd += x != y
    print('REPRO', a, len(fs), 'chunks, frames differing:', nd)
PYE
echo DONE > logs/REPRO.DONE
