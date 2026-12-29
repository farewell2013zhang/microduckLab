#!/bin/zsh
# t62/q62d.sh: instrumented (DUMP=1) re-run of the T61 ALL detector on the 40 dev chunks with detector-stage misses (diag/dumpchunks.txt).
# Output identical to the T61 ALL run (checked on s310: 0 frames differ, logs equal) + per-frame stage dumps. Markers logs/Q62D.DONE | FAIL.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t62; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 DUMP=1
rm -f logs/Q62D.DONE logs/Q62D.FAIL; L=logs/q62d.log; echo "start $(date)" >> $L; df -h / | tail -1 >> $L
CFG="NEW+S1+S2+S3+S4+OVX=0"
ch() { grep "^$1 $2 " diag/dumpchunks.txt | cut -d' ' -f3; }
run() { CHUNKS=$(ch $1 $2) nice -n 10 $PY evalrun62.py $CFG 0 1 dump_$1 $3 $2 >> logs/ev_dump_$1_$2.log 2>&1; }
( run tw t59a_l_s280 t59 && run dP t42v_l_s217 twin && run dP t42v_l_s218 twin && run dP t42v_l_s233 twin ) & a=$!
( run tw t59b_l_s281 t59 && run dY y60c_l_s603 t60 && run dY y60f_l_s606 t60 ) & b=$!
wait $a || { echo "FAIL A $(date)" > logs/Q62D.FAIL; exit 1; }
wait $b || { echo "FAIL B $(date)" > logs/Q62D.FAIL; exit 1; }
echo "DONE $(date)" > logs/Q62D.DONE; echo "DONE $(date)" >> $L
