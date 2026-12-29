#!/bin/zsh
# t43b/q3.sh: fixed setting REL_SET (no retuning): resume the mask dumps (q1.sh: OLD 12 + sim S), then evaluate OLD 12 and every sim
# domain with em43 + rel43b 'fin'. Marker logs/Q3.DONE | Q3.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; LG=$N/t43b/logs; cd $N/t43b
FIN="fin=PK:0.5;MF:0.1;NMIN:4;ANYMF:0.35"
./q1.sh > $LG/q1b.log 2>&1; [ -f $LG/Q1.DONE ] || { touch $LG/Q3.FAIL; exit 1; }
taskpolicy -b $PY eval43b.py old res/old_fin.npz "$FIN" > $LG/eval_old.log 2>&1 || { touch $LG/Q3.FAIL; exit 1; }
for D in simrec simreal photo style t13c long; do
  taskpolicy -b $PY eval43b.py sim:$D res/sim_${D}_fin.npz "$FIN" > $LG/eval_sim_$D.log 2>&1 || { touch $LG/Q3.FAIL; exit 1; }
done
touch $LG/Q3.DONE; echo "Q3 DONE $(date)"
