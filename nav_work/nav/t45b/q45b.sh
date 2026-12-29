#!/bin/zsh
# t45b/q45b.sh: chosen setting (res/chosen.txt) -> final twin s217/s218/s233 (.fin) -> sim45b per domain -> births45b_run per set ->
# sum45b .fin DRAW=1 + trk45b. <= 2 processes, nice 19. Marker logs/Q.DONE | logs/Q.FAIL
setopt NULL_GLOB
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45b; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q.DONE logs/Q.FAIL; read CN CW CP < res/chosen.txt
fail() { echo "$1 $(date)" > logs/Q.FAIL; exit 1; }
pair() {  # run two commands given as strings in parallel
  eval "$1" & eval "$2" & wait
}
pair "P_SET='$CP' OUTSFX=.fin nice -n 19 $PY grow45b.py t42v_l_s217 > logs/fin.217.log 2> logs/fin.217.err" \
     "P_SET='$CP' OUTSFX=.fin nice -n 19 $PY grow45b.py t42v_l_s218 > logs/fin.218.log 2> logs/fin.218.err"
P_SET="$CP" OUTSFX=.fin nice -n 19 $PY grow45b.py t42v_l_s233 > logs/fin.233.log 2> logs/fin.233.err
for s in 217 218 233; do [ -s out/t42v_l_s$s.g45b.fin.jsonl ] || fail fin$s; done
D=(photo simreal simrec style t13c long)
for a b in photo simreal simrec style t13c long; do
  pair "nice -n 19 $PY sim45b.py $a out/sim45b_$a.npz '$CP' > logs/sim_$a.log 2> logs/sim_$a.err" \
       "nice -n 19 $PY sim45b.py $b out/sim45b_$b.npz '$CP' > logs/sim_$b.log 2> logs/sim_$b.err"
done
for d in $D; do [ -s out/sim45b_$d.npz ] || fail sim_$d; done
for a b in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do
  pair "nice -n 19 $PY births45b_run.py $a '$CP' > logs/bv_$a.log 2> logs/bv_$a.err" \
       "nice -n 19 $PY births45b_run.py $b '$CP' > logs/bv_$b.log 2> logs/bv_$b.err"
done
for s in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do [ -s out/bv45b_$s.json ] || fail bv_$s; done
RULEW=G10 $PY sum45b.py .fin > res/rule_fin_G10.txt 2> logs/sum10.err || fail sum10
cp res/t45b.fin.md res/t45b.fin_G10.md
RULEW=$CW nice -n 19 $PY sum45b.py .fin 1 > res/rule_fin.txt 2> logs/sum.err || fail sum
$PY trk45b.py $CW > res/trk_fin.txt 2> logs/trk.err || fail trk
echo "DONE $(date)" > logs/Q.DONE
