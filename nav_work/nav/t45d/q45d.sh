#!/bin/zsh
# t45d/q45d.sh: tuning grid (qgrid.sh: variants on s217/s218 -> select45d -> res/chosen.txt) -> final twin s217/s218/s233 (.fin, sensor pose)
# -> sim45d per domain -> births45d_run per set -> sum45d (SUB R and E, chosen W; E with DRAW) + G10 tables -> trk45d.
# <= 2 processes, nice 19. Marker logs/Q.DONE | logs/Q.FAIL
setopt NULL_GLOB
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45d; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q.DONE logs/Q.FAIL
fail() { echo "$1 $(date)" > logs/Q.FAIL; exit 1; }
pair() { eval "$1" & eval "$2" & wait }
./qgrid.sh; [ -f logs/G.DONE ] || fail grid
read CN CW CP < res/chosen.txt
run() { echo "P_SET='$CP' OUTSFX=.$1 $3 nice -n 19 $PY grow45d.py t42v_l_s$2 > logs/$1.$2.log 2> logs/$1.$2.err" }
pair "$(run fin 217)" "$(run fin 218)"
nice -n 19 env P_SET="$CP" OUTSFX=.fin $PY grow45d.py t42v_l_s233 > logs/fin.233.log 2> logs/fin.233.err
for s in 217 218 233; do [ -s out/t42v_l_s$s.g45d.fin.jsonl ] || fail fin$s; done
for a b in photo simreal simrec style t13c long; do
  pair "nice -n 19 $PY sim45d.py $a out/sim45d_$a.npz '$CP' > logs/sim_$a.log 2> logs/sim_$a.err" \
       "nice -n 19 $PY sim45d.py $b out/sim45d_$b.npz '$CP' > logs/sim_$b.log 2> logs/sim_$b.err"
done
for d in photo simreal simrec style t13c long; do [ -s out/sim45d_$d.npz ] || fail sim_$d; done
for a b in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do
  pair "nice -n 19 $PY births45d_run.py $a '$CP' > logs/bv_$a.log 2> logs/bv_$a.err" \
       "nice -n 19 $PY births45d_run.py $b '$CP' > logs/bv_$b.log 2> logs/bv_$b.err"
done
for s in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do [ -s out/bv45d_$s.json ] || fail bv_$s; done
SUB=R RULEW=G10 $PY sum45d.py .fin > res/rule_R_G10.txt 2> logs/sumR10.err || fail sumR10
SUB=E RULEW=G10 $PY sum45d.py .fin > res/rule_E_G10.txt 2> logs/sumE10.err || fail sumE10
SUB=R RULEW=$CW $PY sum45d.py .fin > res/rule_R.txt 2> logs/sumR.err || fail sumR
SUB=E RULEW=$CW nice -n 19 $PY sum45d.py .fin 1 > res/rule_E.txt 2> logs/sumE.err || fail sumE
$PY trk45d.py $CW > res/trk_fin.txt 2> logs/trk.err || fail trk
echo "DONE $(date)" > logs/Q.DONE
