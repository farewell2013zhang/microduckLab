#!/bin/zsh
# t45c/q45c.sh: chosen setting (res/chosen.txt) -> final twin s217/s218/s233 (.fin sensor pose, .tru truth pose) + noise study on tuning
# seeds (.n0 / .n2) -> sim45c per domain -> births45c_run per set -> sum45c .fin DRAW=1, sum45c .tru, noise45c, trk45c.
# <= 2 processes, nice 19. Marker logs/Q.DONE | logs/Q.FAIL
setopt NULL_GLOB
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q.DONE logs/Q.FAIL; read CN CW CP < res/chosen.txt
fail() { echo "$1 $(date)" > logs/Q.FAIL; exit 1; }
pair() { eval "$1" & eval "$2" & wait }
run() { echo "P_SET='$CP' OUTSFX=.$1 $3 nice -n 19 $PY grow45c.py t42v_l_s$2 > logs/$1.$2.log 2> logs/$1.$2.err" }
pair "$(run fin 217)" "$(run fin 218)"
pair "$(run fin 233)" "$(run tru 233 TRUEC=1)"
pair "$(run tru 217 TRUEC=1)" "$(run tru 218 TRUEC=1)"
pair "$(run n0 217 CNOISE=0)" "$(run n0 218 CNOISE=0)"
pair "$(run n2 217 CNOISE=0.0014)" "$(run n2 218 CNOISE=0.0014)"
for s in 217 218 233; do [ -s out/t42v_l_s$s.g45c.fin.jsonl ] || fail fin$s; done
for a b in photo simreal simrec style t13c long; do
  pair "nice -n 19 $PY sim45c.py $a out/sim45c_$a.npz '$CP' > logs/sim_$a.log 2> logs/sim_$a.err" \
       "nice -n 19 $PY sim45c.py $b out/sim45c_$b.npz '$CP' > logs/sim_$b.log 2> logs/sim_$b.err"
done
for d in photo simreal simrec style t13c long; do [ -s out/sim45c_$d.npz ] || fail sim_$d; done
for a b in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do
  pair "nice -n 19 $PY births45c_run.py $a '$CP' > logs/bv_$a.log 2> logs/bv_$a.err" \
       "nice -n 19 $PY births45c_run.py $b '$CP' > logs/bv_$b.log 2> logs/bv_$b.err"
done
for s in twin_new twin_old sim_photo sim_simreal sim_simrec sim_style sim_t13c sim_long; do [ -s out/bv45c_$s.json ] || fail bv_$s; done
RULEW=G10 $PY sum45c.py .fin > res/rule_fin_G10.txt 2> logs/sum10.err || fail sum10
cp res/t45c.fin.md res/t45c.fin_G10.md
RULEW=$CW $PY sum45c.py .tru > res/rule_tru.txt 2> logs/sumtru.err || fail sumtru
RULEW=$CW nice -n 19 $PY sum45c.py .fin 1 > res/rule_fin.txt 2> logs/sum.err || fail sum
$PY noise45c.py > /dev/null 2> logs/noise.err || fail noise
$PY trk45c.py $CW > res/trk_fin.txt 2> logs/trk.err || fail trk
echo "DONE $(date)" > logs/Q.DONE
