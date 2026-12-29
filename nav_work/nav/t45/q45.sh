#!/bin/zsh
# t45/q45.sh: tuning grid (s217+s218) -> select (rule in HANDOFF) -> final run s217/s218/s233 -> timing -> sim held-out -> tables +
# pictures. Marker logs/Q45.DONE | logs/Q45.FAIL. <= 2 processes, nice 19.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q45.DONE logs/Q45.FAIL; L=logs/q45.log; : > $L
fail() { echo "$1 $(date)" > logs/Q45.FAIL; exit 1; }
while read nm ps; do
  for s in 217 218; do OUTSFX=.$nm P_SET="$ps" nice -n 19 $PY grow45.py t42v_l_s$s >> $L 2>logs/$nm.$s.err & done; wait
  for s in 217 218; do [ -s out/t42v_l_s$s.grow45.$nm.jsonl ] || fail "grid $nm $s"; done
done < variants.txt
$PY select45.py $(cut -d' ' -f1 variants.txt) >> $L 2>logs/select.err || fail select
read CN CW CP < res/chosen.txt
for s in 217 218; do OUTSFX=.fin P_SET="$CP" nice -n 19 $PY grow45.py t42v_l_s$s >> $L 2>logs/fin.$s.err & done; wait
OUTSFX=.fin P_SET="$CP" nice -n 19 $PY grow45.py t42v_l_s233 >> $L 2>logs/fin.233.err || fail "fin 233"
nice -n 19 $PY timing45.py "$CP" > res/timing.txt 2>logs/timing.err || fail timing
for d in photo simreal simrec style t13c long; do
  MAXF=40 nice -n 19 $PY sim45.py $d out/sim45_$d.npz "$CP" > logs/sim45_$d.log 2>logs/sim45_$d.err || fail "sim $d"
done
RULEW=$CW $PY sum45g.py .fin 1 > res/rule_fin.txt 2>logs/sum.err || fail sum
for nm in $(cut -d' ' -f1 variants.txt); do RULEW=$CW $PY sum45g.py .$nm > /dev/null 2>>logs/sum.err; done
echo "DONE $(date)" > logs/Q45.DONE
