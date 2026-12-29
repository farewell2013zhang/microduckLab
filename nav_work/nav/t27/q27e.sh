#!/bin/zsh
# t27/q27d.sh: after q27c (online) -> open-loop replay of off / m3 on the 12 base online recordings (2 seeds in parallel), then ol27.py.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q27E FAIL $* $(date)" | tee logs/Q27E.FAIL; exit 1; }
rm -f logs/Q27E.DONE logs/Q27E.FAIL
while [ ! -f logs/Q27C.DONE ]; do [ -f logs/Q27C.FAIL ] && fail "q27c failed: $(cat logs/Q27C.FAIL)"; sleep 60; done
S=(149 150 151 152 154 158 159 160 161 162 163 164)
df -h ~ | tail -1
for k in 1 3 5 7 9 11; do
  ./rpol27b.sh $S[$k] & p1=$!; ./rpol27b.sh $S[$((k+1))] & p2=$!
  wait $p1 || fail "seed $S[$k]"; wait $p2 || fail "seed $S[$((k+1))]"
done
OLS=0 $PY ol27.py $(echo $S | tr ' ' ',') > res/ol27_0.txt 2>&1 || fail ol27
df -h ~ | tail -1
echo "Q27E DONE $(date)" | tee logs/Q27E.DONE
