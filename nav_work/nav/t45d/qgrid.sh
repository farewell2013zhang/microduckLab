#!/bin/zsh
# t45d/qgrid.sh: tuning grid (variants.txt) on s217 + s218 (2 processes) -> select45d.py -> res/chosen.txt. Marker logs/G.DONE | G.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45d; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; export OMP_NUM_THREADS=1
rm -f logs/G.DONE logs/G.FAIL
while read nm ps; do
  P_SET="$ps" OUTSFX=.$nm nice -n 19 $PY grow45d.py t42v_l_s217 > logs/$nm.217.log 2>&1 &
  P_SET="$ps" OUTSFX=.$nm nice -n 19 $PY grow45d.py t42v_l_s218 > logs/$nm.218.log 2>&1 &
  wait
  [ -s out/t42v_l_s218.g45d.$nm.jsonl ] || { echo "grid $nm $(date)" > logs/G.FAIL; exit 1; }
done < variants.txt
$PY select45d.py $(cut -d' ' -f1 variants.txt) > res/select.txt 2> logs/select.err || { echo "select $(date)" > logs/G.FAIL; exit 1; }
echo "DONE $(date)" > logs/G.DONE
