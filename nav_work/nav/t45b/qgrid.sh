#!/bin/zsh
# t45b/qgrid.sh: tuning grid on s217+s218 (variants.txt) -> select45b.py -> res/chosen.txt. Marker logs/QG.DONE | QG.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45b; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/QG.*
while read nm ps; do
  for s in 217 218; do P_SET="$ps" OUTSFX=.$nm nice -n 19 $PY grow45b.py t42v_l_s$s > logs/$nm.$s.log 2> logs/$nm.$s.err & done
  wait
  for s in 217 218; do [ -s out/t42v_l_s$s.g45b.$nm.jsonl ] || { echo "$nm $s" > logs/QG.FAIL; exit 1; }; done
done < variants.txt
$PY select45b.py $(cut -d' ' -f1 variants.txt) > res/select.txt 2> logs/select.err || { echo select > logs/QG.FAIL; exit 1; }
echo "DONE $(date)" > logs/QG.DONE
