#!/bin/zsh
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v/logs
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7h
NET=$1
for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do
  m=aligned_${NET}_h2; [ $NET = Be7f ] && [ $tg = t7t_l_s8 ] && m=aligned_Be7f_h2b
  $PY score_h.py $tg $m > $L/sc_${NET}_${tg}_old.log 2>&1
  TRUTH=v $PY score_h.py $tg $m > $L/sc_${NET}_${tg}_v.log 2>&1
done
echo "$NET sc done"
