#!/bin/zsh
# T7v: net twin evals with the new truth (TRUTH=v) for the given nets, sequential
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t; L=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v/logs
for NAME in "$@"; do
  for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do TRUTH=v $PY $T/twin_eval7t.py $NAME $tg > $L/twin_${NAME}_${tg}_v.log 2>&1; done
  TRUTH=v $PY $T/twin_roc.py $NAME > $L/roc_${NAME}_v.log 2>&1
  echo "$NAME done $(date)"
done
