#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
for r in 1 2; do
  ./time_s.sh _tA$r /Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r "" t7t_l_s9 3000 4200
  ./time_s.sh _tC$r /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/vpy_t7s "FAST_FIX=1 FAST_NET=1" t7t_l_s9 3000 4200
done
echo done > logs/tc_done
