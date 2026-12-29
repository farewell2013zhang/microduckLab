#!/bin/zsh
# interleaved timing: baseline t7r build vs t7s build, same segment
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
for r in 1 2; do
  ./time_s.sh _tA$r /Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r "" t7t_l_s9 3000 4200
  ./time_s.sh _tB$r /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/vpy_t7s "" t7t_l_s9 3000 4200
done
echo done > logs/tb_done
