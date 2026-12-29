#!/bin/zsh
# final interleaved timing: A = T7r build (h2 as T7r), C = t7s build + FAST_FIX + FAST_NET; sequential, E-cores
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
A=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r; C=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/vpy_t7s
for r in 1 2; do
  for seg in "t7t_l_s9 3000 4200" "t7r_l_s8 2000 3200"; do
    set -- ${=seg}
    ./time_s.sh _fA${r}_$1 $A "" $1 $2 $3
    ./time_s.sh _fC${r}_$1 $C "FAST_FIX=1 FAST_NET=1" $1 $2 $3
  done
done
echo done > logs/tf_done
