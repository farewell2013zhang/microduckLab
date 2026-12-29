#!/bin/zsh
# final timing: A = T7r build; F = vpy_t7s3 FAST_FIX=2 FAST_NET=1 (1 thread); F2 = same with VPY_THREADS=2; alternating, E-cores
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
A=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r; F=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/vpy_t7s3
for r in 1 2; do
  for seg in "t7r_l_s8 2000 3200" "t7t_l_s9 3000 4200"; do
    set -- ${=seg}
    ./time_s.sh _hA${r}_$1 $A "" $1 $2 $3
    ./time_s.sh _hF${r}_$1 $F "FAST_FIX=2 FAST_NET=1" $1 $2 $3
    ./time_s.sh _hT${r}_$1 $F "FAST_FIX=2 FAST_NET=1 VPY_THREADS=2" $1 $2 $3
  done
done
echo done > logs/th_done
