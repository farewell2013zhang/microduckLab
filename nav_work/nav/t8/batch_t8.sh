#!/bin/zsh
# t8/batch_t8.sh: design 055 T8 formal runs, one twin at a time. Seeds 38 40 41 43 44 (first five >= 37 whose start is
# >= 0.3 m outside every zones_a no-go zone; fixed before any run). Arms per seed (same order every seed):
#   t8r  = real tracker h2 (FOLLOW_REAL=1), FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3, no NOGO   (base, = t7o config)
#   t8r0 = t8r with retreat memory / stand head limit OFF                                              (RETREAT pair)
#   t8rn = t8r + NOGO_FILE=t6z/zones_a.json                                                            (NOGO pair)
#   t8f  = fake tracker, otherwise t8r (no frame recording)                                            (reference)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
Z=/Users/samsung-pc/MicroduckLab/nav_work/nav/t6z/zones_a.json
for s in 38 40 41 43 44; do
  for arm in t8r t8r0 t8rn t8f; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600)
    case $arm in
      t8r)  C+=(FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3) ;;
      t8r0) C+=(FOLLOW_REAL=1) ;;
      t8rn) C+=(FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 NOGO_FILE=$Z) ;;
      t8f)  C+=(FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 REC=0) ;;
    esac
    echo "${arm}_l_s$s: env $C TAG=$arm ./t8/run_t8.sh $s   ($(date))" >> t8/RUNS.txt
    env $C TAG=$arm ./t8/run_t8.sh $s > t8/runs/log_${arm}_l_s$s.txt 2>&1
    echo "done $arm s$s $(date) free ${free}G"
  done
done
echo BATCH DONE
