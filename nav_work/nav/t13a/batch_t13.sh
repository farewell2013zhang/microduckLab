#!/bin/zsh
# t13a/batch_t13.sh "SEEDS" "ARMS" "FIXENV": design 055 T13a formal paired eval (copy of t11/batch_t11.sh). One twin at a time.
# Arms (all = h2 online: t8r settings FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3, no NOGO, MV=l, 600 s,
# FIX=epi:mean:0.1:touch=0.03, APP=llr:0.5:0.1:3:c, binary target_t7o, sidecar t13a/trk_live13.py on vpy_t13a):
#   t13b = current h2 config   t13x = + FIXENV (T13a flags, e.g. "TRUST=... ACQ=... SHOLD=...")
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
FX=(${=3})
for s in ${=1}; do
  for arm in ${=2}; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin" >/dev/null; do sleep 30; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c)
    case $arm in
      t13b) ;;
      t13x*) C+=($FX) ;;
    esac
    tag=${arm}_l_s$s
    [ -f t13a/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t13a/run_t13.sh $s   ($(date))" >> t13a/RUNS.txt
    env $C TAG=$arm ./t13a/run_t13.sh $s > t13a/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t13a/post_13.sh $tag >> t13a/post.log 2>&1
  done
done
echo BATCH DONE
