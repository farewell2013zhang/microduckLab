#!/bin/zsh
# t13d/bt13d.sh "SEEDS" "FIXENV": design 055 T13d paired online batch (copy of t13a/batch_t13.sh). One twin at a time; waits
# while any vnav-twin / T13c twin run is up. Arms (h2 online, MV=l, 600 s, FIX touch=0.03, APP A2, binary target_t7o,
# sidecar t13d/trk_live13d.py on vpy_t13d, TRUST_IMPL=rs): t13dc = + c3 (T13a adopted), t13df = + c3 + FIXENV (T13d).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
FX=(${=2})
for s in ${=1}; do
  for arm in t13dc t13df; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin|run_t13c.sh" >/dev/null; do sleep 20; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c $C3 TRUST_IMPL=rs)
    [ $arm = t13df ] && C+=($FX)
    tag=${arm}_l_s$s
    [ -f t13d/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t13d/run_t13.sh $s   ($(date))" >> t13d/RUNS.txt
    env $C TAG=$arm ./t13d/run_t13.sh $s > t13d/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t13d/post_13d.sh $tag >> t13d/post.log 2>&1
  done
done
echo BATCH DONE
