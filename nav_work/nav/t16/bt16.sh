#!/bin/zsh
# t16/bt16.sh "SEEDS": design 055 T16 paired online batch (copy of t14/bt14.sh). One twin at a time; waits while any vnav-twin is up.
# Arms (h2 online, MV=l, 600 s, FIX touch=0.03, APP A2, sidecar t16/trk_live16.py, TRUST_IMPL=py both): t16c = c3, t16x = c3 + $XARM.
# After each run: post, draw its 2 longest wrong segments per type, delete its recorded frames (scores/rows kept).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
for s in ${=1}; do
  for arm in t16c t16x; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c $C3 TRUST_IMPL=py)
    [ $arm = t16x ] && C+=(${=XARM})
    tag=${arm}_l_s$s
    [ -f t16/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t16/run_t16.sh $s   ($(date))" >> t16/RUNS.txt
    env $C TAG=$arm ./t16/run_t16.sh $s > t16/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t16/post_16.sh $tag >> t16/post.log 2>&1
    /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python t16/draw16.py live $arm 2 $tag >> t16/logs/draw_live.log 2>&1
    [ -f t16/frames_${tag}_live_v.npz ] && rm -rf t16/runs/${tag}_frames t16/draw/draw_${tag}_live
  done
done
echo BATCH DONE
