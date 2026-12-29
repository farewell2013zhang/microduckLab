#!/bin/zsh
# t17/bt16.sh "SEEDS": design 055 T16 paired online batch (copy of t14/bt14.sh). One twin at a time; waits while any vnav-twin is up.
# Arms (h2 online, MV=l, 600 s, FIX touch=0.03, APP A2, sidecar t17/trk_live17.py, TRUST_IMPL=py both): t17c = c3, t17x = c3 + $XARM.
# After each run: post, draw its 2 longest wrong segments per type, delete its recorded frames (scores/rows kept).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
for s in ${=1}; do
  for arm in t17c t17x; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c $C3 TRUST_IMPL=py)
    [ $arm = t17x ] && C+=(${=XARM})
    tag=${arm}_l_s$s
    [ -f t17/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t17/run_t17.sh $s   ($(date))" >> t17/RUNS.txt
    env $C TAG=$arm ./t17/run_t17.sh $s > t17/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t17/post_17.sh $tag >> t17/post.log 2>&1
    /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python t17/draw17.py live $arm 2 $tag >> t17/logs/draw_live.log 2>&1
    [ -f t17/frames_${tag}_live_v.npz ] && rm -rf t17/runs/${tag}_frames t17/draw/draw_${tag}_live
  done
done
echo BATCH DONE
