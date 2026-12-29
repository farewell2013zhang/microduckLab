#!/bin/zsh
# t14/bt14.sh "SEEDS": design 055 T14 paired online batch (copy of t13d/bt13d.sh). One twin at a time; waits while any
# vnav-twin / T13c twin run is up. Arms (h2 online, MV=l, 600 s, FIX touch=0.03, APP A2, sidecar t14/trk_live14.py, TRUST_IMPL=py
# both arms): t14c = c3, t14h = c3 + HLD=h:0.0:2:0.1:1 (hAw slide guard).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
for s in ${=1}; do
  for arm in t14c t14h; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin|run_t13c.sh" >/dev/null; do sleep 20; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c $C3 TRUST_IMPL=py)
    [ $arm = t14h ] && C+=(HLD=h:0.0:2:0.1:1)
    tag=${arm}_l_s$s
    [ -f t14/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t14/run_t14.sh $s   ($(date))" >> t14/RUNS.txt
    env $C TAG=$arm ./t14/run_t14.sh $s > t14/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t14/post_14.sh $tag >> t14/post.log 2>&1
    # disk: draw this run's longest wrong segments now (original | result), then drop its recorded frames (score/rows kept)
    /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python t14/draw14.py live $arm 2 $tag >> t14/logs/draw_live.log 2>&1 && [ -f t14/frames_${tag}_live_v.npz ] && rm -rf t14/runs/${tag}_frames t14/draw/draw_${tag}_live
  done
done
echo BATCH DONE
