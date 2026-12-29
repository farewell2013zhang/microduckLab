#!/bin/zsh
# t20/bo.sh "SEEDS" "ARMS": T20 paired online batch (copy of t18/bt17.sh). One twin at a time. h2 online (c3), MV=l, 600 s,
# shebang-fixed run_t20.sh (follow flags incl. FOLLOW_DROPSAFE really on), REC=0 (no frame recording: part B is nav-only).
# Arms: t20b = h2 base; t20m = + FOLLOW_DM=0.3:1.5 (part B); t20k = + KT (part A, sidecar must support it).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
for s in ${=1}; do
  for arm in ${=2}; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c $C3 TRUST_IMPL=py REC=0)
    [ $arm = t20m ] && C+=(FOLLOW_DM=0.3:1.5)
    tag=${arm}_l_s$s
    [ -f t20/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t20/run_t20.sh $s   ($(date))" >> t20/RUNS.txt
    env $C TAG=$arm ./t20/run_t20.sh $s > t20/runs/log_$tag.txt 2>&1
    echo "done $tag $(date +%T) free ${free}G"
  done
done
echo BO DONE
