#!/bin/zsh
# t14/clean14.sh: beside bt14.sh - after a run's post is done: draw its longest wrong segments, then drop its recorded frames
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
while true; do
  for tag in $(grep -o "post t14[ch]_l_s[0-9]* done" t14/post.log 2>/dev/null | awk '{print $2}'); do
    [ -d t14/runs/${tag}_frames ] || continue
    arm=${tag%%_*}
    $PY t14/draw14.py live $arm 2 $tag >> t14/logs/draw_live.log 2>&1 && [ -f t14/frames_${tag}_live_v.npz ] && rm -rf t14/runs/${tag}_frames t14/draw/draw_${tag}_live && echo "cleaned $tag $(date)"
  done
  grep -q "BATCH DONE\|disk low" t14/logs/bt14.log && [ -z "$(ls -d t14/runs/*_frames 2>/dev/null | grep -v live)" ] && break
  grep -q "BATCH DONE\|disk low" t14/logs/bt14.log && { sleep 600; continue; }
  sleep 120
done
echo CLEAN DONE
