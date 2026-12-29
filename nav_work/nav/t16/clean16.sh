#!/bin/zsh
# t16/clean14.sh: beside bt14.sh - after a run's post is done: draw its longest wrong segments, then drop its recorded frames
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
while true; do
  for tag in $(grep -o "post t14[ch]_l_s[0-9]* done" t16/post.log 2>/dev/null | awk '{print $2}'); do
    [ -d t16/runs/${tag}_frames ] || continue
    arm=${tag%%_*}
    $PY t16/draw16.py live $arm 2 $tag >> t16/logs/draw_live.log 2>&1 && [ -f t16/frames_${tag}_live_v.npz ] && rm -rf t16/runs/${tag}_frames t16/draw/draw_${tag}_live && echo "cleaned $tag $(date)"
  done
  grep -q "BATCH DONE\|disk low" t16/logs/bt14.log && [ -z "$(ls -d t16/runs/*_frames 2>/dev/null | grep -v live)" ] && break
  grep -q "BATCH DONE\|disk low" t16/logs/bt14.log && { sleep 600; continue; }
  sleep 120
done
echo CLEAN DONE
