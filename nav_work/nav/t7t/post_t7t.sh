#!/bin/zsh
# t7t/post_t7t.sh TAG: design 055 T7t - the t7 offline chain on a textured-mover run (t7 scripts unchanged): sync, truth, trk aligned, netcheck2, score aligned --draw, diag_a.
T=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7; PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python; tag=$1
df -h / | tail -1
cd $T
$PY $T/sync.py $tag > $T/runs/sync_$tag.log 2>&1 && \
$PY $T/truth.py $tag > $T/runs/truth_$tag.log 2>&1 && \
$PY $T/trk.py $tag aligned > $T/runs/trk_${tag}_aligned.log 2>&1 && \
$PY $T/netcheck2.py $tag > $T/runs/netcheck2_$tag.log 2>&1 && \
$PY $T/score.py $tag aligned --draw > $T/runs/score_${tag}_aligned.txt 2>&1 && \
$PY /Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/diag_a.py $tag > $T/runs/diag_a_$tag.log 2>&1
echo "post $tag exit $?"
