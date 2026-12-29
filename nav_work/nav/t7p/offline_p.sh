#!/bin/zsh
# t7p/offline_p.sh SUF "ENV..." TAG: open-loop replay (trk_p.py) of a T7o recording with the T7h h2 tracker + extra env, then score_hp.py
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7p
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
suf=$1; ex=$2; tag=$3
df -h / | tail -1
echo "offline $tag _$suf: env FIX=epi:mean:0.1 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 $ex trk_p.py $tag aligned  ($(date))" >> RUNS.txt
env FIX=epi:mean:0.1 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 SUF=_$suf ${=ex} $PY trk_p.py $tag aligned > runs/off_${tag}_$suf.log 2>&1
$PY score_hp.py $tag aligned_Be7f_$suf > runs/score_${tag}_$suf.log 2>&1
echo "done $tag $suf $(date)"
