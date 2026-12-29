#!/bin/zsh
# design 055 T2 check: twin with the scripted mover (DUCK_SIM_MOVER), no stress, 300 s explore on s8; camera frames saved every 5 s
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
export DUCK_SIM_MOVER=/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/mover_s8.json
( sleep 40; ~/MicroduckLab/.venvs/vision-sim/bin/python ~/MicroduckLab/vision-sim/debug/design_054/grab_cam.py t2/cam_ 60 5 > t2/grab.log 2>&1 ) &
EXPLORE_S=300 STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=t2a ./run_g21S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static|start"
wait
echo T2A DONE
