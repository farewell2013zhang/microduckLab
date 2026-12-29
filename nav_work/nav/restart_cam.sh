#!/bin/zsh
# same as restart.sh, plus the head camera of duck a (frames on 127.0.0.1:7901, mediad console on 8080)
# (re-created 2026-11-28: the scratchpad copy was removed by the temp cleaner; truth.py was already gone, dropped)
cd ~/MicroduckLab/repos/microduck
export PATH=$HOME/.cargo/bin:/opt/homebrew/bin:$PATH DUCK_SIM_CAMERAS=a DUCK_SIM_VIEWER=${DUCK_SIM_VIEWER:-0} DUCK_SIM_RL=$HOME/MicroduckLab/repos/microduck_rl
scripts/duck-sim down >/dev/null 2>&1; sleep 2
DUCK_SIM_SCENE=apartment scripts/duck-sim > /Users/samsung-pc/MicroduckLab/nav_work/ducksim_up_cam.log 2>&1 || { tail -5 /Users/samsung-pc/MicroduckLab/nav_work/ducksim_up_cam.log; exit 1; }
scripts/duck-sim ctl policy load walk ~/.cache/duck-sim/policies/current/velstand.onnx >/dev/null 2>&1
sleep 4
echo restarted
