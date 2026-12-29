#!/bin/zsh
# run_g4.sh SEED (2026-11-28: as run_g.sh, plus render-time stamps: twin CAM_STAMP_LOG side log + log_cam2.py recv.txt)
# run_g.sh SEED [EVERY_S=0.12]: step G data run - a v17 explore run (L1) that also records the head camera every EVERY_S
# into vision-sim/data/stepG_cam2/sSEED (index.txt = frame no + wall time) and logs the ToF points (LOG_TOF=1).
# Pair frames with nav_work/nav/g/gx_sSEED.jsonl by "wall". Uses the binary in nav_work/target_g.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054
s=$1; ev=${2:-0.12}; tag=gx${GV:+$GV}_s$s; out=$HOME/MicroduckLab/vision-sim/data/stepG_cam${GV:-2}/s$s
mkdir -p $N/g
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START"; df -h / | tail -1
export CAM_STAMP_LOG=$N/g/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG
$N/restart_cam.sh 2>&1 | tail -1
[ -d $out ] && { echo "$out exists, not overwriting"; exit 1; }
$PY $D/log_cam2.py $out $ev &
echo '{"explore": true}' > $N/g/g_explore.json
env SLAM_MH=1 SLAM_SCALE=1 EXPLORE_LOOK=1 EXPLORE_TRY=1 LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/target_g/release/vnav-twin $N/g/g_explore.json $N/g/$tag.jsonl | grep -v "^goal" | tail -3
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
echo "== G data seed $s: $(wc -l < $out/index.txt) frames, $(du -sh $out | cut -f1)"
