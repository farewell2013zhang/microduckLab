#!/bin/zsh
# run_g4L.sh SEED (2026-11-28, design 054 17.28): as run_g4.sh at error level 3 (ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03), tag gx4_sSEEDL3
# run_g.sh SEED [EVERY_S=0.12]: step G data run - a v17 explore run (L1) that also records the head camera every EVERY_S
# into vision-sim/data/stepG_cam2/sSEED (index.txt = frame no + wall time) and logs the ToF points (LOG_TOF=1).
# Pair frames with nav_work/nav/g/gx_sSEED.jsonl by "wall". Uses the binary in nav_work/target_g.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054
s=$1; ev=${2:-0.12}; tag=gx4_s${s}L3; out=$HOME/MicroduckLab/vision-sim/data/stepG_cam4/s${s}L3
mkdir -p $N/g
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START"; df -h / | tail -1
export CAM_STAMP_LOG=$N/g/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG
$N/restart_cam.sh 2>&1 | tail -1
[ -d $out ] && { echo "$out exists, not overwriting"; exit 1; }
$PY $D/log_cam2.py $out $ev &
echo '{"explore": true}' > $N/g/g_explore.json
env ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 SLAM_MH=1 SLAM_SCALE=1 EXPLORE_LOOK=1 EXPLORE_TRY=1 LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/target_g/release/vnav-twin $N/g/g_explore.json $N/g/$tag.jsonl | grep -v "^goal" | tail -3
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
echo "== G data seed $s: $(wc -l < $out/index.txt) frames, $(du -sh $out | cut -f1)"
