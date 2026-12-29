#!/bin/zsh
# run_gtL.sh SEED (2026-11-30, design 054 17.40): as run_gcL.sh with target_gc3 (local map follows the robot) and
# EXPLORE_TRY_GAP=0 (a looked-at passage still closed in the map is tried even with no map gap). TAG, TRY_GAP override.
# g11/vmh_live.py reads the head camera + head pose and writes 4-theta sums to g/gc_sSEEDL3.cam.txt, the twin
# (nav_work/target_gc, SLAM_MH_CAM=1 CAM_MH_LIVE) feeds them to SLAM instead of the ToF wall headings. No frames saved.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
s=$1; tag=${TAG:-gt}_s${s}L3
mkdir -p $N/g
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START"; df -h / | tail -1
[ -f $N/g/$tag.jsonl ] && { echo "$tag exists, not overwriting"; exit 1; }
export CAM_STAMP_LOG=$N/g/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG $N/g/$tag.cam.txt
$N/restart_cam.sh 2>&1 | tail -1
$PY $N/g11/vmh_live.py $N/g/$tag.jsonl $CAM_STAMP_LOG $N/g/$tag.cam.txt 0.72 > $N/g/$tag.vmh.log 2>&1 &
echo '{"explore": true}' > $N/g/g_explore.json
env ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 SLAM_MH=1 SLAM_SCALE=1 SLAM_MH_CAM=1 CAM_MH_LIVE=$N/g/$tag.cam.txt EXPLORE_LOOK=1 EXPLORE_TRY=1 EXPLORE_TRY_GAP=${TRY_GAP:-0} LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/target_gc3/release/vnav-twin $N/g/g_explore.json $N/g/$tag.jsonl | grep -v "^goal" | tail -4
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
cat $N/g/$tag.vmh.log; echo "== $tag: $(wc -l < $N/g/$tag.cam.txt) camera rows"
$PY /Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py $N/g/$tag.jsonl $N/g/${tag}_cov.png 2>&1 | tail -15
